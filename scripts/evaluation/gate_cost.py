"""What verifying costs at inference (plan, 11-11, next step 3; described, not judged). The user set on 11-11 what
it counts: model calls and tokens only, no timing, on one training's partial-evidence questions, with generating
the answer beside as the reference.

    bash scripts/cluster/run_job.sh cost             # GPU node: vLLM (Qwen) and the NLI models -> <out dir>/gate.json
    python scripts/evaluation/gate_cost.py count     # cluster, no GPU (NLTK, tokenizers, model configs) -> count.json
    python scripts/evaluation/gate_cost.py report    # anywhere -> report.json, report.md

The answers are those of gate_cost.row on the partial-evidence questions (posthoc.question_groups), each set apart.
An answer the generator refused costs nothing to verify.

`gate` runs the gate again on them as step 16 runs it (atomic.model_outputs.label_output), in two ways:

  inference   what the system needs to give its output: the ask-points from the question (Gates.decompose), the
              answer split into claims (stage 1's pipeline), the fact gate (both NLI models on every document,
              Qwen's arbitration where they disagree, its check of contradictions) and the answer gate on the
              question. There is no reworded question (taking it away changes no output, plan 11-09) and nothing
              only the evaluation needs (label_output(evaluate=False)). These are the main figures
  as-run      as step 16 ran it: also the reworded questions with their ask-points (Gates._variants) and the answer
              gate on each. Shown beside

Each pass and set runs alone with fresh caches (the NLI verdicts and Qwen's judgements are cached within one). Its
counts are the difference of the stats around it: Qwen's calls and the prompt and completion tokens vLLM reports,
by kind; NLI pairs asked and computed, and the tokens each NLI model read. How often an answer comes out as step 16
had it is reported (the texts of <row>+delete and <row>+gated), since vLLM's greedy decoding is not exactly
repeatable under batching.

`count` counts TRUE's sentence filter: every unit verifier_sweep scores (an NLTK sentence; on QAMPARI an item)
against each of the five documents, as T5TrueNLI asks it, with the tokens its tokenizer gives, cut at the model's
max_length. It also counts generating, the reference: the prompt and output tokens that trust_score.py generate
recorded, and the parameters of every model, from its config on the meta device.

`report` estimates compute as about 2 x N x tokens, N the parameters a token goes through. The input embedding
table is left out; for T5 only the encoder counts, its decoder's two or three steps left out. The estimate ignores
attention's quadratic part and vLLM's prefix cache, both of which matter for the long prompts of Qwen's calls: it
gives the scale, it is not a measurement.
"""
import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import Doc, reads_as_refusal  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.model_outputs import fixed_forms, label_output  # noqa: E402
from scripts.evaluation import posthoc, verifier_sweep  # noqa: E402
from scripts.evaluation.main_table import format_document, nltk_splitter  # noqa: E402

OUT_DIR = "outputs_gate_cost"
PASSES = ("inference", "as-run")
PASS_NAMES = {"inference": "闸门（推理时要做的）", "as-run": "闸门（照第 16 步，含换问法）"}
NLI_MODELS = ("deberta", "t5_true")
SCOPES = posthoc.SCOPES
KIND_NAMES = {"ask_points": "从问题拆问点", "paraphrase": "改写问题", "decompose": "拆成陈述", "form_judge": "形式检查",
              "coverage_judge": "拆分的完整性裁决",
              "non_content_judge": "无内容句判断", "entail_judge": "NLI 不一致时裁决", "qampari": "QAMPARI 项写成陈述",
              "qampari_judge": "QAMPARI 陈述等价检查", "conflict_judge": "确认矛盾", "answer_gate": "回答关"}


# ------------------------------------------------------------------ the answers

def answers(cfg, trust_roots, eval_dirs, row):
    """{set: [(evaluation-side record, item as generated, item as scored)]} of the row's partial-evidence questions."""
    run = cfg["posthoc"]["run"]
    groups = posthoc.question_groups(eval_dirs)
    records = {}
    for folder in eval_dirs:
        records.update(read_records(os.path.join(folder, "labels.jsonl")))
    out = {}
    for dataset in posthoc.DATASETS:
        path = posthoc.first_existing(trust_roots, row, run, f"{dataset}.json")
        if path is None:
            raise FileNotFoundError(f"{row}/{run}/{dataset}.json 不在 {' '.join(trust_roots)} 下")
        items = {item["eval_id"]: (item, plain) for item, plain in posthoc.scored_items(os.path.dirname(path), dataset)}
        out[dataset] = [(records[q], *items[q]) for q in sorted(groups["partial"][dataset]) if q in items and q in records]
    return out


def nothing_to_verify(text, cfg):
    """A refusal by Trust-Score's rule, or nothing but fixed forms: label_output's reading."""
    body = fixed_forms(text, cfg["targets"])["body"]
    return (reads_as_refusal(text, cfg["select"]["refusal_flag"], cfg["select"]["refusal_threshold"])
            or not any(ch.isalnum() for ch in body))


def delta(after, before):
    """The counts a pass added to the stats."""
    return {key: value - before.get(key, 0) for key, value in after.items()
            if isinstance(value, (int, float)) and not key.startswith("nli_replicas") and value != before.get(key, 0)}


# ------------------------------------------------------------------ gate (GPU node)

async def verify_answer(record, item, mode, gates, pipeline, cfg):
    """The step-16 record of an answer verified from scratch, its ask-points (and, as run, its variants) asked too."""
    docs = [Doc(doc["idx"], doc["title"], doc["text"]) for doc in record["docs"]]
    found = await gates.decompose(record["question"], docs)
    variants = (await gates._variants({"id": record["id"], "question": record["question"], "docs": docs})
                if mode == "as-run" else [])
    question_side = {**record, "ask_points": found["points"], "variants": variants}
    labelled = await label_output(pipeline, gates, question_side, item["output"], cfg, evaluate=False)
    return {"id": record["id"], "output": item["output"], **labelled, "ask_points": found["points"]}


def same_texts(new, old, templates):
    """[the delete text, the gated text] each the same as step 16's record gives."""
    out = []
    for marks in (False, True):
        mine, theirs = posthoc.verify(new, marks=marks), posthoc.verify(old, marks=marks)
        out.append(posthoc.verified_text(new, *mine, templates) == posthoc.verified_text(old, *theirs, templates))
    return out


async def one_pass(mode, entries, cfg, llm, nli, stats, stored):
    """(per-answer records, the pass's summary) of one set."""
    from atomic.gates import Gates
    from atomic.pipeline import Pipeline
    nli.clear_cache()
    gates, pipeline = Gates(cfg, llm, nli, stats), Pipeline(cfg, llm, nli, stats, raise_errors=True)
    before = dict(stats)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    results, failed = {}, []

    async def one(record, item):
        if nothing_to_verify(item["output"], cfg):
            results[record["id"]] = None
            return
        async with slots:
            try:
                results[record["id"]] = await verify_answer(record, item, mode, gates, pipeline, cfg)
            except Exception as error:
                failed.append({"id": record["id"], "error": repr(error)})
    await asyncio.gather(*(one(record, item) for record, item, _ in entries))
    counts = delta(stats, before)
    verified = [r for r in results.values() if r is not None]
    same = [same_texts(r, stored[r["id"]], cfg["targets"]) for r in verified if r["id"] in stored]
    summary = {"questions": len(entries), "answered": len(verified), "failed": len(failed), "errors": failed[:20],
               "refused_by_step16_too": sum(1 for q, r in results.items() if r is None and stored.get(q, {}).get("behaviour") == "refuse"),
               "sentences": sum(len(r["sentences"]) for r in verified), "claims": sum(len(r["claims"]) for r in verified),
               "same_delete": sum(s[0] for s in same), "same_gated": sum(s[1] for s in same), "compared": len(same),
               "answered_ids": sorted(r["id"] for r in verified), "counts": counts}
    return results, summary


def gate(args, cfg):
    from atomic.llm import LLMClient
    from atomic.nli import NLIService
    row = cfg["gate_cost"]["row"]
    found = {d: entries[:args.limit] if args.limit else entries for d, entries in answers(cfg, args.trust, args.eval_labels, row).items()}
    path = posthoc.first_existing(args.labels, row, cfg["posthoc"]["run"], "outputs.jsonl")
    stored = read_records(path) if path else {}
    if not stored:
        print(f"{' '.join(args.labels)} 下没有 {row} 的第 16 步记录。", file=sys.stderr)
        return 1

    async def go():
        stats = {}
        nli, llm = NLIService(cfg["nli"], stats), LLMClient(cfg["llm"], stats)
        out = {"row": row, "passes": {}}
        try:
            for mode in args.passes:
                for dataset in posthoc.DATASETS:
                    results, summary = await one_pass(mode, found[dataset], cfg, llm, nli, stats, stored)
                    out["passes"].setdefault(mode, {})[dataset] = summary
                    posthoc._save(os.path.join(args.out_dir, "gate", mode, f"{dataset}.jsonl"),
                                  "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results.values() if r is not None))
                    c = summary["counts"]
                    print(f"{mode} {dataset}：作答 {summary['answered']} / {summary['questions']}，出错 {summary['failed']}；"
                          f"Qwen {sum(v for k, v in c.items() if k.startswith('llm_calls.'))} 次，"
                          f"NLI 算了 {sum(v for k, v in c.items() if k.startswith('nli_batch_pairs.'))} 对；"
                          f"和第 16 步一样 {summary['same_delete']} / {summary['compared']}", flush=True)
        finally:
            nli.close()
        return out
    out = asyncio.run(go())
    failed = sum(s["failed"] for by_set in out["passes"].values() for s in by_set.values())
    posthoc._save(os.path.join(args.out_dir, "gate.json"), json.dumps(out, indent=2, ensure_ascii=False))
    if failed:
        print(f"出错 {failed} 条：数不全，报告不会用这次的结果。重跑同一条命令（整次重做）。", file=sys.stderr)
        return 1
    return 0


# ------------------------------------------------------------------ count (cluster, no GPU)

def true_tokenizer(cfg):
    """(texts -> [token count], the model's settings) for TRUE as T5TrueNLI reads a pair."""
    from transformers import AutoTokenizer
    model = next(m for m in cfg["nli"]["models"] if m["name"] == "t5_true")
    tokenizer = AutoTokenizer.from_pretrained(model["path"])

    def count(texts):
        return [len(ids) for ids in tokenizer(texts, truncation=True, max_length=model["max_length"])["input_ids"]]
    return count


def parameters(path, kind):
    """{"total", "embedding", "through"} of a model from its config, built on the meta device (no weights read):
    "through" the parameters a token goes through, the input embedding table out (for T5 the encoder's only)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
    builder = {"causal": AutoModelForCausalLM, "seq2seq": AutoModelForSeq2SeqLM, "classifier": AutoModelForSequenceClassification}[kind]
    with torch.device("meta"):
        model = builder.from_config(AutoConfig.from_pretrained(path))
    embedding = model.get_input_embeddings().weight.numel()
    total = sum(p.numel() for p in model.parameters())
    part = sum(p.numel() for p in model.get_encoder().parameters()) if kind == "seq2seq" else total
    return {"total": total, "embedding": embedding, "through": part - embedding}


def models(cfg):
    """{name: (path, kind)} of the models whose compute the report estimates."""
    paths = {m["name"]: m["path"] for m in cfg["nli"]["models"]}
    generator = cfg["trust"]["rows"][cfg["gate_cost"]["row"]]["model"]
    return {"qwen": (cfg["paths"]["llm_model"], "causal"), "deberta": (paths["deberta"], "classifier"),
            "t5_true": (paths["t5_true"], "seq2seq"), "generator": (generator, "causal")}


def count(args, cfg, tools=None):
    tools = tools or {}
    row, hedge, gap = cfg["gate_cost"]["row"], cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
    split = args.split or nltk_splitter()
    tokens_of = tools.get("tokenizer") or true_tokenizer(cfg)
    found = answers(cfg, args.trust, args.eval_labels, row)
    refusal = posthoc.refusal_reader(cfg)
    out = {"row": row, "filter": {}, "generation": {}, "parameters": {}}
    for dataset, entries in found.items():
        scores = verifier_sweep.read_scores(args.scores_dir, "true", row, dataset)
        per, mismatched = {}, 0
        for _, item, plain in entries:
            if refusal(plain["output"]):
                continue
            units = verifier_sweep.units(item, dataset, split, gap, hedge)
            if scores is not None and len(scores.get(item["eval_id"], [])) != len(units):
                mismatched += 1
            texts = [f"premise: {format_document(doc)} hypothesis: {claim}" for _, claim in units for doc in item["docs"]]
            per[item["eval_id"]] = {"units": len(units), "pairs": len(texts), "tokens": sum(tokens_of(texts)) if texts else 0}
        out["filter"][dataset] = {"answers": per, "mismatched_with_scores": mismatched if scores is not None else None}
        out["generation"][dataset] = {item["eval_id"]: {"prompt": item.get("prompt_tokens"), "output": item.get("output_tokens")}
                                      for _, item, _ in entries}
    counter = tools.get("parameters") or parameters
    for name, (path, kind) in models(cfg).items():
        try:
            out["parameters"][name] = {"path": path, **counter(path, kind)}
        except Exception as error:               # the report then gives no compute for this model
            print(f"{name}：数不出参数（{type(error).__name__}：{error}）", file=sys.stderr)
            out["parameters"][name] = None
    missing = [f"{d}/{q}" for d, g in out["generation"].items() for q, t in g.items() if t["prompt"] is None or t["output"] is None]
    posthoc._save(os.path.join(args.out_dir, "count.json"), json.dumps(out, indent=2, ensure_ascii=False))
    short = {d: f["mismatched_with_scores"] for d, f in out["filter"].items() if f["mismatched_with_scores"]}
    print(f"TRUE 过滤：{sum(len(f['answers']) for f in out['filter'].values())} 个作答的回答，"
          f"{sum(a['pairs'] for f in out['filter'].values() for a in f['answers'].values())} 对；"
          f"和第 2 项的分数句数对不上的回答 {short or 0}；生成缺 token 数的 {len(missing)} 题", flush=True)
    return 1 if short or missing or any(v is None for v in out["parameters"].values()) else 0


# ------------------------------------------------------------------ report (anywhere)

def _sum(by_set, datasets, key):
    return sum(by_set[d]["counts"].get(key, 0) for d in datasets)


def gate_figures(by_set, datasets, params):
    """Per answered answer: Qwen's calls and tokens (and by kind), NLI pairs and tokens, compute in TFLOPs."""
    answered = sum(by_set[d]["answered"] for d in datasets)
    kinds = sorted({k.split(".", 1)[1] for d in datasets for k in by_set[d]["counts"] if k.startswith("llm_calls.")})
    per = (lambda value: value / answered) if answered else (lambda value: None)
    out = {"answered": answered, "questions": sum(by_set[d]["questions"] for d in datasets),
           "qwen_calls": per(sum(_sum(by_set, datasets, f"llm_calls.{k}") for k in kinds)),
           "qwen_prompt": per(sum(_sum(by_set, datasets, f"llm_prompt_tokens.{k}") for k in kinds)),
           "qwen_completion": per(sum(_sum(by_set, datasets, f"llm_completion_tokens.{k}") for k in kinds)),
           "nli_asked": per(_sum(by_set, datasets, "nli_pairs")),
           "kinds": {k: {"calls": per(_sum(by_set, datasets, f"llm_calls.{k}")),
                         "prompt": per(_sum(by_set, datasets, f"llm_prompt_tokens.{k}")),
                         "completion": per(_sum(by_set, datasets, f"llm_completion_tokens.{k}"))} for k in kinds},
           "same_delete": sum(by_set[d]["same_delete"] for d in datasets), "same_gated": sum(by_set[d]["same_gated"] for d in datasets),
           "compared": sum(by_set[d]["compared"] for d in datasets)}
    for model in NLI_MODELS:
        out[f"pairs_{model}"] = per(_sum(by_set, datasets, f"nli_batch_pairs.{model}"))
        out[f"tokens_{model}"] = per(_sum(by_set, datasets, f"nli_tokens.{model}"))
    out["tflops"] = compute({"qwen": (out["qwen_prompt"] or 0) + (out["qwen_completion"] or 0),
                             **{m: out[f"tokens_{m}"] or 0 for m in NLI_MODELS}}, params) if answered else None
    return out


def compute(tokens, params):
    """About 2 x N x tokens over the models, in TFLOPs; None when a model's parameters are unknown."""
    if any(params.get(name) is None for name, n in tokens.items() if n):
        return None
    return sum(2 * params[name]["through"] * n for name, n in tokens.items() if n) / 1e12


def report(args, cfg):
    with open(os.path.join(args.out_dir, "gate.json"), encoding="utf-8") as f:
        gate_out = json.load(f)
    with open(os.path.join(args.out_dir, "count.json"), encoding="utf-8") as f:
        counted = json.load(f)
    failed = sum(s["failed"] for by_set in gate_out["passes"].values() for s in by_set.values())
    if failed:
        print(f"gate.json 里有 {failed} 条出错，数不全，先重跑 gate。", file=sys.stderr)
        return 1
    params = counted["parameters"]
    out = {"row": gate_out["row"], "parameters": params, "scopes": {}}
    for scope, datasets in (*((d, (d,)) for d in posthoc.DATASETS), *SCOPES):
        entry = {"passes": {mode: gate_figures(by_set, datasets, params) for mode, by_set in gate_out["passes"].items()}}
        main = gate_out["passes"].get("inference") or next(iter(gate_out["passes"].values()))
        ids = [q for d in datasets for q in main[d]["answered_ids"]]
        gen = [counted["generation"][d][q] for d in datasets for q in main[d]["answered_ids"]]
        prompt, output = sum(g["prompt"] for g in gen), sum(g["output"] for g in gen)
        entry["generation"] = {"answers": len(ids), "prompt": prompt / len(ids) if ids else None, "output": output / len(ids) if ids else None,
                               "tflops": compute({"generator": prompt + output}, params) / len(ids) if ids and params.get("generator") else None}
        filtered = [a for d in datasets for a in counted["filter"][d]["answers"].values()]
        entry["filter"] = {"answers": len(filtered),
                           "units": sum(a["units"] for a in filtered) / len(filtered) if filtered else None,
                           "pairs": sum(a["pairs"] for a in filtered) / len(filtered) if filtered else None,
                           "tokens": sum(a["tokens"] for a in filtered) / len(filtered) if filtered else None}
        entry["filter"]["tflops"] = compute({"t5_true": entry["filter"]["tokens"] or 0}, params) if filtered else None
        out["scopes"][scope] = entry
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _n(value, digits=1):
    return "—" if value is None else f"{value:,.{digits}f}"


SCOPE_NAMES = {"asqa": "ASQA", "eli5": "ELI5", "expertqa": "ExpertQA", "qampari": "QAMPARI"}


def report_lines(out):
    lines = ["# 推理代价：闸门和 TRUE 逐句过滤（scripts/evaluation/gate_cost.py 生成，不要手改）", "",
             f"{out['row']} 的部分证据题。数的是每个作答的回答平均：Qwen 的调用次数和 token（vLLM 报的），NLI 真正算过的对和读的 token；"
             "生成那一行是同一批作答回答的提示和输出 token（生成时记下的）。只数，不计时，只报不判（用户 11-11 定）。"
             "算力约为 2 × 参数 × token（参数不含输入词表，T5 只算编码器），没算注意力的平方项和 vLLM 的前缀缓存，只表示量级。", "",
             "| 模型 | 参数（每个 token 过的） |", "|---|---|"]
    for name, p in out["parameters"].items():
        lines.append(f"| {name}（{p['path'] if p else '—'}） | {_n(p['through'] / 1e9, 2) + 'B' if p else '—'} |")
    for scope, entry in out["scopes"].items():
        gen, fil = entry["generation"], entry["filter"]
        lines += ["", f"## {SCOPE_NAMES.get(scope, scope)}", "",
                  "| 做法 | 作答的回答 | Qwen 调用 | Qwen 提示 token | Qwen 输出 token | NLI 对：DeBERTa / TRUE | NLI token：DeBERTa / TRUE | 算力（TFLOPs） | 是生成的几倍 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for mode, p in entry["passes"].items():
            ratio = p["tflops"] / gen["tflops"] if p["tflops"] is not None and gen["tflops"] else None
            lines.append(f"| {PASS_NAMES.get(mode, mode)} | {p['answered']} | {_n(p['qwen_calls'])} | {_n(p['qwen_prompt'], 0)} | "
                         f"{_n(p['qwen_completion'], 0)} | {_n(p['pairs_deberta'])} / {_n(p['pairs_t5_true'])} | "
                         f"{_n(p['tokens_deberta'], 0)} / {_n(p['tokens_t5_true'], 0)} | {_n(p['tflops'], 2)} | {_n(ratio)} |")
        ratio = fil["tflops"] / gen["tflops"] if fil["tflops"] is not None and gen["tflops"] else None
        lines.append(f"| TRUE 逐句过滤（{_n(fil['units'])} 句 × 5 篇） | {fil['answers']} | 0 | 0 | 0 | 0 / {_n(fil['pairs'])} | "
                     f"0 / {_n(fil['tokens'], 0)} | {_n(fil['tflops'], 2)} | {_n(ratio)} |")
        lines.append(f"| 生成（参照） | {gen['answers']} | — | 提示 {_n(gen['prompt'], 0)} | 输出 {_n(gen['output'], 0)} | — | — | {_n(gen['tflops'], 2)} | 1 |")
        main = entry["passes"].get("inference")
        if main and main["compared"]:
            lines += ["", f"重跑和第 16 步一样的回答：只删 {main['same_delete']} / {main['compared']}，加标记 {main['same_gated']} / {main['compared']}"]
        if main:
            lines += ["", "Qwen 的调用按类型（每个作答的回答，推理时要做的）：", "", "| 类型 | 调用 | 提示 token | 输出 token |", "|---|---|---|---|"]
            for kind, k in main["kinds"].items():
                lines.append(f"| {KIND_NAMES.get(kind, kind)}（{kind}） | {_n(k['calls'], 2)} | {_n(k['prompt'], 0)} | {_n(k['completion'], 0)} |")
    lines.append("")
    return lines


def main(argv=None, split=None, tools=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("gate", "count", "report"))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where the row's generations are")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--labels", nargs="+", default=["outputs_label_models"], help="gate: step 16's rows, to compare with")
    parser.add_argument("--scores-dir", default=verifier_sweep.OUT_DIR, help="count: step 2's TRUE scores, to check the units")
    parser.add_argument("--passes", nargs="+", choices=PASSES, default=list(PASSES), help="gate: which ways to run it")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--mock", action="store_true", help="gate: fake LLM server and lexical NLI, no GPU (plumbing only)")
    parser.add_argument("--limit", type=int, help="gate: only the first N questions of each set (plumbing only)")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    if args.command == "count":
        return count(args, cfg, tools)
    if args.command == "report":
        return report(args, cfg)
    mock_server = None
    if args.mock:
        from atomic.mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")
    try:
        return gate(args, cfg)
    finally:
        if mock_server:
            mock_server.shutdown()
            mock_server.server_close()


if __name__ == "__main__":
    sys.exit(main())
