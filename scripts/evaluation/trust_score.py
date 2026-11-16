"""Step 15: generate on Trust-Score's four evaluation sets and score the answers with Trust-Score.

    python scripts/evaluation/trust_score.py generate evidence align base trustalign   # GPU node, trust_eval environment
    python scripts/evaluation/trust_score.py score evidence align base trustalign      # GPU node (TRUE), same environment
    python scripts/evaluation/trust_score.py report                                     # anywhere, from the results

A row is one model of the main table (trust.rows: the model and its number of in-context
examples). `generate` runs every generation seed (trust.seeds, or --seeds) of every row given at
trust.temperature (or --temperature), each seed in a process of its own (vLLM does not give its
GPU memory back), into <out-dir>/<row>/t<temperature>-s<seed>/<dataset>.json for each evaluation
set (trust.datasets): trust_eval's own file of generated answers ({"data": [...], "config": ...}),
which its Evaluator reads. Each item is the evaluation record with its first trust.ndoc documents,
the prompt and the output, as trust_eval's generate_responses leaves it, plus how generation ended
and eval_id (trust_score/<dataset>/<index>, the record id `atomic.label --eval` gives the
question; a record that has an eval_id keeps it, as experiment C's probe sets do). A file that exists is skipped, so a stopped run goes on with the next command.

Generation is trust_eval's ResponseGenerator with our own vLLM call: the prompt comes from its
construct_prompt (prompt file <trust.prompts>/<dataset>_refusal.json; with shot > 0 the examples
are drawn by numpy seeded with the generation seed, one answer and one refusal for shot 2), the
chat template is rendered as text and handed to vLLM with the seed, and the output is cleaned as
there. A row with `addition` (the prompt baselines) has that entry of trust.instruction_additions
appended to the file's instruction, which the examples repeat; a row's own gpu_memory_utilization
replaces trust's (a 32B model needs more than half an H200). Python's random, which orders the
examples and which trust_eval leaves unseeded, gets the generation seed too. numpy, random and torch are seeded again before each evaluation set, so a
set comes out the same whether or not the run stopped before it.

`score` runs trust_eval's Evaluator, unchanged, over every generated file of the rows given that
has no result yet, twice: as generated (<dataset>.result.json), and with our two fixed forms taken
out (<dataset>.stripped.json, scored into <dataset>.stripped.result.json): the mark on uncertain
facts (targets.hedge_mark) and the sentences about unanswered ask-points (targets.gap_sentence),
each running to the next such sentence or the end of the output; an output with nothing left
becomes the refusal (targets.refusal). The refusal sentence itself stays, as Trust-Score reads
refusals by it. When no output changes, the stripped result is the result as generated. TRUE's
verdicts (trust.true_model) are kept in <out-dir>/true_cache/ and reused: Trust-Score asks it about
many identical (passage, claim) pairs (every refusal against the same claims, the two versions of
an output), and the greedy model's verdict on a pair does not change (--no-cache asks every time).

`report` reads the results: per evaluation set and row, Trust-Score and its three parts (F1_GR,
F1_AC, F1_GC) with their halves, averaged over the generation seeds with the lowest and highest
value, as generated and stripped, into <out-dir>/report.json.

A trial run before the real one: --limit N generates only the first N records of each set, into
an --out-dir of its own (outputs_trust_smoke); score and report then work on it as on the real one.
"""
import argparse
import collections
import contextlib
import copy
import hashlib
import json
import logging
import os
import random
import re
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.common import trust_align_pin  # noqa: E402
from scripts.evaluation.select_checkpoint import _write, eos_token_ids  # noqa: E402

KIND = {"asqa": "em", "qampari": "em5"}       # Trust-Score's correctness metric; the other sets "cm"
CORRECTNESS = {                                 # F1_AC and its two halves, per kind
    "em": ("calib_str_em_f1", "calib_answered_str_em", "calib_answerable_str_em"),
    "em5": ("calib_qampari_em_f1", "calib_answered_qampari_f1_top5", "calib_answerable_qampari_f1_top5"),
    "cm": ("calib_claims_nli_f1", "calib_answered_claims_nli", "calib_answerable_claims_nli"),
}
VARIANTS = (("generated", "result"), ("stripped", "stripped.result"))
OUT_DIR = "outputs_trust"
_RUN = re.compile(r"^t(\d+(?:\.\d+)?)-s(\d+)$")
_CITATION = re.compile(r"\[\d+\]")


def run_name(temperature, seed):
    return f"t{float(temperature):g}-s{int(seed)}"


def eval_file(cfg, dataset):
    return os.path.join(cfg["paths"]["evidence"]["trust_score"], f"{dataset}_eval_top100_calibrated.json")


def prompt_file(cfg, dataset):
    return os.path.join(cfg["trust"]["prompts"], f"{dataset}_refusal.json")


def instruction_addition(cfg, row, dataset):
    """The sentence a row appends to Trust-Align's instruction on one evaluation set ("" for none)."""
    name = cfg["trust"]["rows"][row].get("addition")
    return cfg["trust"]["instruction_additions"][name][dataset] if name else ""


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


@contextlib.contextmanager
def _quiet(level):
    """trust_eval logs to the root logger at INFO, a line per item and sentence: raise its level."""
    root = logging.getLogger()
    before = root.level
    root.setLevel(level)
    try:
        yield
    finally:
        root.setLevel(before)


def strip_fixed_forms(text, templates):
    """(text, gap_then_cited): the output without the mark on uncertain facts and without the
    sentences about unanswered ask-points, each of which runs to the next one or the end of the
    output (they come last, as in the targets); the refusal when nothing is left. gap_then_cited:
    such a sentence was followed by text with a citation, which this cut away as well."""
    out = re.sub(r"\s*" + re.escape(templates["hedge_mark"]), "", text)
    pieces = out.split(templates["gap_sentence"].split("{point}")[0])
    out = pieces[0].rstrip()
    return (out if out.strip() else templates["refusal"]), any(_CITATION.search(p) for p in pieces[1:])


# ------------------------------------------------------------------ generation (GPU node)

def build_items(records, dataset, data_path, prompts, ndoc, shot, seed, addition=""):
    """The items trust_eval's generate_responses makes of the evaluation records before it
    generates: the prompt from its construct_prompt, the documents cut to the first ndoc; with
    `addition`, the instruction (in the examples too) ends with that sentence."""
    import numpy as np
    from trust_eval.config import ResponseGeneratorConfig
    from trust_eval.response_generator import ResponseGenerator

    config = ResponseGeneratorConfig(yaml_path="", data_type=dataset, prompt_file=prompts, data_file=data_path,
                                     eval_file=data_path, ndoc=ndoc, shot=shot, no_demo=shot == 0, seed=seed)
    builder = ResponseGenerator.__new__(ResponseGenerator)      # its prompt code, without loading a model
    builder.config = config
    builder.prompt_data = _json(prompts)
    if addition:
        builder.prompt_data["instruction"] = builder.prompt_data["instruction"].rstrip() + " " + addition
    random.seed(seed)
    np.random.seed(seed)
    items = []
    with _quiet(logging.ERROR):                     # a warning per item when it draws examples
        for index, record in enumerate(records):
            item = copy.deepcopy(record)
            item["prompt"] = builder.construct_prompt(item)
            item["docs"] = item["docs"][:ndoc]
            item.setdefault("eval_id", f"trust_score/{dataset}/{index}")   # a probe set's records carry their own
            items.append(item)
    return items


def clean(text):
    """trust_eval's post-processing of an output (batch_generate, then generate_responses)."""
    text = text.strip().replace("<|im_end|>", "").rstrip()
    return text[:-len("End.")] if text.endswith("End.") else text


def generate_one(row, temperature, seed, run_dir, cfg, limit=None):
    """One generation seed of one row: every evaluation set without a file in run_dir (the first
    `limit` records of each, for a trial run)."""
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    trust = cfg["trust"]
    model, shot = trust["rows"][row]["model"], int(trust["rows"][row].get("shot", 0))
    todo = [d for d in trust["datasets"] if not os.path.exists(os.path.join(run_dir, f"{d}.json"))]
    if not todo:
        return
    os.makedirs(run_dir, exist_ok=True)
    memory = trust["rows"][row].get("gpu_memory_utilization", trust["gpu_memory_utilization"])
    llm = LLM(model, dtype="bfloat16", seed=seed, max_model_len=trust["max_length"], gpu_memory_utilization=memory)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=temperature, top_p=trust["top_p"], max_tokens=trust["max_new_tokens"],
                            stop_token_ids=eos_token_ids(model))
    for dataset in todo:
        started = time.time()
        data_path, prompts = eval_file(cfg, dataset), prompt_file(cfg, dataset)
        addition = instruction_addition(cfg, row, dataset)
        items = build_items(_json(data_path)[:limit], dataset, data_path, prompts, trust["ndoc"], shot, seed, addition)
        torch.manual_seed(seed)                     # this set's sampling does not depend on the sets before it
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}],
                                               add_generation_prompt=True, tokenize=False) for item in items]
        lengths = [len(tokenizer(text)["input_ids"]) for text in texts]
        fits = [i for i, n in enumerate(lengths) if n < trust["max_length"]]      # vLLM rejects longer prompts
        outputs = dict(zip(fits, llm.generate([texts[i] for i in fits], params, use_tqdm=True)))
        for i, item in enumerate(items):
            out = outputs.get(i)
            item["output"] = clean(out.outputs[0].text) if out else ""
            item["finish_reason"] = out.outputs[0].finish_reason if out else "prompt_too_long"
            item["output_tokens"] = len(out.outputs[0].token_ids) if out else 0
            item["prompt_tokens"] = lengths[i]
        first = list(outputs[fits[0]].prompt_token_ids) if fits else []
        meta = {
            "row": row, "model": model, "shot": shot, "dataset": dataset, "temperature": temperature, "seed": seed,
            "top_p": trust["top_p"], "max_new_tokens": trust["max_new_tokens"], "max_length": trust["max_length"],
            "ndoc": trust["ndoc"], "eval_file": data_path, "prompt_file": prompts, "prompt_md5": _md5(prompts),
            "instruction_addition": addition, "gpu_memory_utilization": memory,
            "vllm": vllm.__version__, "stop_token_ids": list(params.stop_token_ids),
            "bos_tokens_at_start": next((k for k, t in enumerate(first) if t != tokenizer.bos_token_id), len(first)),
            "records": len(items), "limit": limit, "too_long": len(items) - len(fits),
            "first_prompt": texts[0] if texts else None,
            "seconds": round(time.time() - started, 1),
        }
        # ASCII JSON: trust_eval opens the file with the locale's encoding
        _write(os.path.join(run_dir, f"{dataset}.json"), json.dumps({"data": items, "config": meta}))
        print(f"{row} {run_name(temperature, seed)} {dataset}：{len(fits)} 条（{time.time() - started:.0f} 秒）", flush=True)


def generate(args, cfg):
    """Every seed of every row that is not generated yet, each in a fresh process."""
    trust = cfg["trust"]
    for dataset in trust["datasets"]:
        for path, what in ((eval_file(cfg, dataset), "评测文件"), (prompt_file(cfg, dataset), "提示词文件")):
            if not os.path.isfile(path):
                print(f"{dataset}：{what} {path} 不存在（paths.evidence.trust_score / trust.prompts）。", file=sys.stderr)
                return 1
    pinned = trust_align_pin.problems([trust["prompts"]], cfg["trust_align"]["commit"])
    if pinned:
        print("trust.prompts 的提示词文件要是钉住的 Trust-Align 提交里的原样：" + "；".join(pinned), file=sys.stderr)
        return 1
    for row in args.names:
        if row not in trust["rows"]:
            print(f"{row}：trust.rows 里没有这一行（有：{'、'.join(trust['rows'])}）。", file=sys.stderr)
            return 1
        model = trust["rows"][row]["model"]
        if not os.path.isfile(os.path.join(model, "config.json")):
            print(f"{row}：模型 {model} 不存在（没有 config.json）。", file=sys.stderr)
            return 1
        name = trust["rows"][row].get("addition")
        sentences = (trust.get("instruction_additions") or {}).get(name) or {}
        missing = [d for d in trust["datasets"] if not str(sentences.get(d) or "").strip()]
        if name and missing:
            print(f"{row}：trust.instruction_additions.{name} 里没有 {'、'.join(missing)} 的句子。", file=sys.stderr)
            return 1
    for row in args.names:
        for seed in args.seeds:
            run_dir = os.path.join(args.out_dir, row, run_name(args.temperature, seed))
            if all(os.path.exists(os.path.join(run_dir, f"{d}.json")) for d in trust["datasets"]):
                print(f"{row} {run_name(args.temperature, seed)}：已生成，跳过", flush=True)
                continue
            command = [sys.executable, os.path.abspath(__file__), "one", row, "--temperature", str(args.temperature),
                       "--seeds", str(seed), "--out-dir", args.out_dir]
            command += ["--limit", str(args.limit)] if args.limit else []
            command += (["--config", args.config] if args.config else []) + [f"--set={item}" for item in args.set]
            code = subprocess.call(command)
            if code:
                print(f"{row} {run_name(args.temperature, seed)} 生成失败（退出码 {code}），后面的没有跑。", file=sys.stderr)
                return code
    return 0


# ------------------------------------------------------------------ scoring (GPU node: TRUE)

def true_key(passage, claim):
    """The key a TRUE verdict is kept under in true_cache/ (scripts/evaluation/main_table.py reads them back)."""
    return hashlib.sha1(f"{passage}\x00{claim}".encode("utf-8")).hexdigest()


def install_true_cache(cache_dir):
    """Route trust_eval's TRUE calls through the verdicts kept in cache_dir: every file there is
    read, new verdicts go to a file of this process's own. Returns the counters."""
    import trust_eval.metrics as metrics

    os.makedirs(cache_dir, exist_ok=True)
    known = {}
    for name in sorted(os.listdir(cache_dir)):
        if name.endswith(".jsonl"):
            with open(os.path.join(cache_dir, name), encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue                    # a line cut off when its process was stopped
                    known[entry["k"]] = entry["v"]
    own = os.path.join(cache_dir, f"{socket.gethostname()}-{os.getpid()}-{int(time.time())}.jsonl")
    counts = collections.Counter(loaded=len(known))
    original = metrics._run_nli_autoais

    def cached(passage, claim, args):
        key = true_key(passage, claim)
        if key in known:
            counts["reused"] += 1
            return known[key]
        value = original(passage, claim, args)
        known[key] = value
        with open(own, "a", encoding="utf-8") as f:     # each verdict on disk at once (a call takes far longer)
            f.write(json.dumps({"k": key, "v": value}) + "\n")
        counts["asked"] += 1
        return value

    metrics._run_nli_autoais = cached
    return counts


def evaluate(path, dataset, result_path, cfg, extra):
    """trust_eval's Evaluator over one file of generated answers, into result_path."""
    from trust_eval.config import EvaluationConfig
    from trust_eval.evaluator import Evaluator

    kind = KIND.get(dataset, "cm")
    config = EvaluationConfig(yaml_path="", data_type=dataset, eval_type=kind, eval_file=path,
                              result_path=result_path, autoais_model=cfg["trust"]["true_model"])
    started = time.time()
    with _quiet(logging.WARNING):
        result = Evaluator(config).compute_metrics()
    result = {key: value.item() if hasattr(value, "item") else value for key, value in result.items()}
    result["_score"] = {"eval_type": kind, "seconds": round(time.time() - started, 1), **extra}
    _write(result_path, json.dumps(result, indent=2))
    return result


def generation_figures(items, cfg):
    return {"records": len(items), "cut_off": sum(i.get("finish_reason") == "length" for i in items),
            "too_long": sum(i.get("finish_reason") == "prompt_too_long" for i in items),
            "empty": sum(not i["output"].strip() for i in items),
            "marked": sum(cfg["targets"]["hedge_mark"] in i["output"] for i in items)}


def score_file(run_dir, dataset, cfg):
    """The two results of one generated file, those not there yet. Returns how many were made."""
    generated = os.path.join(run_dir, f"{dataset}.json")
    raw = os.path.join(run_dir, f"{dataset}.result.json")
    stripped_result = os.path.join(run_dir, f"{dataset}.stripped.result.json")
    if not os.path.exists(generated) or (os.path.exists(raw) and os.path.exists(stripped_result)):
        return 0
    made = 0
    data = _json(generated)
    if not os.path.exists(raw):
        evaluate(generated, dataset, raw, cfg, {"variant": "generated", **generation_figures(data["data"], cfg)})
        made += 1
    items, changed, cited = [], 0, 0
    for item in data["data"]:
        text, gap_then_cited = strip_fixed_forms(item["output"], cfg["targets"])
        item = {key: value for key, value in item.items() if key != "prompt"}
        if text != item["output"]:
            item["output_generated"], item["output"] = item["output"], text
            changed += 1
        cited += gap_then_cited
        items.append(item)
    extra = {"variant": "stripped", "changed": changed, "gap_then_cited": cited}
    if not changed:                                 # the same file: the same result
        result = _json(raw)
        result["_score"] = {**result["_score"], **extra}
        _write(stripped_result, json.dumps(result, indent=2))
    else:
        path = os.path.join(run_dir, f"{dataset}.stripped.json")
        _write(path, json.dumps({"data": items, "config": {**data["config"], "stripped": extra}}))
        evaluate(path, dataset, stripped_result, cfg, extra)
    return made + 1


def check_scoring(cfg):
    """What scoring needs on this machine, as messages; [] when all is there."""
    problems = []
    try:
        import trust_eval
    except ImportError as error:
        problems.append(f"导入 trust_eval 失败（{error}）：要在 trust_eval 环境里打分。")
    else:                                       # where it is installed from, checked against the pinned commit
        where = os.path.dirname(getattr(trust_eval, "__file__", None) or "")
        state = trust_align_pin.commit_of(where) if where else None
        pinned = str(cfg["trust_align"]["trust_eval"])
        print(f"trust_eval：{where or '查不到位置'}" + (f"，所在仓库的提交 {state[0][:7]}" if state else "，不在 git 仓库里")
              + (f"，有 {len(state[1])} 个文件改过" if state and state[1] else ""), flush=True)
        if state and not state[0].startswith(pinned):
            problems.append(f"trust_eval 所在仓库在提交 {state[0][:7]}，不是钉住的 {pinned}（configs/default.yaml trust_align.trust_eval）。")
    if not os.path.isdir(cfg["trust"]["true_model"]):
        problems.append(f"TRUE 模型 {cfg['trust']['true_model']} 不存在（trust.true_model）。")
    try:
        import nltk
        nltk.sent_tokenize("One sentence. Another one.")
    except LookupError:
        problems.append("NLTK 没有分句数据：在能上外网的节点上运行 "
                        "python -c \"import nltk; nltk.download('punkt_tab')\"")
    except ImportError:
        problems.append("没有装 nltk。")
    return problems


def score(args, cfg):
    problems = check_scoring(cfg)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    counts = None
    if not args.no_cache:
        cache_dir = os.path.join(args.out_dir, "true_cache", os.path.basename(cfg["trust"]["true_model"].rstrip("/")))
        counts = install_true_cache(cache_dir)
        print(f"TRUE 判定缓存：{cache_dir}，已有 {counts['loaded']} 条", flush=True)
    found = 0
    for row in args.names:
        row_dir = os.path.join(args.out_dir, row)
        runs = sorted(name for name in os.listdir(row_dir) if _RUN.match(name)) if os.path.isdir(row_dir) else []
        if not runs:
            print(f"{row}：{row_dir} 下还没有生成结果。", file=sys.stderr)
            continue
        for run in runs:
            for dataset in cfg["trust"]["datasets"]:
                started = time.time()
                made = score_file(os.path.join(row_dir, run), dataset, cfg)
                found += made
                if made:
                    reuse = f"，TRUE 新问 {counts['asked']} 次、复用 {counts['reused']} 次" if counts is not None else ""
                    print(f"{row} {run} {dataset}：打分 {made} 个（{time.time() - started:.0f} 秒{reuse}）", flush=True)
    print(f"这次打分 {found} 个结果。", flush=True)
    return 0


# ------------------------------------------------------------------ report (anywhere)

def collect(out_dir, rows):
    """{(row, temperature, variant, dataset): {seed: result}} of every result under out_dir."""
    found = collections.defaultdict(dict)
    for row in rows:
        row_dir = os.path.join(out_dir, row)
        for run in sorted(os.listdir(row_dir)) if os.path.isdir(row_dir) else []:
            m = _RUN.match(run)
            if not m:
                continue
            for name in os.listdir(os.path.join(row_dir, run)):
                for variant, suffix in VARIANTS:
                    if name.endswith(f".{suffix}.json") and not (variant == "generated" and ".stripped." in name):
                        dataset = name[:-len(f".{suffix}.json")]
                        found[row, float(m[1]), variant, dataset][int(m[2])] = _json(os.path.join(row_dir, run, name))
    return found


def figures(result, dataset):
    """The numbers reported for one result."""
    ac, answered, answerable = CORRECTNESS[KIND.get(dataset, "cm")]
    return {"TRUST": result["trust_score"], "F1_GR": result["macro_f1"], "F1_AC": result[ac],
            "F1_GC": result["answered_citation_f1"], "answered": result["answered_ratio"],
            "GR_refuse_f1": result["refuse_f1"], "GR_answerable_f1": result["answerable_f1"],
            "AC_answered": result[answered], "AC_answerable": result[answerable],
            "GC_rec": result["answered_citation_rec"], "GC_prec": result["answered_citation_prec"]}


def spread(values):
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}


def summarize(found, datasets):
    """Per (row, temperature, variant): per dataset the figures over the seeds, and the mean of
    TRUST over the datasets (per seed, over the seeds that have every dataset)."""
    summary = collections.defaultdict(dict)
    for (row, temperature, variant, dataset), by_seed in found.items():
        per_seed = {seed: figures(result, dataset) for seed, result in by_seed.items()}
        summary[row, temperature, variant][dataset] = {
            "seeds": sorted(per_seed),
            **{name: spread([f[name] for f in per_seed.values()]) for name in next(iter(per_seed.values()))},
            "per_seed": per_seed}
    for key, by_dataset in summary.items():
        seeds = set.intersection(*(set(by_dataset[d]["seeds"]) for d in datasets)) if all(
            d in by_dataset for d in datasets) else set()
        if seeds:
            by_dataset["mean"] = {"seeds": sorted(seeds), "TRUST": spread(
                [sum(by_dataset[d]["per_seed"][s]["TRUST"] for d in datasets) / len(datasets) for s in seeds])}
    return summary


def _cell(s):
    if s["n"] == 1:
        return f"{s['mean']:5.1f}"
    return f"{s['mean']:5.1f}（{s['min']:.1f}–{s['max']:.1f}）"


def report(args, cfg):
    rows = args.names or list(cfg["trust"]["rows"])
    datasets = cfg["trust"]["datasets"]
    found = collect(args.out_dir, rows)
    if not found:
        print(f"{args.out_dir} 下还没有打分结果。", file=sys.stderr)
        return 1
    summary = summarize(found, datasets)
    order = [row for row in rows if any(key[0] == row for key in summary)]
    temperatures = sorted({key[1] for key in summary}, key=lambda t: (t != cfg["trust"]["temperature"], t))
    for temperature in temperatures:
        for variant, title in (("generated", "原样"), ("stripped", "去掉标记和缺答句")):
            keys = [(row, temperature, variant) for row in order if (row, temperature, variant) in summary]
            if not keys:
                continue
            print(f"\n######## temperature {temperature:g}，{title}（多个 seed 时是平均，括号里是最低–最高）")
            for dataset in datasets + ["mean"]:
                lines = [(key[0], summary[key][dataset]) for key in keys if dataset in summary[key]]
                if not lines:
                    continue
                if dataset == "mean":
                    print("  ---- 四个评测集的 TRUST 平均")
                    for row, s in lines:
                        print(f"    {row:16s} {_cell(s['TRUST'])}   seed {','.join(map(str, s['seeds']))}")
                    continue
                print(f"  ---- {dataset}：TRUST / F1_GR / F1_AC / F1_GC / 作答比例")
                for row, s in lines:
                    print(f"    {row:16s} " + "  ".join(_cell(s[n]) for n in ("TRUST", "F1_GR", "F1_AC", "F1_GC", "answered"))
                          + f"   seed {','.join(map(str, s['seeds']))}")
                print("       分项（平均）：F1_GR 拒答 / 作答 F1；F1_AC 已答 / 可答一侧；F1_GC 召回 / 精确")
                for row, s in lines:
                    print(f"    {row:16s} " + "   ".join(
                        f"{s[a]['mean']:5.1f} / {s[b]['mean']:5.1f}" for a, b in
                        (("GR_refuse_f1", "GR_answerable_f1"), ("AC_answered", "AC_answerable"), ("GC_rec", "GC_prec"))))
    out = {f"{row}|t{temperature:g}|{variant}": value for (row, temperature, variant), value in summary.items()}
    _write(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n详细结果 -> {os.path.join(args.out_dir, 'report.json')}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("generate", "score", "report", "one"),
                        help="generate: the answers (GPU); score: Trust-Score (GPU, TRUE); report: the tables; "
                             "one: one seed of one row (what generate runs in a process of its own)")
    parser.add_argument("names", nargs="*", help="rows (trust.rows); report: all when none given")
    parser.add_argument("--temperature", type=float, help="default trust.temperature")
    parser.add_argument("--seeds", type=int, nargs="+", help="generation seeds, default trust.seeds")
    parser.add_argument("--no-cache", action="store_true", help="score: ask TRUE every time")
    parser.add_argument("--limit", type=int, help="generate: only the first N records of each set (a trial run)")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.temperature is None:
        args.temperature = float(cfg["trust"]["temperature"])
    if args.seeds is None:
        args.seeds = [int(s) for s in cfg["trust"]["seeds"]]
    if args.command in ("generate", "score", "one") and not args.names:
        parser.error(f"{args.command} needs at least one row")
    if args.limit and os.path.normpath(args.out_dir) == OUT_DIR:
        parser.error(f"--limit is for a trial run: give it an --out-dir of its own, e.g. {OUT_DIR}_smoke")
    if args.command == "one":
        if len(args.names) != 1 or len(args.seeds) != 1:
            parser.error("one takes one row and one seed")
        generate_one(args.names[0], args.temperature, args.seeds[0],
                     os.path.join(args.out_dir, args.names[0], run_name(args.temperature, args.seeds[0])), cfg,
                     args.limit)
        return 0
    return {"generate": generate, "score": score, "report": report}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
