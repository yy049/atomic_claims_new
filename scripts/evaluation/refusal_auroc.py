"""Step 15, apart: how well a row tells the questions to refuse from those it can answer, apart from
how often it refuses (plan, section 32, 10-28): the AUROC of the probability it gives the refusal.

    # GPU node, trust_eval environment, one GPU per row (vLLM keeps its memory until the process ends)
    bash scripts/evaluation/run_trust_score.sh auroc align evidence dpo-align dpo-evidence trustalign
    python scripts/evaluation/refusal_auroc.py score align          # what that runs for each row
    # anywhere: the AUROCs, the answer rates and the differences
    python scripts/evaluation/refusal_auroc.py report --trust outputs_trust --models outputs_label_models

`score` builds every prompt of the evaluation sets (trust.datasets) as step 15 generates it
(trust_score.build_items with the row's shot and the first generation seed, the chat template with
the generation prompt, tokenised as vLLM tokenises that text), puts the refusal (targets.refusal)
after it as the assistant's answer the chat template renders (so with its end-of-turn token), and
has vLLM work out the log probability of those tokens after the prompt (prompt_logprobs; nothing is
generated; vLLM reserves trust.logprob_gpu_memory_utilization of the GPU, less than for generating,
as the logits of whole prompts lie outside what it reserves). A prompt that with the refusal does not fit trust.max_length is left out, as step 15
leaves out longer prompts. Writes <out-dir>/<row>/<dataset>.json: per question eval_id, logprob
(the sum over the refusal's tokens), tokens and Trust-Score's answerability (answers_found over its
trust.ndoc documents); sets already written are skipped.

`report` sorts the questions of each set by answerability: both answerabilities say answerable /
both say unanswerable (the grouping the rule reads), and each one alone. For each row and set it
gives the AUROC of the score between the unanswerable and the answerable questions (the chance that
an unanswerable question gets the higher refusal probability; ties count half), next to the share
of each group the row answers at step 15 (every generation seed at trust.temperature, Trust-Score's
refusal rule): AUROC is how well it separates, the answer rates are where it puts its threshold.
Our answerability is the evaluation side's that step 16 stored with every answer (`eval.behaviour`
in any row's outputs.jsonl under --models). Differences (COMPARE) per pair of training runs, with
95% intervals from drawing the questions of each group of each set again (--resamples; the same
draws for every row), marked ↑↑ / ↓↓ when the intervals of both training runs lie on the same side
of 0. The rule of 10-28 for v2, on QAMPARI and DPO - SFT: intervals that hold 0 or lie above it read
as a shift of the threshold; both below 0 as separation made worse.
"""
import argparse
import collections
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import reads_as_refusal  # noqa: E402
from atomic.label import read_records  # noqa: E402
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.evaluation.trust_score import _RUN, _json, build_items, eval_file, prompt_file  # noqa: E402

OUT_DIR = "outputs_auroc"
SETS = ("asqa", "qampari", "eli5", "expertqa")
NAMES = {"asqa": "ASQA", "qampari": "QAMPARI", "eli5": "ELI5", "expertqa": "ExpertQA", "mean": "平均"}
GROUPINGS = {"both": "两种口径都判能答 / 都判不能答", "ts": "只按 Trust-Score 的可答性", "ours": "只按我们的可答性"}
STEP16_RUN = "t0.5-s42"
COMPARE = {                                     # name -> the pairs of training runs, seed 42 with 42, 43 with 43
    "dpo-evidence − evidence": [("dpo-evidence", "evidence"), ("dpo-evidence-seed43", "evidence-seed43")],
    "dpo-align − align": [("dpo-align", "align"), ("dpo-align-seed43", "align-seed43")],
    "dpo-evidence − evidence（敏感性）": [("dpo-evidence-152", "evidence"), ("dpo-evidence-seed43", "evidence-seed43")],
    "dpo-align − align（敏感性）": [("dpo-align", "align"), ("dpo-align-seed43-142", "align-seed43")],
    "evidence − align": [("evidence", "align"), ("evidence-seed43", "align-seed43")],
    "dpo-evidence − dpo-align": [("dpo-evidence", "dpo-align"), ("dpo-evidence-seed43", "dpo-align-seed43")],
    "evidence − trustalign": [("evidence", "trustalign"), ("evidence-seed43", "trustalign")],
    "dpo-evidence − trustalign": [("dpo-evidence", "trustalign"), ("dpo-evidence-seed43", "trustalign")],
    "ta-repro − ta-repro-sft": [("ta-repro", "ta-repro-sft")],
}
RULE_PAIRS = ("dpo-evidence − evidence", "dpo-align − align")


# ------------------------------------------------------------------ scoring (GPU node)

def refusal_ids(tokenizer, prompt, refusal):
    """(prompt ids as vLLM tokenises the generation prompt, ids of the refusal answer after it)."""
    user = [{"role": "user", "content": prompt}]
    head = tokenizer.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
    whole = tokenizer.apply_chat_template(user + [{"role": "assistant", "content": refusal}], tokenize=False)
    if not whole.startswith(head):
        raise ValueError("聊天模板渲染的回答不接在生成提示之后，没法只算回答部分")
    return tokenizer(head)["input_ids"], tokenizer(whole[len(head):], add_special_tokens=False)["input_ids"]


def answerable(item):
    """Trust-Score's answerability of an item: some gold answer found in one of its documents."""
    found = [0] * len(item["docs"][0]["answers_found"]) if item["docs"] else []
    for doc in item["docs"]:
        found = [a | b for a, b in zip(found, doc["answers_found"])]
    return any(found)


def score_one(row, cfg, out_dir, limit=None):
    """Every evaluation set of one row without a file in <out_dir>/<row>/."""
    import vllm
    from vllm import LLM, SamplingParams

    trust = cfg["trust"]
    model, shot = trust["rows"][row]["model"], int(trust["rows"][row].get("shot", 0))
    seed = int(trust["seeds"][0])
    folder = os.path.join(out_dir, row)
    todo = [d for d in trust["datasets"] if not os.path.exists(os.path.join(folder, f"{d}.json"))]
    if not todo:
        print(f"{row}：都算过了，跳过", flush=True)
        return
    os.makedirs(folder, exist_ok=True)
    llm = LLM(model, dtype="bfloat16", seed=seed, max_model_len=trust["max_length"],
              gpu_memory_utilization=trust["logprob_gpu_memory_utilization"])
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)
    refusal = cfg["targets"]["refusal"]
    for dataset in todo:
        started = time.time()
        data_path, prompts = eval_file(cfg, dataset), prompt_file(cfg, dataset)
        items = build_items(_json(data_path)[:limit], dataset, data_path, prompts, trust["ndoc"], shot, seed)
        ids = [refusal_ids(tokenizer, item["prompt"], refusal) for item in items]
        fits = [i for i, (head, tail) in enumerate(ids) if len(head) + len(tail) <= trust["max_length"]]
        outputs = dict(zip(fits, llm.generate([{"prompt_token_ids": ids[i][0] + ids[i][1]} for i in fits],
                                              params, use_tqdm=True)))
        found = []
        for i, item in enumerate(items):
            head, tail = ids[i]
            entry = {"eval_id": item["eval_id"], "ts_answerable": answerable(item), "tokens": len(tail)}
            if i in outputs:
                logprobs = outputs[i].prompt_logprobs
                entry["logprob"] = sum(logprobs[len(head) + k][token].logprob for k, token in enumerate(tail))
            found.append(entry)
        meta = {"row": row, "model": model, "shot": shot, "seed": seed, "dataset": dataset, "refusal": refusal,
                "eval_file": data_path, "prompt_file": prompts, "ndoc": trust["ndoc"], "max_length": trust["max_length"],
                "vllm": vllm.__version__, "records": len(items), "too_long": len(items) - len(fits),
                "refusal_tokens": ids[0][1] if ids else [],
                "bos_tokens_at_start": next((k for k, t in enumerate(ids[0][0]) if t != tokenizer.bos_token_id),
                                            len(ids[0][0])) if ids else 0,
                "seconds": round(time.time() - started, 1)}
        _write(os.path.join(folder, f"{dataset}.json"), json.dumps({"items": found, "config": meta}))
        print(f"{row} {dataset}：{len(fits)} 条（{time.time() - started:.0f} 秒）", flush=True)


def score(args, cfg):
    """Every row given, each in a process of its own."""
    rows = cfg["trust"]["rows"]
    for row in args.rows:
        if row not in rows:
            print(f"{row}：trust.rows 里没有这一行（有：{'、'.join(rows)}）。", file=sys.stderr)
            return 1
        if not os.path.isfile(os.path.join(rows[row]["model"], "config.json")):
            print(f"{row}：模型 {rows[row]['model']} 不存在（没有 config.json）。", file=sys.stderr)
            return 1
    for row in args.rows:
        command = [sys.executable, os.path.abspath(__file__), "one", row, "--out-dir", args.out_dir]
        command += ["--limit", str(args.limit)] if args.limit else []
        command += (["--config", args.config] if args.config else []) + [f"--set={item}" for item in args.set]
        code = subprocess.call(command)
        if code:
            print(f"{row} 失败（退出码 {code}），后面的没有跑。", file=sys.stderr)
            return code
    return 0


# ------------------------------------------------------------------ report (anywhere)

def auroc(order, weights):
    """The weighted chance that an unanswerable item outscores an answerable one, ties half.
    `order`: the items as (score, unanswerable) sorted by score, in tie groups (lists);
    `weights`: one weight per item in the same order, flat. None when a side weighs nothing."""
    below = total_pos = total_neg = hits = 0.0
    k = 0
    for group in order:
        neg = pos = 0.0
        for _, unanswerable in group:
            w = weights[k]
            k += 1
            if unanswerable:
                pos += w
            else:
                neg += w
        hits += pos * (below + neg / 2)
        below += neg
        total_pos += pos
        total_neg += neg
    return hits / (total_pos * total_neg) if total_pos and total_neg else None


def tie_groups(items):
    """[(score, unanswerable)] sorted and cut into groups of equal score."""
    groups, last = [], None
    for score_, label in sorted(items):
        if not groups or score_ != last:
            groups.append([])
        groups[-1].append((score_, label))
        last = score_
    return groups


def read_scores(folder):
    """row -> set -> eval_id -> entry, for the rows with every evaluation set scored."""
    found = {}
    for row in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        sets = {}
        for dataset in SETS:
            path = os.path.join(folder, row, f"{dataset}.json")
            if os.path.exists(path):
                sets[dataset] = {e["eval_id"]: e for e in _json(path)["items"]}
        if len(sets) == len(SETS):
            found[row] = sets
    return found


def ours_answerable(models_dirs):
    """eval_id -> our answerability, from step 16's records (the same for every row; a clash is an error)."""
    found = {}
    for models in models_dirs:
        for row in sorted(os.listdir(models)) if os.path.isdir(models) else []:
            for record in read_records(os.path.join(models, row, STEP16_RUN, "outputs.jsonl")).values():
                mine = record["eval"]["behaviour"] != "refuse"
                if found.setdefault(record["id"], mine) != mine:
                    raise ValueError(f"第 16 步各行记下的评测侧可答性不一致：{record['id']}")
    return found


def answer_rates(roots, rows, temperature, flag, threshold):
    """row -> eval_id -> share of the generation seeds that answered it, from step 15's files
    (a later root replaces the runs of a row in an earlier one)."""
    found = {}
    for row in rows:
        folders = []
        for root in roots:
            here = os.path.join(root, row)
            runs = [os.path.join(here, run) for run in sorted(os.listdir(here)) if _RUN.match(run)
                    and float(_RUN.match(run)[1]) == temperature] if os.path.isdir(here) else []
            folders = runs or folders
        counts = collections.defaultdict(list)
        for folder in folders:
            for dataset in SETS:
                path = os.path.join(folder, f"{dataset}.json")
                if os.path.exists(path):
                    for item in _json(path)["data"]:
                        counts[item["eval_id"]].append(not reads_as_refusal(item["output"], flag, threshold))
        if counts:
            found[row] = {i: sum(v) / len(v) for i, v in counts.items()}
    return found


def groups_of(scores, ours):
    """set -> grouping -> (answerable eval_ids, unanswerable eval_ids), from the first row's entries."""
    first = scores[sorted(scores)[0]]
    out = {}
    for dataset in SETS:
        ids = sorted(first[dataset])
        ts = {i: first[dataset][i]["ts_answerable"] for i in ids}
        out[dataset] = {
            "both": ([i for i in ids if i in ours and ts[i] and ours[i]],
                     [i for i in ids if i in ours and not ts[i] and not ours[i]]),
            "ts": ([i for i in ids if ts[i]], [i for i in ids if not ts[i]]),
            "ours": ([i for i in ids if i in ours and ours[i]], [i for i in ids if i in ours and not ours[i]]),
        }
    return out


def orders(scores, groups, grouping):
    """(row, set) -> (tie groups, eval_id of each item in their order); a question a row has no score
    for (its prompt too long) is left out of that row."""
    found = {}
    for row, sets in scores.items():
        for dataset in SETS:
            yes, no = groups[dataset][grouping]
            items = [(sets[dataset][i]["logprob"], label, i) for ids, label in ((yes, False), (no, True)) for i in ids
                     if sets[dataset].get(i, {}).get("logprob") is not None]
            ordered = tie_groups([(s, (label, i)) for s, label, i in items])
            found[row, dataset] = ([[(s, key[0]) for s, key in g] for g in ordered],
                                   [key[1] for g in ordered for _, key in g])
    return found


def level(order_ids, weight):
    order, ids = order_ids
    return auroc(order, [weight.get(i, 1) for i in ids])


def mean_of_sets(values):
    found = [values[d] for d in SETS if values.get(d) is not None]
    return sum(found) / len(found) if len(found) == len(SETS) else None


def report(args, cfg):
    scores = read_scores(args.scores)
    if not scores:
        print(f"{args.scores} 下没有四个评测集都算完的行。", file=sys.stderr)
        return 1
    try:
        ours = ours_answerable(args.models)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    temperature = float(cfg["trust"]["temperature"])
    rates = answer_rates(args.trust, sorted(scores), temperature, cfg["select"]["refusal_flag"],
                         cfg["select"]["refusal_threshold"])
    groups = groups_of(scores, ours)
    out = {"rows": sorted(scores), "groups": {d: {g: [len(a), len(b)] for g, (a, b) in v.items()} for d, v in groups.items()},
           "auroc": {}, "answered": {}, "differences": {}, "intervals": {}, "check": {}}
    lines = ["# 拒答概率的 AUROC（10-28）", "",
             f"AUROC：不能答的题比能答的题更想拒答的概率（打分是拒答句的对数概率；0.5 是分不开）。"
             f"作答比例：第 15 步温度 {temperature:g}、各生成 seed 的平均。区间按题在各组内重抽样 {args.resamples} 次。", "",
             "## 分数的核对：第 15 步各生成 seed 都拒答的题对都作答的题", "",
             "分数要是量得到想不想拒答，这里应接近 1。", "",
             "| 行 | " + " | ".join(NAMES[d] for d in SETS) + " |", "|---|" + "---|" * len(SETS)]
    for row in sorted(scores):
        cells = []
        for d in SETS:
            rate = rates.get(row, {})
            items = [(e["logprob"], rate[i] == 0) for i, e in scores[row][d].items()
                     if e.get("logprob") is not None and rate.get(i) in (0, 1)]
            order = tie_groups(items)
            value = auroc(order, [1] * len(items)) if items else None
            out["check"][f"{row}|{d}"] = value
            cells.append("—" if value is None else f"{value:.3f}")
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    lines.append("")
    for grouping, title in GROUPINGS.items():
        ordered = orders(scores, groups, grouping)
        lines += [f"## {title}", "", "题数（能答 / 不能答）：" + "，".join(
            f"{NAMES[d]} {len(groups[d][grouping][0])} / {len(groups[d][grouping][1])}" for d in SETS), "",
            "| 行 | " + " | ".join(NAMES[d] for d in list(SETS) + ["mean"]) + " | 作答比例（能答 / 不能答，QAMPARI） |",
            "|---|" + "---|" * (len(SETS) + 2)]
        for row in sorted(scores):
            values = {d: level(ordered[row, d], {}) for d in SETS}
            values["mean"] = mean_of_sets(values)
            for d, v in values.items():
                out["auroc"][f"{grouping}|{row}|{d}"] = v
            rate = rates.get(row, {})
            yes, no = groups["qampari"][grouping]
            shares = [100 * sum(rate.get(i, 0) for i in ids) / len(ids) if ids and rate else None for ids in (yes, no)]
            for d in SETS:
                for side, ids in zip(("answerable", "unanswerable"), groups[d][grouping]):
                    if rate and ids:
                        out["answered"][f"{grouping}|{row}|{d}|{side}"] = 100 * sum(rate.get(i, 0) for i in ids) / len(ids)
            lines.append(f"| {row} | " + " | ".join("—" if values[d] is None else f"{values[d]:.3f}"
                                                    for d in list(SETS) + ["mean"])
                         + " | " + " / ".join("—" if s is None else f"{s:.1f}" for s in shares) + " |")
        lines.append("")
        if grouping != "both":
            continue
        # differences, with the same draws for every row
        needed = sorted({r for pairs in COMPARE.values() for pair in pairs for r in pair if r in scores})
        rng = random.Random(args.seed)
        drawn = collections.defaultdict(list)
        for _ in range(args.resamples):
            weight = {}
            for d in SETS:
                for ids in groups[d][grouping]:
                    for i in rng.choices(ids, k=len(ids)) if ids else ():
                        weight[i] = weight.get(i, 0) + 1
            cache = {}
            for row in needed:
                for d in SETS:
                    cache[row, d] = auroc(ordered[row, d][0], [weight.get(i, 0) for i in ordered[row, d][1]])
                cache[row, "mean"] = mean_of_sets({d: cache[row, d] for d in SETS})
            for name, pairs in COMPARE.items():
                for n, (x, y) in enumerate(pairs):
                    if x in scores and y in scores:
                        for d in list(SETS) + ["mean"]:
                            if cache[x, d] is not None and cache[y, d] is not None:
                                drawn[name, n, d].append(cache[x, d] - cache[y, d])
        lines += ["### 差值（各次训练配对；两次的区间都在 0 的同一边才打箭头）", "",
                  "| 比较 | " + " | ".join(NAMES[d] for d in list(SETS) + ["mean"]) + " |",
                  "|---|" + "---|" * (len(SETS) + 1)]
        for name, pairs in COMPARE.items():
            present = [(n, x, y) for n, (x, y) in enumerate(pairs) if x in scores and y in scores]
            if not present:
                continue
            cells = []
            for d in list(SETS) + ["mean"]:
                parts, intervals = [], []
                for n, x, y in present:
                    vx, vy = out["auroc"][f"both|{x}|{d}"], out["auroc"][f"both|{y}|{d}"]
                    if vx is None or vy is None or not drawn[name, n, d]:
                        parts.append("—")
                        intervals.append(None)
                        continue
                    found = sorted(drawn[name, n, d])
                    low, high = found[int(.025 * len(found))], found[int(.975 * len(found)) - 1]
                    out["differences"][f"{name}|{n}|{d}"] = vx - vy
                    out["intervals"][f"{name}|{n}|{d}"] = [low, high]
                    parts.append(f"{vx - vy:+.3f} [{low:+.3f}, {high:+.3f}]")
                    intervals.append((low, high))
                mark = ""
                if len(intervals) >= 2 and None not in intervals:
                    mark = " ↑↑" if all(lo > 0 for lo, _ in intervals) else " ↓↓" if all(hi < 0 for _, hi in intervals) else ""
                cells.append(" / ".join(parts) + mark)
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "### 10-28 的规则（QAMPARI，DPO − SFT）", ""]
        for name in RULE_PAIRS:
            found = [out["intervals"].get(f"{name}|{n}|qampari") for n in range(len(COMPARE[name]))]
            if None in found or not found:
                lines.append(f"- {name}：缺数，判不了。")
            elif all(high < 0 for _, high in found):
                lines.append(f"- {name}：两次训练的区间都在 0 以下，这批对把区分教坏了，先查是哪类对，再考虑 follow 版。")
            elif all(high >= 0 for _, high in found):
                lines.append(f"- {name}：两次训练的区间都含 0 或在 0 以上，区分没变坏，多答是门槛的变化，v2 配平推向作答 / 拒答的对。")
            else:
                lines.append(f"- {name}：两次训练不一致（一次在 0 以下），按规则判不了，先讨论。")
        lines.append("")
    _write(os.path.join(args.scores, "report.json"), json.dumps(out, indent=1, ensure_ascii=False))
    _write(os.path.join(args.scores, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"-> {os.path.join(args.scores, 'report.md')}，{os.path.join(args.scores, 'report.json')}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("score", "one", "report"):
        one = sub.add_parser(name)
        if name == "score":
            one.add_argument("rows", nargs="+", help="rows of trust.rows")
        if name == "one":
            one.add_argument("row")
        if name in ("score", "one"):
            one.add_argument("--out-dir", default=OUT_DIR)
            one.add_argument("--limit", type=int, help="only the first N records of each set (a trial run)")
        if name == "report":
            one.add_argument("--scores", default=OUT_DIR, help="score's --out-dir")
            one.add_argument("--trust", nargs="+", default=["outputs_trust"],
                             help="step 15's output directories (answer rates); a later one replaces a row's runs")
            one.add_argument("--models", nargs="+", default=["outputs_label_models"],
                             help="step 16's output directories (our answerability)")
            one.add_argument("--resamples", type=int, default=1000)
            one.add_argument("--seed", type=int, default=0)
        one.add_argument("--config", help="yaml overriding configs/default.yaml")
        one.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.command == "one":
        score_one(args.row, cfg, args.out_dir, args.limit)
        return 0
    return {"score": score, "report": report}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
