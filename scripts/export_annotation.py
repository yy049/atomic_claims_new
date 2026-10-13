"""Blind annotation sheets for the stage-2 labels, and their scoring.

    python scripts/export_annotation.py outputs_pilot_v3 --out-dir annotation/pilot_v3
    python scripts/export_annotation.py --score annotation/pilot_v3

Export writes one sheet per dataset, <dataset>_annotate.csv: about 100 claims, one per
row, each with the question, the ask-points and the documents the pipeline saw - and
nothing the pipeline concluded. The claims are drawn evenly from the five pipeline
labels, at most four per question; rows of one question are adjacent, so its documents
are read once. key.jsonl keeps the pipeline's conclusions and sampling.json the label
counts of the whole run; both are only read by --score.

The annotator fills in:
  证据判断    支持 / 矛盾 / 不足   do the documents support the claim, contradict it, or neither?
  依据文档    e.g. 2 or 1,3        which documents the judgement rests on (optional)
  回答问题    是 / 否              does the claim give an answer, or part of one, to the question?
  问点合理    是 / 否              first row of a question only: are the ask-points right?

--score compares the filled sheets with the pipeline, per gate and per label. Rows
without a 证据判断 are skipped, so a partly annotated sheet can be scored.

The files are UTF-8 with a byte-order mark (Excel and WPS show them correctly). An
existing sheet is never overwritten, because it may hold annotations: pass --force or
another --out-dir.
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.gates import LABELS, relabel  # noqa: E402
from atomic.label import read_records  # noqa: E402

FACT, DOCS, ANSWER, POINTS, NOTE = ("证据判断(支持/矛盾/不足)", "依据文档编号", "回答问题(是/否)",
                                    "问点合理(是/否)", "备注")
FACT_VALUES = {"支持": "supported", "矛盾": "contradicted", "不足": "insufficient",
               "证据不足": "insufficient"}
YES_NO = {"是": True, "否": False, "y": True, "n": False, "yes": True, "no": False,
          "1": True, "0": False}
FACT_NAMES = {"supported": "支持", "contradicted": "矛盾", "insufficient": "不足"}


def excel_safe(value):
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def draw(records, n, cap, rng):
    """About n (record, claim) pairs: the same number from every label where the run has
    enough of them, at most `cap` per question."""
    pools = {label: [] for label in LABELS}
    for record in records:
        for claim in record["claims"]:
            pools[claim["label"]].append((record, claim))
    for pool in pools.values():
        rng.shuffle(pool)
    used = collections.Counter()
    chosen = []

    def take(label, want):
        # Questions already in the sample come first: their documents get read anyway.
        pools[label].sort(key=lambda pair: used[pair[0]["id"]] == 0)
        left = []
        for record, claim in pools[label]:
            if want > 0 and len(chosen) < n and used[record["id"]] < cap:
                used[record["id"]] += 1
                chosen.append((record, claim))
                want -= 1
            else:
                left.append((record, claim))
        pools[label] = left

    rare_first = sorted(LABELS, key=lambda label: len(pools[label]))
    for label in rare_first:
        take(label, n // len(LABELS))
    while len(chosen) < n:                      # a label ran short: the others fill the gap
        before = len(chosen)
        for label in rare_first:
            take(label, 1)
        if len(chosen) == before:
            break
    return chosen


def export(args):
    records = [relabel(record) for record in read_records(
        os.path.join(args.run_dir, "labels.jsonl")).values()]
    if not records:
        print(f"{args.run_dir}/labels.jsonl 不存在或是空的。", file=sys.stderr)
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation")
    datasets = sorted({record["dataset"] for record in records})
    sheets = {dataset: os.path.join(out_dir, f"{dataset}_annotate.csv") for dataset in datasets}
    existing = [path for path in sheets.values() if os.path.exists(path)]
    if existing and not args.force:
        print("这些表格已经存在，里面可能有标注，不会覆盖：\n  " + "\n  ".join(existing)
              + "\n换一个 --out-dir，或者确认不需要后加 --force。", file=sys.stderr)
        return 1
    os.makedirs(out_dir, exist_ok=True)

    key, sampling = [], {}
    for dataset in datasets:
        rows = [record for record in records if record["dataset"] == dataset]
        rng = random.Random(f"{args.seed}:{dataset}")
        chosen = draw(rows, args.per_dataset, args.per_question, rng)
        by_question = collections.defaultdict(list)
        for record, claim in chosen:
            by_question[record["id"]].append((record, claim))
        groups = list(by_question.values())
        rng.shuffle(groups)                     # neither the order of the questions nor the
        for group in groups:                    # order within one hints at the labels
            rng.shuffle(group)
        width = max(len(record["docs"]) for record in rows)
        header = (["编号", "问题", "问点", "陈述", FACT, DOCS, ANSWER, POINTS, NOTE]
                  + [f"文档{n}" for n in range(1, width + 1)])
        with open(sheets[dataset], "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            number = 0
            for group in groups:
                for position, (record, claim) in enumerate(group):
                    number += 1
                    row_id = f"{dataset}-{number:03d}"
                    points = "\n".join(f"{n}. {p}" for n, p in enumerate(record["ask_points"], 1))
                    docs = [f"[{doc['idx']}] {doc['title']}\n{doc['text']}" for doc in record["docs"]]
                    writer.writerow([excel_safe(cell) for cell in (
                        [row_id, record["question"], points, claim["text"], "", "", "",
                         "" if position == 0 else "—", ""]
                        + docs + [""] * (width - len(docs)))])
                    fact = claim["fact"]
                    key.append({"row": row_id, "dataset": dataset, "id": record["id"],
                                "cid": claim["cid"], "claim": claim["text"], "label": claim["label"],
                                "fact": fact["status"], "fact_unstable": fact["unstable"],
                                "supporting_docs": fact["supporting_docs"],
                                "contradicting_docs": fact["contradicting_docs"],
                                "hits": claim["hits"], "flipped": claim["flipped"]})
        population = collections.Counter(c["label"] for r in rows for c in r["claims"])
        sample = collections.Counter(claim["label"] for _, claim in chosen)
        sampling[dataset] = {"population": {label: population[label] for label in LABELS},
                             "sample": {label: sample[label] for label in LABELS},
                             "questions": len(groups)}
        print(f"{dataset}: {len(chosen)} 条陈述，来自 {len(groups)} 个问题 -> {sheets[dataset]}")
        print("   各标签条数：" + "  ".join(f"{label}={sample[label]}" for label in LABELS))
    with open(os.path.join(out_dir, "key.jsonl"), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "sampling.json"), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "seed": args.seed, "datasets": sampling}, f,
                  indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {os.path.join(out_dir, 'key.jsonl')}（里面是流水线的结论）。")
    return 0


# ------------------------------------------------------------------ scoring

def _column(row, name):
    """The cell under a header, matched by its text before the bracket."""
    stem = name.split("(")[0]
    for header, value in row.items():
        if header and header.strip().lstrip("﻿").startswith(stem):
            return (value or "").strip()
    return ""


def read_annotations(sheet_dir):
    """row id -> {"fact", "answers", "points_ok"}; values the annotator left empty or wrote
    in a form we do not know are None."""
    found, unknown = {}, collections.Counter()
    for name in sorted(os.listdir(sheet_dir)):
        if not name.endswith("_annotate.csv"):
            continue
        with open(os.path.join(sheet_dir, name), encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                fact, answer, points = (_column(row, c) for c in (FACT, ANSWER, POINTS))
                for value, known in ((fact, FACT_VALUES), (answer, YES_NO), (points, YES_NO)):
                    if value and value != "—" and value.lower() not in known:
                        unknown[value] += 1
                found[_column(row, "编号").lstrip("'")] = {
                    "fact": FACT_VALUES.get(fact), "answers": YES_NO.get(answer.lower()),
                    "points_ok": YES_NO.get(points.lower())}
    return found, unknown


def expected(label):
    """What a human should say about a claim if the pipeline's label is right."""
    return {"1": ("supported", True), "4": ("supported", True), "2": ("supported", False),
            "3": ("contradicted", None), "insufficient": ("insufficient", None)}[label]


def score_rows(rows, population=None):
    """rows: [(key entry, annotation)] with a fact judgement."""
    table = collections.Counter((entry["fact"], human["fact"]) for entry, human in rows)
    answered = [(bool(entry["hits"]), human["answers"]) for entry, human in rows
                if human["answers"] is not None]
    per_label = {}
    for label in LABELS:
        mine = [(entry, human) for entry, human in rows if entry["label"] == label]
        fact, answers = expected(label)
        right = [human["fact"] == fact and (answers is None or human["answers"] is None
                                           or human["answers"] == answers)
                 for _, human in mine]
        per_label[label] = {"n": len(mine), "agree": round(sum(right) / len(mine), 4) if mine else None}
    result = {
        "annotated": len(rows),
        "fact_gate": {
            "accuracy": round(sum(n for (ours, theirs), n in table.items() if ours == theirs)
                              / len(rows), 4),
            "pipeline_vs_human": {ours: {theirs: table[(ours, theirs)] for theirs in FACT_NAMES}
                                  for ours in FACT_NAMES}},
        "answer_gate": {
            "annotated": len(answered),
            "accuracy": round(sum(ours == theirs for ours, theirs in answered) / len(answered), 4)
            if answered else None,
            "pipeline_hit__human_no": sum(ours and not theirs for ours, theirs in answered),
            "pipeline_no_hit__human_yes": sum(theirs and not ours for ours, theirs in answered)},
        "label_agreement": per_label,
    }
    if population:                              # the sample is stratified: weight the labels back
        total = sum(population[label] for label in LABELS if per_label[label]["n"])
        if total:
            result["label_agreement_weighted"] = round(sum(
                population[label] * per_label[label]["agree"]
                for label in LABELS if per_label[label]["n"]) / total, 4)
    return result


def score(sheet_dir):
    with open(os.path.join(sheet_dir, "key.jsonl"), encoding="utf-8") as f:
        key = [json.loads(line) for line in f]
    with open(os.path.join(sheet_dir, "sampling.json"), encoding="utf-8") as f:
        sampling = json.load(f)["datasets"]
    humans, unknown = read_annotations(sheet_dir)
    rows = [(entry, humans[entry["row"]]) for entry in key
            if humans.get(entry["row"], {}).get("fact")]
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    if not rows:
        print("还没有填写任何“证据判断”。", file=sys.stderr)
        return 1
    report = {}
    for dataset in sorted({entry["dataset"] for entry, _ in rows}):
        mine = [(entry, human) for entry, human in rows if entry["dataset"] == dataset]
        report[dataset] = score_rows(mine, sampling.get(dataset, {}).get("population"))
        judged = [h["points_ok"] for row, h in humans.items()
                  if row.startswith(dataset + "-") and h["points_ok"] is not None]
        if judged:
            report[dataset]["ask_points"] = {"questions": len(judged),
                                             "reasonable": round(sum(judged) / len(judged), 4)}
    report["all"] = score_rows(rows)
    with open(os.path.join(sheet_dir, "score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for name, figures in report.items():
        print(f"\n===== {name}：已标注 {figures['annotated']} 条 =====")
        fact = figures["fact_gate"]
        print(f"事实关：与人工一致 {fact['accuracy']:.1%}")
        print("  流水线＼人工   " + "".join(f"{FACT_NAMES[t]:>6}" for t in FACT_NAMES))
        for ours in FACT_NAMES:
            print(f"  {FACT_NAMES[ours]:<10}" + "".join(
                f"{fact['pipeline_vs_human'][ours][theirs]:>8}" for theirs in FACT_NAMES))
        answer = figures["answer_gate"]
        if answer["annotated"]:
            print(f"回答关：与人工一致 {answer['accuracy']:.1%}（{answer['annotated']} 条；"
                  f"流水线判回答而人工判否 {answer['pipeline_hit__human_no']}，"
                  f"流水线判否而人工判回答 {answer['pipeline_no_hit__human_yes']}）")
        print("各标签与人工一致的比例：" + "  ".join(
            f"{label}={v['agree']:.0%}({v['n']})" for label, v in figures["label_agreement"].items()
            if v["n"]))
        if "label_agreement_weighted" in figures:
            print(f"按全量标签分布加权后的一致率：{figures['label_agreement_weighted']:.1%}")
        if "ask_points" in figures:
            print(f"问点合理：{figures['ask_points']['reasonable']:.1%}"
                  f"（{figures['ask_points']['questions']} 个问题）")
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'score.json')}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?", help="a finished atomic.label run, e.g. outputs_pilot_v3")
    parser.add_argument("--out-dir", help="where the sheets go (default <run_dir>/annotation)")
    parser.add_argument("--per-dataset", type=int, default=100, help="claims per dataset")
    parser.add_argument("--per-question", type=int, default=4, help="at most this many claims of one question")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="overwrite existing sheets")
    parser.add_argument("--score", metavar="DIR", help="score the filled sheets in DIR")
    args = parser.parse_args(argv)
    if args.score:
        return score(args.score)
    if not args.run_dir:
        parser.error("give a run directory to export from, or --score DIR")
    return export(args)


if __name__ == "__main__":
    sys.exit(main())
