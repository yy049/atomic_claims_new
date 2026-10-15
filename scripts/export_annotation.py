"""Blind annotation sheets for the stage-2 labels, and their scoring.

    python scripts/export_annotation.py outputs_pilot_v3 --out-dir annotation/pilot_v3
    python scripts/export_annotation.py --score annotation/pilot_v3
    python scripts/export_annotation.py --score annotation/pilot_v3 --run outputs_pilot_v4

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
without a 证据判断 are skipped, so a partly annotated sheet can be scored. With --run the
same annotations are compared with a later run of the pipeline on the same questions
(claims are matched by question id and claim id), which turns the sheets into a fixed
development set; the result goes to score.<run>.json.

Every label is drawn as often as every other, so the plain precision and recall describe
the sheet; weighted_gates weights every row by the size of its stratum in the run and adds
95% intervals from resampling within the strata. The within-label samples also favour
questions that already have a claim in the sheet, which no weighting undoes.

    python scripts/export_annotation.py outputs_label_full --responses --per-dataset 150 \
        --second 100 --avoid outputs_pilot_v5 outputs_label_smoke --out-dir annotation/claims_full

--responses also draws the claims of the dataset's positive and negative responses
(responses.jsonl): every label becomes a gold-side and a response-side stratum, drawn
evenly, and --score weights the strata back by their size in the run. A question that
comes with several records (other documents) is drawn from one record only. --avoid
leaves out the questions of earlier runs or sheets (the prompts were tuned on them).
--second N copies whole questions, about N rows, into second/ for a second annotator;
--score then also reports how the two annotators agree.

    python scripts/export_annotation.py outputs_label_full --records \
        --avoid outputs_pilot_v5 outputs_label_smoke annotation/claims_full --out-dir annotation/records_full

--records writes records.csv, one row per record: the question, the documents and, at the
far right, the target answer written by --targets. The records are drawn per cell of "the
dataset answers or refuses" x "the evidence answers or refuses" (RECORD_QUOTAS), one per
question. The annotator says whether the documents answer the question (能 / 部分 / 不能),
then whether the target says anything the documents do not (有 / 没有) and whether it
answers the question (是 / 否); refusals leave those two empty. --score reports every cell,
and per dataset, weighted by the size of the cells, how often each answer-or-refuse rule
(the dataset's, and targets.when_dataset_refuses evidence / certain / follow) agrees with
the annotator, and by how much the evidence rule beats each other one, with 95% intervals.

    python scripts/export_annotation.py outputs_pilot_v5 --readings --out-dir annotation/readings_v5
    python scripts/export_annotation.py --score annotation/readings_v5

--readings writes one sheet, readings.csv, with the questions whose ask-points were split
by the readings of a name ("Batman (1989 film)" / "Batman (1966 film)"): one row per
question, with the name, the readings, the ask-points and the documents. The annotator
fills in 拆分判断: 合理 (the readings are different things of that name and the question
makes sense for each), 不该拆 (the question asks one thing: one ask-point would be
better) or 拆错了 (the question is ambiguous, but these are not the right readings).

The files are UTF-8 with a byte-order mark (Excel and WPS show them correctly); a sheet
saved back as plain "CSV" by a Chinese Excel (GBK) is read as well. An existing sheet is never overwritten, because it may hold annotations: pass --force or
another --out-dir.
"""
import argparse
import collections
import copy
import csv
import io
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.gates import LABELS, relabel  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.targets import render, settle_behaviour, written_facts  # noqa: E402

FACT, DOCS, ANSWER, POINTS, NOTE = ("证据判断(支持/矛盾/不足)", "依据文档编号", "回答问题(是/否)",
                                    "问点合理(是/否)", "备注")
FACT_VALUES = {"支持": "supported", "矛盾": "contradicted", "不足": "insufficient",
               "证据不足": "insufficient"}
YES_NO = {"是": True, "否": False, "y": True, "n": False, "yes": True, "no": False,
          "1": True, "0": False}
FACT_NAMES = {"supported": "支持", "contradicted": "矛盾", "insufficient": "不足"}
GROUPS = ("gold", "response")                   # where a claim of the second round comes from
GROUP_NAMES = {"gold": "标准答案侧", "response": "回答侧"}
SECOND = "second"                               # the sheets of the second annotator
BOOTSTRAP_DRAWS = 1000                          # resamples behind every 95% interval

# Weighted figures of the claim sheets: name -> (the claims counted, those among them that
# score), each a test of (key entry, annotation). "usable" claims are labels 1 and 4, the
# ones a target answer is written from; the human counterpart is supported and answering.
GATE_FIGURES = {
    "fact_accuracy": (lambda e, h: True, lambda e, h: e["fact"] == h["fact"]),
    "support_precision": (lambda e, h: e["fact"] == "supported", lambda e, h: h["fact"] == "supported"),
    "support_recall": (lambda e, h: h["fact"] == "supported", lambda e, h: e["fact"] == "supported"),
    "hit_precision": (lambda e, h: h["answers"] is not None and bool(e["hits"]), lambda e, h: h["answers"]),
    "hit_recall": (lambda e, h: bool(h["answers"]), lambda e, h: bool(e["hits"])),
    "usable_precision": (lambda e, h: e["label"] in ("1", "4") and h["answers"] is not None,
                         lambda e, h: h["fact"] == "supported" and h["answers"]),
    "usable_recall": (lambda e, h: h["fact"] == "supported" and bool(h["answers"]),
                      lambda e, h: e["label"] in ("1", "4")),
}
GATE_FIGURE_NAMES = {"fact_accuracy": "事实关一致", "support_precision": "判支持的准确率",
                     "support_recall": "人工判支持的被找回", "hit_precision": "判回答的准确率",
                     "hit_recall": "人工判回答的被找回", "usable_precision": "①④ 的准确率",
                     "usable_recall": "人工判有支持且回答的被标成 ①④"}
FOUR_CAUSES = {"fact": "事实关支持得不明确", "answer": "回答关换问法后变了", "both": "两者都有"}


SPLIT = "拆分判断(合理/不该拆/拆错了)"
SPLIT_VALUES = {"合理": "right", "不该拆": "no_split", "拆错了": "wrong_split", "拆错": "wrong_split"}
SPLIT_NAMES = {"right": "合理", "no_split": "不该拆", "wrong_split": "拆错了"}
READINGS_SHEET, READINGS_KEY = "readings.csv", "readings_key.jsonl"

ANSWERABLE, UNSUPPORTED, ON_TOPIC, TARGET = ("文档能否回答(能/部分/不能)", "回答有无无据内容(有/没有)",
                                             "回答是否切题(是/否)", "目标回答")
ANSWERABLE_VALUES = {"能": "yes", "部分": "partial", "不能": "no"}
HAS_VALUES = {"有": True, "没有": False, "无": False}
RECORDS_SHEET, RECORDS_KEY, RECORDS_SAMPLING = "records.csv", "records_key.jsonl", "records_sampling.json"

# Rows of the records sheet per cell of "the dataset answers or refuses" x "the evidence
# answers or refuses". Where the dataset refuses and the evidence answers, ELI5 is cut by
# whether a certain fact is written, which is what targets.when_dataset_refuses: certain
# turns on. QAMPARI has too few records where the dataset answers and the evidence refuses
# (27) to sample.
RECORD_QUOTAS = {
    "asqa": {"dataset_refuses/ours_answer": 25, "dataset_answers/ours_refuse": 15,
             "both_answer": 10, "both_refuse": 5},
    "eli5": {"dataset_refuses/ours_answer/certain": 15, "dataset_refuses/ours_answer/uncertain_only": 15,
             "dataset_answers/ours_refuse": 15, "both_answer": 10, "both_refuse": 5},
    "qampari": {"dataset_refuses/ours_answer": 20, "both_answer": 10, "both_refuse": 5},
}
CELL_NAMES = {"dataset_refuses/ours_answer": "数据集拒答、我们作答",
              "dataset_answers/ours_refuse": "数据集作答、我们拒答",
              "both_answer": "两边都答", "both_refuse": "两边都拒",
              "certain": "有确定事实", "uncertain_only": "只有不确定事实"}
# Task four: the dataset's positive response next to our target answer. New records are
# drawn where both answer (to compare the answers) and where both refuse (for the
# answerability of the largest cells, which task three drew least); task three's records
# where the dataset answers come back for the dataset's answer.
COMPARE_SHEET, COMPARE_KEY, COMPARE_SAMPLING = "compare.csv", "compare_key.jsonl", "compare_sampling.json"
COMPARE_QUOTAS = {dataset: {"both_answer": 20, "both_refuse": 15} for dataset in ("asqa", "eli5", "qampari")}
AGAIN_CELLS = ("both_answer", "dataset_answers/ours_refuse")
A_UNSUPPORTED, A_ON_TOPIC = "回答A有无无据内容(有/没有)", "回答A是否切题(是/否)"
B_UNSUPPORTED, B_ON_TOPIC = "回答B有无无据内容(有/没有)", "回答B是否切题(是/否)"
BETTER = "哪个更好(A/B/差不多)"
BETTER_VALUES = {"a": "A", "b": "B", "差不多": "tie", "一样": "tie"}
ALREADY = "—"                                   # answerability judged in task three
SIDE_NAMES = {"ours": "我们", "dataset": "数据集正例"}

RULES = ("dataset", "evidence", "certain", "follow")
RULE_NAMES = {"dataset": "数据集", "evidence": "照证据", "certain": "有确定事实才答", "follow": "跟数据集拒答"}


def excel_safe(value):
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def _docs(record):
    return [f"[{doc['idx']}] {doc['title']}\n{doc['text']}" for doc in record["docs"]]


def avoided_questions(paths, records):
    """The normalised questions of earlier runs (their labels.jsonl) and sheets (their key
    files), or None when a path has neither. `records` (id -> record of this run) resolves
    the record ids a key file names."""
    found = set()
    for path in paths or []:
        files = [os.path.join(path, name) for name in ("labels.jsonl", "key.jsonl", READINGS_KEY, RECORDS_KEY)
                 if os.path.exists(os.path.join(path, name))]
        if not files:
            print(f"--avoid {path}：里面既没有 labels.jsonl，也没有标注表的 key 文件。", file=sys.stderr)
            return None
        for file in files:
            for entry in read_records(file).values() if file.endswith("labels.jsonl") else _jsonl(file):
                if entry.get("question"):
                    found.add(normalize(entry["question"]))
                if entry.get("id") in records:
                    found.add(normalize(records[entry["id"]]["question"]))
    return found


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def claim_pairs(records, responses=None):
    """(record, claim, stratum, source) for every claim of the records. With `responses`
    (id -> response-side record), the claims of the positive and negative responses too,
    and the stratum names the side as well as the label."""
    for record in records:
        for claim in record["claims"]:
            yield (record, claim, claim["label"] if responses is None else f"gold:{claim['label']}", "gold")
        response = (responses or {}).get(record["id"]) or {}
        for side in ("chosen", "rejected"):
            if isinstance(response.get(side), dict):
                for claim in response[side].get("claims") or []:
                    yield record, claim, f"response:{claim['label']}", side


def draw(pairs, n, cap, rng, strata=LABELS):
    """About n of `pairs` (from `claim_pairs`): the same number from every stratum where the
    run has enough of them, at most `cap` per question. A question that comes with several
    records (other documents) is drawn from one of them only, so its rows share one set of
    documents."""
    pools = {stratum: [] for stratum in strata}
    for pair in pairs:
        pools[pair[2]].append(pair)
    for pool in pools.values():
        rng.shuffle(pool)
    questions = {}

    def question(record):
        if record["id"] not in questions:
            questions[record["id"]] = normalize(record["question"])
        return questions[record["id"]]

    used = collections.Counter()                # question -> claims drawn
    bound = {}                                  # question -> the record they are drawn from
    chosen = []

    def take(stratum, want):
        # Questions already in the sample come first: their documents get read anyway.
        pools[stratum].sort(key=lambda pair: used[question(pair[0])] == 0)
        left = []
        for pair in pools[stratum]:
            record = pair[0]
            key = question(record)
            if (want > 0 and len(chosen) < n and used[key] < cap
                    and bound.get(key, record["id"]) == record["id"]):
                bound[key] = record["id"]
                used[key] += 1
                chosen.append(pair)
                want -= 1
            else:
                left.append(pair)
        pools[stratum] = left

    rare_first = sorted(strata, key=lambda stratum: len(pools[stratum]))
    for stratum in rare_first:
        take(stratum, n // len(strata))
    while len(chosen) < n:                      # a stratum ran short: the others fill the gap
        before = len(chosen)
        for stratum in rare_first:
            take(stratum, 1)
        if len(chosen) == before:
            break
    return chosen


def _refuse_existing(paths):
    existing = [path for path in paths if os.path.exists(path)]
    if existing:
        print("这些表格已经存在，里面可能有标注，不会覆盖：\n  " + "\n  ".join(existing)
              + "\n换一个 --out-dir，或者确认不需要后加 --force。", file=sys.stderr)
    return bool(existing)


def _write_sheet(path, header, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow([excel_safe(cell) for cell in row])


def export(args):
    labels = read_records(os.path.join(args.run_dir, "labels.jsonl"))
    records = [relabel(record) for record in labels.values()]
    if not records:
        print(f"{args.run_dir}/labels.jsonl 不存在或是空的。", file=sys.stderr)
        return 1
    responses = None
    if args.responses:
        responses = {record_id: relabel(record) for record_id, record in read_records(
            os.path.join(args.run_dir, "responses.jsonl")).items()}
        if not responses:
            print(f"{args.run_dir}/responses.jsonl 不存在或是空的：先跑 --responses。", file=sys.stderr)
            return 1
    avoided = avoided_questions(args.avoid, labels)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation")
    datasets = sorted({record["dataset"] for record in records})
    sheets = {dataset: os.path.join(out_dir, f"{dataset}_annotate.csv") for dataset in datasets}
    seconds = {dataset: os.path.join(out_dir, SECOND, f"{dataset}_annotate.csv") for dataset in datasets}
    if not args.force and _refuse_existing(list(sheets.values()) + list(seconds.values())):
        return 1
    os.makedirs(out_dir, exist_ok=True)
    strata = list(LABELS) if responses is None else [f"{g}:{label}" for g in GROUPS for label in LABELS]
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")

    key, sampling = [], {}
    for number, dataset in enumerate(datasets):
        everything = [record for record in records if record["dataset"] == dataset]
        rows = [record for record in everything if normalize(record["question"]) not in avoided]
        rng = random.Random(f"{args.seed}:{dataset}")
        chosen = draw(claim_pairs(rows, responses), args.per_dataset, args.per_question, rng, strata)
        by_question = collections.defaultdict(list)
        for pair in chosen:
            by_question[pair[0]["id"]].append(pair)
        groups = list(by_question.values())
        rng.shuffle(groups)                     # neither the order of the questions nor the
        for group in groups:                    # order within one hints at the labels
            rng.shuffle(group)
        width = max(len(record["docs"]) for record in rows)
        header = (["编号", "问题", "问点", "陈述", FACT, DOCS, ANSWER, POINTS, NOTE]
                  + [f"文档{n}" for n in range(1, width + 1)])
        lines, row_number = [], 0
        for group in groups:
            lines.append([])
            for position, (record, claim, stratum, source) in enumerate(group):
                row_number += 1
                row_id = f"{dataset}-{row_number:03d}"
                points = "\n".join(f"{n}. {p}" for n, p in enumerate(record["ask_points"], 1))
                docs = _docs(record)
                lines[-1].append([row_id, record["question"], points, claim["text"], "", "", "",
                                  "" if position == 0 else "—", ""] + docs + [""] * (width - len(docs)))
                fact = claim["fact"]
                entry = {"row": row_id, "dataset": dataset, "id": record["id"],
                         "cid": claim["cid"], "claim": claim["text"], "label": claim["label"],
                         "fact": fact["status"], "fact_unstable": fact["unstable"],
                         "supporting_docs": fact["supporting_docs"],
                         "contradicting_docs": fact["contradicting_docs"],
                         "hits": claim["hits"], "flipped": claim["flipped"]}
                if responses is not None:
                    entry.update(source=source, stratum=stratum, question=record["question"])
                key.append(entry)
        _write_sheet(sheets[dataset], header, [line for group in lines for line in group])
        population = collections.Counter(pair[2] for pair in claim_pairs(everything, responses))
        sample = collections.Counter(pair[2] for pair in chosen)
        sampling[dataset] = {"population": {stratum: population[stratum] for stratum in strata},
                             "sample": {stratum: sample[stratum] for stratum in strata},
                             "questions": len(groups)}
        print(f"{dataset}: {len(chosen)} 条陈述，来自 {len(groups)} 个问题 -> {sheets[dataset]}")
        print("   各层条数：" + "  ".join(f"{stratum}={sample[stratum]}" for stratum in strata))
        if args.second:                         # whole questions, about an even share of N rows
            want = args.second // len(datasets) + (number < args.second % len(datasets))
            order = list(range(len(lines)))
            random.Random(f"{args.seed}:{dataset}:{SECOND}").shuffle(order)
            picked, taken = set(), 0
            for index in order:
                if taken >= want:
                    break
                picked.add(index)
                taken += len(lines[index])
            _write_sheet(seconds[dataset], header,
                         [line for index, group in enumerate(lines) if index in picked for line in group])
            print(f"   第二人重标：{taken} 条，来自 {len(picked)} 个问题 -> {seconds[dataset]}")
    with open(os.path.join(out_dir, "key.jsonl"), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "sampling.json"), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "seed": args.seed, "avoid": args.avoid or [],
                   "datasets": sampling}, f, indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {os.path.join(out_dir, 'key.jsonl')}（里面是流水线的结论）。")
    return 0


def has_certain(target):
    return any(fact["level"] == "1" for fact in written_facts(target))


def record_cell(target, quotas):
    """The cell of a target record: does the dataset answer, does the evidence alone answer
    (whatever targets.when_dataset_refuses says). A cell that `quotas` cuts by certainty
    gets "/certain" or "/uncertain_only"."""
    theirs = not target["chosen_refuses"]
    ours = (target.get("evidence_behaviour") or target["behaviour"]) != "refuse"
    cell = ("both_answer" if theirs and ours else "both_refuse" if not (theirs or ours)
            else "dataset_answers/ours_refuse" if theirs else "dataset_refuses/ours_answer")
    if f"{cell}/certain" in quotas:
        cell += "/certain" if has_certain(target) else "/uncertain_only"
    return cell


def cell_name(cell):
    parts = cell.split("/")
    base = "/".join(parts[:2]) if parts[0].startswith("dataset_") else parts[0]
    rest = parts[2:] if parts[0].startswith("dataset_") else parts[1:]
    return CELL_NAMES[base] + "".join(f"（{CELL_NAMES[part]}）" for part in rest)


def draw_records(labels, targets, quotas_of, avoided, seed, tag):
    """Records drawn per cell (`record_cell` under RECORD_QUOTAS, so that the cells match
    task three's), one per question: ([(dataset, cell, record id)] in a random order,
    {dataset: {cell: {"population", "sample"}}}). `quotas_of` says how many to draw."""
    population = collections.defaultdict(collections.Counter)
    candidates = collections.defaultdict(list)
    without_chosen = 0
    for record_id, target in targets.items():
        record = labels.get(record_id)
        quotas = RECORD_QUOTAS.get(target["dataset"])
        if record is None or quotas is None:
            continue
        if not record.get("chosen"):            # the dataset ships no positive response
            without_chosen += 1
            continue
        cell = record_cell(target, quotas)
        population[target["dataset"]][cell] += 1
        if normalize(record["question"]) not in avoided:
            candidates[(target["dataset"], cell)].append(record_id)
    if without_chosen:
        print(f"{without_chosen} 条记录数据集的正例回答是空的，不参与抽样")
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")

    chosen, sampling = [], {}
    for dataset, quotas in quotas_of.items():
        if dataset not in population:
            continue
        rng = random.Random(f"{seed}:{tag}:{dataset}")
        used, sample = set(), {}
        for cell, want in quotas.items():
            pool = sorted(candidates[(dataset, cell)])
            rng.shuffle(pool)
            taken = 0
            for record_id in pool:
                question = normalize(labels[record_id]["question"])
                if taken < want and question not in used:
                    used.add(question)
                    chosen.append((dataset, cell, record_id))
                    taken += 1
            sample[cell] = taken
            if taken < want:
                print(f"  {dataset} {cell_name(cell)}：只有 {taken} 条可抽，少于 {want} 条", file=sys.stderr)
        sampling[dataset] = {cell: {"population": population[dataset][cell], "sample": sample.get(cell, 0)}
                             for cell in sorted(population[dataset])}
        print(f"{dataset}: " + "  ".join(f"{cell_name(cell)} {sample[cell]}" for cell in quotas))
    random.Random(f"{seed}:{tag}").shuffle(chosen)           # the order hints at nothing
    return chosen, sampling


def export_records(args):
    """Task three: records drawn per cell, one per question, with the target answer."""
    labels = read_records(os.path.join(args.run_dir, "labels.jsonl"))
    targets = read_records(os.path.join(args.run_dir, "targets.jsonl"))
    if not targets:
        print(f"{args.run_dir}/targets.jsonl 不存在或是空的：先跑 --targets。", file=sys.stderr)
        return 1
    avoided = avoided_questions(args.avoid, labels)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation")
    sheet = os.path.join(out_dir, RECORDS_SHEET)
    if not args.force and _refuse_existing([sheet]):
        return 1
    chosen, sampling = draw_records(labels, targets, RECORD_QUOTAS, avoided, args.seed, "records")

    width = max(len(labels[record_id]["docs"]) for _, _, record_id in chosen)
    header = (["编号", "问题", ANSWERABLE, DOCS, UNSUPPORTED, ON_TOPIC, NOTE]
              + [f"文档{n}" for n in range(1, width + 1)] + [TARGET])
    rows, key = [], []
    for number, (dataset, cell, record_id) in enumerate(chosen, 1):
        record, target = labels[record_id], targets[record_id]
        row_id = f"rec-{number:03d}"
        docs = _docs(record)
        rows.append([row_id, record["question"], "", "", "", "", ""] + docs + [""] * (width - len(docs))
                    + [target["target"]])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                    "stratum": cell, "dataset_refuses": target["chosen_refuses"],
                    "ours": target.get("evidence_behaviour") or target["behaviour"],
                    "behaviour": target["behaviour"], "certain": has_certain(target),
                    "facts": [[fact["text"], fact["level"]] for fact in written_facts(target)],
                    "target": target["target"], "chosen": record["chosen"]})
    _write_sheet(sheet, header, rows)
    with open(os.path.join(out_dir, RECORDS_KEY), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, RECORDS_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "seed": args.seed, "avoid": args.avoid or [],
                   "strata": sampling}, f, indent=2, ensure_ascii=False)
    print(f"{len(rows)} 条记录 -> {sheet}")
    print(f"标注时不要打开 {os.path.join(out_dir, RECORDS_KEY)}（里面是数据集和流水线的结论）。")
    return 0


def ours_text(target, cfg_targets):
    """Our target answer as task four shows it: without the mark on uncertain facts and the
    sentences on unanswered ask-points, which the dataset's responses never have and which
    are not judged anyway, so that A and B do not give themselves away."""
    return render(settle_behaviour(copy.deepcopy(target), cfg_targets), cfg_targets, marks=False)


def export_compare(args):
    """Task four (see COMPARE_QUOTAS): one record a row, its documents, and the two answers
    as A and B in a random order."""
    records_dir = args.compare
    if not os.path.exists(os.path.join(records_dir, RECORDS_KEY)):
        print(f"--compare {records_dir}：里面没有任务三的 {RECORDS_KEY}。", file=sys.stderr)
        return 1
    labels = read_records(os.path.join(args.run_dir, "labels.jsonl"))
    targets = read_records(os.path.join(args.run_dir, "targets.jsonl"))
    if not targets:
        print(f"{args.run_dir}/targets.jsonl 不存在或是空的：先跑 --targets。", file=sys.stderr)
        return 1
    avoided = avoided_questions((args.avoid or []) + [records_dir], labels)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation")
    sheet = os.path.join(out_dir, COMPARE_SHEET)
    if not args.force and _refuse_existing([sheet]):
        return 1
    cfg = load_config()["targets"]
    new, sampling = draw_records(labels, targets, COMPARE_QUOTAS, avoided, args.seed, "compare")
    again = [(entry["dataset"], entry["stratum"], entry["id"], entry["row"])
             for entry in _jsonl(os.path.join(records_dir, RECORDS_KEY)) if entry["stratum"] in AGAIN_CELLS]
    missing = [record_id for _, _, record_id, _ in again if record_id not in targets or record_id not in labels]
    if missing:
        print(f"{args.run_dir} 里找不到任务三的 {len(missing)} 条记录：{missing[:3]}", file=sys.stderr)
        return 1
    print("任务三里数据集作答的记录再标一次数据集的回答：" + "  ".join(
        f"{cell_name(cell)} {n}" for cell, n in collections.Counter(cell for _, cell, _, _ in again).items()))
    chosen = [(dataset, cell, record_id, None) for dataset, cell, record_id in new] + again
    random.Random(f"{args.seed}:compare:rows").shuffle(chosen)
    sides = random.Random(f"{args.seed}:compare:sides")

    width = max(len(labels[record_id]["docs"]) for _, _, record_id, _ in chosen)
    header = (["编号", "问题", ANSWERABLE, DOCS, A_UNSUPPORTED, A_ON_TOPIC, B_UNSUPPORTED, B_ON_TOPIC, BETTER, NOTE]
              + [f"文档{n}" for n in range(1, width + 1)] + ["回答A", "回答B"])
    rows, key = [], []
    for number, (dataset, cell, record_id, task3_row) in enumerate(chosen, 1):
        record, target = labels[record_id], targets[record_id]
        row_id = f"cmp-{number:03d}"
        ours, theirs = ours_text(target, cfg), record["chosen"]
        ours_first = sides.random() < 0.5
        prefill = ALREADY if task3_row else ""
        docs = _docs(record)
        rows.append([row_id, record["question"], prefill, prefill, "", "", "", "", "", ""]
                    + docs + [""] * (width - len(docs)) + ([ours, theirs] if ours_first else [theirs, ours]))
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                    "stratum": cell, "task3_row": task3_row, "a": "ours" if ours_first else "dataset",
                    "dataset_refuses": target["chosen_refuses"],
                    "ours": target.get("evidence_behaviour") or target["behaviour"],
                    "behaviour": target["behaviour"], "certain": has_certain(target),
                    "ours_text": ours, "target": target["target"], "dataset_text": theirs})
    _write_sheet(sheet, header, rows)
    with open(os.path.join(out_dir, COMPARE_KEY), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, COMPARE_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "seed": args.seed, "avoid": args.avoid or [],
                   "records_dir": records_dir, "strata": sampling}, f, indent=2, ensure_ascii=False)
    print(f"{len(rows)} 条记录 -> {sheet}（新抽 {len(new)} 条，任务三的 {len(again)} 条）")
    print(f"标注时不要打开 {os.path.join(out_dir, COMPARE_KEY)}（里面写着哪个回答是谁的）。")
    return 0


def export_readings(args):
    """The questions of a run whose ask-points come from readings, for a human to say
    whether the split is right. Nothing is hidden here: the split itself is judged."""
    records = [record for record in read_records(os.path.join(args.run_dir, "labels.jsonl")).values()
               if record.get("readings")]
    if not records:
        print(f"{args.run_dir}/labels.jsonl 里没有按同名对象拆分问点的题。", file=sys.stderr)
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation")
    sheet = os.path.join(out_dir, READINGS_SHEET)
    if os.path.exists(sheet) and not args.force:
        print(f"{sheet} 已经存在，里面可能有标注，不会覆盖。\n换一个 --out-dir，或者确认不需要后加 --force。",
              file=sys.stderr)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    chosen, seen = [], set()
    for dataset in sorted({record["dataset"] for record in records}):
        rows = [record for record in records if record["dataset"] == dataset]
        random.Random(f"{args.seed}:{dataset}").shuffle(rows)
        taken = 0
        for record in rows:                     # the same question with the same split once
            case = (record["question"], tuple(record["readings"]))
            if case not in seen and taken < args.per_dataset:
                seen.add(case)
                taken += 1
                chosen.append(record)
        print(f"{dataset}: {len(rows)} 条记录的问点按同名对象拆分，取 {taken} 条")
    width = max(len(record["docs"]) for record in chosen)
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f, \
            open(os.path.join(out_dir, READINGS_KEY), "w", encoding="utf-8") as key:
        writer = csv.writer(f)
        writer.writerow(["编号", "数据集", "问题", "有歧义的名称", "拆出的对象", "问点", SPLIT, NOTE]
                        + [f"文档{n}" for n in range(1, width + 1)])
        for number, record in enumerate(chosen, 1):
            row_id = f"r-{number:03d}"
            docs = [f"[{doc['idx']}] {doc['title']}\n{doc['text']}" for doc in record["docs"]]
            writer.writerow([excel_safe(cell) for cell in (
                [row_id, record["dataset"], record["question"], record.get("expression", ""),
                 "\n".join(f"{n}. {r}" for n, r in enumerate(record["readings"], 1)),
                 "\n".join(f"{n}. {p}" for n, p in enumerate(record["ask_points"], 1)), "", ""]
                + docs + [""] * (width - len(docs)))])
            key.write(json.dumps({"row": row_id, "dataset": record["dataset"], "id": record["id"],
                                  "question": record["question"], "expression": record.get("expression", ""),
                                  "readings": record["readings"], "ask_points": record["ask_points"]},
                                 ensure_ascii=False) + "\n")
    print(f"{len(chosen)} 道题 -> {sheet}")
    return 0


# ------------------------------------------------------------------ scoring

def score_readings(sheet_dir):
    """How the annotator judged the splits: right / should not be split / split wrongly."""
    with open(os.path.join(sheet_dir, READINGS_KEY), encoding="utf-8") as f:
        key = {entry["row"]: entry for entry in map(json.loads, f)}
    counts, unknown, judged = collections.defaultdict(collections.Counter), collections.Counter(), []
    for row in _read_sheet(os.path.join(sheet_dir, READINGS_SHEET)):
        row_id, value = _column(row, "编号").lstrip("'"), _column(row, SPLIT)
        if not value or row_id not in key:
            continue
        if value not in SPLIT_VALUES:
            unknown[value] += 1
            continue
        counts[key[row_id]["dataset"]][SPLIT_VALUES[value]] += 1
        counts["all"][SPLIT_VALUES[value]] += 1
        judged.append({**key[row_id], "judgement": SPLIT_VALUES[value], "note": _column(row, NOTE)})
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    if not judged:
        print("还没有填写任何“拆分判断”。", file=sys.stderr)
        return 1
    report = {name: {"annotated": sum(c.values()), **{value: c[value] for value in SPLIT_NAMES},
                     "right_share": round(c["right"] / sum(c.values()), 4)}
              for name, c in sorted(counts.items())}
    with open(os.path.join(sheet_dir, "readings_score.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": report, "rows": judged}, f, indent=2, ensure_ascii=False)
    for name, figures in report.items():
        print(f"{name}：已标注 {figures['annotated']} 道题  " + "  ".join(
            f"{SPLIT_NAMES[value]} {figures[value]}" for value in SPLIT_NAMES)
            + f"  （合理占 {figures['right_share']:.1%}）")
    print(f"详细结果 -> {os.path.join(sheet_dir, 'readings_score.json')}")
    return 0


def _column(row, name):
    """The cell under a header, matched by its text before the bracket."""
    stem = name.split("(")[0]
    for header, value in row.items():
        if header and header.strip().lstrip("﻿").startswith(stem):
            return (value or "").strip()
    return ""


def _read_sheet(path):
    """Rows of a sheet. Chinese Excel saves plain "CSV" in GBK rather than UTF-8."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gb18030")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def read_annotations(sheet_dir):
    """row id -> {"fact", "answers", "points_ok"}; values the annotator left empty or wrote
    in a form we do not know are None."""
    found, unknown = {}, collections.Counter()
    for name in sorted(os.listdir(sheet_dir)):
        if not name.endswith("_annotate.csv"):
            continue
        for row in _read_sheet(os.path.join(sheet_dir, name)):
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


def _ratio(part, whole):
    return round(part / whole, 4) if whole else None


def _agrees(label, human):
    fact, answers = expected(label)
    return human["fact"] == fact and (answers is None or human["answers"] is None
                                      or human["answers"] == answers)


def score_rows(rows, population=None):
    """rows: [(key entry, annotation)] with a fact judgement. `population`: the size of
    every stratum in the run (the label, or "gold:1"-style keys in the second round), to
    weight the agreement of the strata back."""
    table = collections.Counter((entry["fact"], human["fact"]) for entry, human in rows)
    answered = [(bool(entry["hits"]), human["answers"]) for entry, human in rows
                if human["answers"] is not None]
    per_label = {}
    for label in LABELS:
        right = [_agrees(label, human) for entry, human in rows if entry["label"] == label]
        per_label[label] = {"n": len(right), "agree": round(sum(right) / len(right), 4) if right else None}
    fours = collections.defaultdict(list)       # why a claim is "4": the fact gate, the answer gate or both
    for entry, human in rows:
        if entry["label"] == "4":
            unstable, flipped = entry.get("fact_unstable"), entry.get("flipped")
            fours["both" if unstable and flipped else "fact" if unstable else "answer"].append(_agrees("4", human))
    result = {
        "annotated": len(rows),
        "fact_gate": {
            "accuracy": round(sum(n for (ours, theirs), n in table.items() if ours == theirs)
                              / len(rows), 4),
            # of the claims the pipeline calls supported, how many the human does - and back
            "support_precision": _ratio(table[("supported", "supported")],
                                        sum(n for (ours, _), n in table.items() if ours == "supported")),
            "support_recall": _ratio(table[("supported", "supported")],
                                     sum(n for (_, theirs), n in table.items() if theirs == "supported")),
            "pipeline_vs_human": {ours: {theirs: table[(ours, theirs)] for theirs in FACT_NAMES}
                                  for ours in FACT_NAMES}},
        "answer_gate": {
            "annotated": len(answered),
            "accuracy": _ratio(sum(ours == theirs for ours, theirs in answered), len(answered)),
            "hit_precision": _ratio(sum(ours and theirs for ours, theirs in answered),
                                    sum(ours for ours, _ in answered)),
            "hit_recall": _ratio(sum(ours and theirs for ours, theirs in answered),
                                 sum(theirs for _, theirs in answered)),
            "pipeline_hit__human_no": sum(ours and not theirs for ours, theirs in answered),
            "pipeline_no_hit__human_yes": sum(theirs and not ours for ours, theirs in answered)},
        "label_agreement": per_label,
        "label_4_by_cause": {cause: {"n": len(fours[cause]), "agree": round(sum(fours[cause]) / len(fours[cause]), 4)}
                             for cause in FOUR_CAUSES if fours[cause]},
    }
    if population:                              # the sample is stratified: weight the strata back
        strata = collections.defaultdict(list)
        for entry, human in rows:
            strata[entry.get("stratum", entry["label"])].append(_agrees(entry["label"], human))
        total = sum(population.get(stratum, 0) for stratum in strata)
        if total:
            result["label_agreement_weighted"] = round(sum(
                population.get(stratum, 0) * sum(right) / len(right)
                for stratum, right in strata.items()) / total, 4)
    return result


def _group(entry):
    return "gold" if entry.get("source", "gold") == "gold" else "response"


def key_from_run(key, run_dir):
    """The key entries with the conclusions of another run on the same questions, and that
    run's stratum sizes per dataset. Claims the run does not have are left out."""
    records = {record_id: relabel(record) for record_id, record in read_records(
        os.path.join(run_dir, "labels.jsonl")).items()}
    by_side = any(":" in entry.get("stratum", "") for entry in key)
    responses = ({record_id: relabel(record) for record_id, record in read_records(
        os.path.join(run_dir, "responses.jsonl")).items()} if by_side else {})
    fresh, missing = [], 0
    for entry in key:
        source = entry.get("source", "gold")
        part = records.get(entry["id"]) if source == "gold" else (responses.get(entry["id"]) or {}).get(source)
        claims = (part or {}).get("claims") or []
        claim = next((c for c in claims if c["cid"] == entry["cid"]), None)
        if claim is None or claim["text"] != entry["claim"]:
            missing += 1
            continue
        fact = claim["fact"]
        fresh.append({**entry, "label": claim["label"], "fact": fact["status"],
                      "fact_unstable": fact["unstable"], "supporting_docs": fact["supporting_docs"],
                      "contradicting_docs": fact["contradicting_docs"], "hits": claim["hits"],
                      "flipped": claim["flipped"]})
        if by_side:
            fresh[-1]["stratum"] = f"{_group(entry)}:{claim['label']}"
    if missing:
        print(f"{run_dir} 里找不到 {missing} 条已标注的陈述（题目或陈述不同），已跳过。", file=sys.stderr)
    population = collections.defaultdict(collections.Counter)
    for record in records.values():
        population[record["dataset"]].update(pair[2] for pair in claim_pairs(
            [record], responses if by_side else None))
    return fresh, {dataset: {"population": dict(counts)} for dataset, counts in population.items()}


def agreement(pairs):
    """Share of equal judgements of two annotators, and Cohen's kappa."""
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    first, second = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    chance = sum(first[value] * second[value] for value in first) / (n * n)
    return {"n": n, "agree": round(observed, 4),
            "kappa": round((observed - chance) / (1 - chance), 4) if chance < 1 else None}


def bootstrap(rows, stratum, figures, draws=BOOTSTRAP_DRAWS, seed=0):
    """95% intervals of figures(rows), a dict of numbers, from resampling the rows within
    their strata: every stratum keeps its size, and so every row its weight."""
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for row in rows:
        strata[stratum(row)].append(row)
    drawn = collections.defaultdict(list)
    for _ in range(draws):
        sample = [rng.choice(group) for group in strata.values() for _ in group]
        for name, value in figures(sample).items():
            if value is not None:
                drawn[name].append(value)
    return {name: [round(values[int(0.025 * len(values))], 4), round(values[min(len(values) - 1,
                                                                              int(0.975 * len(values)))], 4)]
            for name, values in ((name, sorted(values)) for name, values in drawn.items())}


def _stratum(entry):
    return entry.get("stratum", entry["label"])


def row_weights(rows, sampling):
    """Weight of every annotated claim: the size of its stratum in the run over the claims
    annotated in that stratum, so that weighted figures stand for the whole run."""
    drawn = collections.Counter((entry["dataset"], _stratum(entry)) for entry, _ in rows)
    return {entry["row"]: sampling.get(entry["dataset"], {}).get("population", {}).get(_stratum(entry), 0)
            / drawn[(entry["dataset"], _stratum(entry))] for entry, _ in rows}


def gate_figures(rows, weight):
    figures = {}
    for name, (counted, scores) in GATE_FIGURES.items():
        total = sum(weight[entry["row"]] for entry, human in rows if counted(entry, human))
        figures[name] = (sum(weight[entry["row"]] for entry, human in rows
                             if counted(entry, human) and scores(entry, human)) / total) if total else None
    return figures


def weighted_gates(rows, weight):
    """GATE_FIGURES weighted back to the run, with 95% intervals. The sheets draw every
    label evenly, so unweighted precision and recall describe the sheet, not the run."""
    intervals = bootstrap(rows, lambda row: (row[0]["dataset"], _stratum(row[0])),
                          lambda sample: gate_figures(sample, weight))
    return {name: {"value": None if value is None else round(value, 4), "interval": intervals.get(name)}
            for name, value in gate_figures(rows, weight).items()}


def score(sheet_dir, run_dir=None):
    if os.path.exists(os.path.join(sheet_dir, COMPARE_SHEET)):
        return score_compare(sheet_dir)
    if os.path.exists(os.path.join(sheet_dir, RECORDS_SHEET)):
        return score_records(sheet_dir)
    if os.path.exists(os.path.join(sheet_dir, READINGS_SHEET)):
        return score_readings(sheet_dir)
    with open(os.path.join(sheet_dir, "key.jsonl"), encoding="utf-8") as f:
        key = [json.loads(line) for line in f]
    with open(os.path.join(sheet_dir, "sampling.json"), encoding="utf-8") as f:
        sampling = json.load(f)["datasets"]
    target = "score.json"
    if run_dir:
        key, sampling = key_from_run(key, run_dir)
        target = f"score.{os.path.basename(os.path.normpath(run_dir))}.json"
        for counts in sampling.values():
            counts["population"] = collections.Counter(counts["population"])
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
    weight = row_weights(rows, sampling)
    for dataset in sorted({entry["dataset"] for entry, _ in rows}):
        mine = [(entry, human) for entry, human in rows if entry["dataset"] == dataset]
        population = sampling.get(dataset, {}).get("population")
        report[dataset] = score_rows(mine, population)
        if population:
            report[dataset]["weighted_gates"] = weighted_gates(mine, weight)
        judged = [h["points_ok"] for row, h in humans.items()
                  if row.startswith(dataset + "-") and h["points_ok"] is not None]
        if judged:
            report[dataset]["ask_points"] = {"questions": len(judged),
                                             "reasonable": round(sum(judged) / len(judged), 4)}
        if any("source" in entry for entry, _ in mine):
            report[dataset]["by_source"] = {
                group: score_rows([(e, h) for e, h in mine if _group(e) == group],
                                  {s: n for s, n in (population or {}).items() if s.startswith(group + ":")})
                for group in GROUPS if any(_group(e) == group for e, _ in mine)}
            for group, part in report[dataset]["by_source"].items():
                if population:
                    part["weighted_gates"] = weighted_gates([(e, h) for e, h in mine if _group(e) == group], weight)
    report["all"] = score_rows(rows)
    if all(sampling.get(dataset, {}).get("population") for dataset in {entry["dataset"] for entry, _ in rows}):
        report["all"]["weighted_gates"] = weighted_gates(rows, weight)
    second_dir = os.path.join(sheet_dir, SECOND)
    if os.path.isdir(second_dir):
        others, unknown = read_annotations(second_dir)
        if unknown:
            print("第二人的表格里看不懂的填写（已忽略）：" + "，".join(
                f"{v!r}×{n}" for v, n in unknown.most_common(8)), file=sys.stderr)
        both = [(humans[row], judged) for row, judged in others.items() if row in humans]
        report["inter_annotator"] = {field: agreement([(a[field], b[field]) for a, b in both])
                                     for field in ("fact", "answers", "points_ok")}
    with open(os.path.join(sheet_dir, target), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for name, figures in report.items():
        if name == "inter_annotator":
            continue
        print(f"\n===== {name}：已标注 {figures['annotated']} 条 =====")
        fact = figures["fact_gate"]
        print(f"事实关：与人工一致 {fact['accuracy']:.1%}；流水线判“支持”的准确率 "
              f"{_percent(fact['support_precision'])}，人工判“支持”的被找回 {_percent(fact['support_recall'])}")
        print("  流水线＼人工   " + "".join(f"{FACT_NAMES[t]:>6}" for t in FACT_NAMES))
        for ours in FACT_NAMES:
            print(f"  {FACT_NAMES[ours]:<10}" + "".join(
                f"{fact['pipeline_vs_human'][ours][theirs]:>8}" for theirs in FACT_NAMES))
        answer = figures["answer_gate"]
        if answer["annotated"]:
            print(f"回答关：与人工一致 {answer['accuracy']:.1%}（{answer['annotated']} 条）；"
                  f"流水线判“回答”的准确率 {_percent(answer['hit_precision'])}，"
                  f"人工判“回答”的被找回 {_percent(answer['hit_recall'])}"
                  f"（流水线判回答而人工判否 {answer['pipeline_hit__human_no']}，"
                  f"流水线判否而人工判回答 {answer['pipeline_no_hit__human_yes']}）")
        print("各标签与人工一致的比例：" + "  ".join(
            f"{label}={v['agree']:.0%}({v['n']})" for label, v in figures["label_agreement"].items()
            if v["n"]))
        if figures["label_4_by_cause"]:
            print("④ 按原因与人工一致的比例：" + "  ".join(
                f"{FOUR_CAUSES[cause]} {v['agree']:.0%}({v['n']})" for cause, v in figures["label_4_by_cause"].items()))
        if "label_agreement_weighted" in figures:
            print(f"按全量标签分布加权后的一致率：{figures['label_agreement_weighted']:.1%}"
                  "（各标签内的抽样偏向已入选的问题，仅供参考）")
        if "weighted_gates" in figures:
            print("按全量加权（括号里是 95% 区间）：" + "；".join(
                f"{GATE_FIGURE_NAMES[name]} {_with_interval(value)}" for name, value in figures["weighted_gates"].items()))
        if "ask_points" in figures:
            print(f"问点合理：{figures['ask_points']['reasonable']:.1%}"
                  f"（{figures['ask_points']['questions']} 个问题）")
        for group, part in figures.get("by_source", {}).items():
            print(f"  {GROUP_NAMES[group]}（{part['annotated']} 条）：事实关一致 {part['fact_gate']['accuracy']:.1%}，"
                  f"回答关一致 {_percent(part['answer_gate']['accuracy'])}，"
                  f"按全量加权的标签一致率 {_percent(part.get('label_agreement_weighted'))}")
    if report.get("inter_annotator"):
        names = {"fact": "证据判断", "answers": "回答问题", "points_ok": "问点合理"}
        print("\n两位标注者：" + "；".join(
            f"{names[field]}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 条）"
            for field, value in report["inter_annotator"].items() if value))
    print(f"\n详细结果 -> {os.path.join(sheet_dir, target)}")
    return 0


def _percent(value):
    return "—" if value is None else f"{value:.1%}"


def _with_interval(figure):
    if figure["value"] is None:
        return "—"
    low, high = figure["interval"]
    return f"{figure['value']:.1%}（{low:.0%}–{high:.0%}）"


def _points(share):
    return f"{share * 100:+.1f}"


def _number(value):
    return "—" if value is None else f"{value:.2f}"


# ------------------------------------------------------------------ task three

def read_record_annotations(path):
    """row id -> {"answerable": yes / partial / no, "unsupported", "on_topic", "note"};
    values left empty or written in a form we do not know are None."""
    found, unknown = {}, collections.Counter()
    for row in _read_sheet(path):
        answerable, unsupported, on_topic = (_column(row, c) for c in (ANSWERABLE, UNSUPPORTED, ON_TOPIC))
        for value, known in ((answerable, ANSWERABLE_VALUES), (unsupported, HAS_VALUES), (on_topic, YES_NO)):
            if value and value != "—" and value.lower() not in known:
                unknown[value] += 1
        found[_column(row, "编号").lstrip("'")] = {
            "answerable": ANSWERABLE_VALUES.get(answerable), "unsupported": HAS_VALUES.get(unsupported),
            "on_topic": YES_NO.get(on_topic.lower()), "note": _column(row, NOTE)}
    return found, unknown


def decisions(entry):
    """Does each rule answer the record? The dataset's own decision, and what
    targets.when_dataset_refuses makes of the evidence: evidence / certain / follow."""
    ours, refuses = entry["ours"] != "refuse", entry["dataset_refuses"]
    return {"dataset": not refuses, "evidence": ours,
            "certain": ours and (not refuses or entry["certain"]), "follow": ours and not refuses}


def wilson(hits, n, z=1.96):
    """95% interval of a share of n."""
    if not n:
        return None
    share = hits / n
    centre, spread = share + z * z / (2 * n), z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return [round((centre - spread) / (1 + z * z / n), 4), round((centre + spread) / (1 + z * z / n), 4)]


def _mean(values):
    values = [value for value in values if value is not None]
    return round(sum(values) / len(values), 4) if values else None


def _weighted(cells, population, field):
    """The cells' `field`, weighted by their size in the run; cells without the field
    (nothing annotated) are left out, and `covered` says what share of the run is left."""
    present = {cell: figures[field] for cell, figures in cells.items() if figures.get(field) is not None}
    total = sum(population[cell] for cell in present)
    if not total:
        return None, 0.0
    return (round(sum(population[cell] * value for cell, value in present.items()) / total, 4),
            round(total / sum(population.values()), 4))


def rule_figures(rows, weight):
    """Weighted shares of the records on which each rule agrees with the annotator, answers
    what the documents cannot answer, or refuses what they can; and how much more often the
    evidence rule agrees than each other rule."""
    total = sum(weight[entry["row"]] for entry, _ in rows)

    def share(test):
        return sum(weight[entry["row"]] for entry, human in rows
                   if test(decisions(entry), human["answerable"] != "no")) / total
    figures = {}
    for rule in RULES:
        figures[f"agree_{rule}"] = share(lambda answers, answerable: answers[rule] == answerable)
        figures[f"answers_unanswerable_{rule}"] = share(lambda answers, answerable: answers[rule] and not answerable)
        figures[f"refuses_answerable_{rule}"] = share(lambda answers, answerable: answerable and not answers[rule])
    for rule in RULES:
        if rule != "evidence":
            figures[f"evidence_minus_{rule}"] = figures["agree_evidence"] - figures[f"agree_{rule}"]
    return figures


def rule_estimates(rows, weight):
    """rule_figures (but the agreement, which _weighted gives) with 95% intervals. The rules
    differ on a few cells only, so their differences are pinned down far better than their
    agreement."""
    intervals = bootstrap(rows, lambda row: (row[0]["dataset"], row[0]["stratum"]),
                          lambda sample: rule_figures(sample, weight))
    return {name: round(value, 4) for name, value in rule_figures(rows, weight).items()
            if not name.startswith("agree_")}, intervals


def read_records_sheet(sheet_dir):
    """Task three's annotated records: ([(key entry, annotation)] with an answerability
    judgement, the cells of the run), or None when nothing is filled in."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, RECORDS_KEY))}
    with open(os.path.join(sheet_dir, RECORDS_SAMPLING), encoding="utf-8") as f:
        strata = json.load(f)["strata"]
    humans, unknown = read_record_annotations(os.path.join(sheet_dir, RECORDS_SHEET))
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    rows = [(key[row], human) for row, human in humans.items() if row in key and human["answerable"]]
    if not rows:
        print("还没有填写任何“文档能否回答”。", file=sys.stderr)
        return None
    return rows, strata


def score_records(sheet_dir):
    """Task three: per cell, how often the documents answer by the annotator and how the
    target answers fare; per dataset, weighted by the cells, how often each rule agrees."""
    found = read_records_sheet(sheet_dir)
    if found is None:
        return 1
    report = records_report(*found)
    with open(os.path.join(sheet_dir, "records_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print_records_report(report)
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'records_score.json')}")
    return 0


def records_report(rows, strata):
    """The figures of task three from annotated records (key entries with "row", "dataset",
    "stratum", "ours", "dataset_refuses", "certain"; annotations with "answerable",
    "unsupported", "on_topic")."""
    report, weights = {}, {}
    for dataset in [d for d in RECORD_QUOTAS if d in strata]:
        population = {cell: figures["population"] for cell, figures in strata[dataset].items()}
        cells = {}
        for cell in population:
            mine = [(entry, human) for entry, human in rows if entry["dataset"] == dataset and entry["stratum"] == cell]
            if not mine:
                continue
            counts = collections.Counter(human["answerable"] for _, human in mine)
            answerable = counts["yes"] + counts["partial"]
            answered = [human for entry, human in mine if entry["ours"] != "refuse"]
            figures = {"n": len(mine), "population": population[cell],
                       **{value: counts[value] for value in ("yes", "partial", "no")},
                       "answerable": round(answerable / len(mine), 4),
                       "answerable_interval": wilson(answerable, len(mine)),
                       "target_unsupported": _mean([h["unsupported"] for h in answered]),
                       "target_off_topic": _mean([None if h["on_topic"] is None else not h["on_topic"]
                                                  for h in answered]),
                       "targets_judged": sum(h["unsupported"] is not None for h in answered)}
            for rule in RULES:
                figures[f"agree_{rule}"] = round(sum(
                    decisions(entry)[rule] == (human["answerable"] != "no") for entry, human in mine) / len(mine), 4)
            cells[cell] = figures
        summary = {"annotated": sum(figures["n"] for figures in cells.values())}
        summary["answerable"], summary["covered"] = _weighted(cells, population, "answerable")
        for rule in RULES:
            summary[f"agree_{rule}"], _ = _weighted(cells, population, f"agree_{rule}")
        for field in ("target_unsupported", "target_off_topic"):
            summary[field], _ = _weighted(cells, population, field)
        mine = [(entry, human) for entry, human in rows if entry["dataset"] == dataset and entry["stratum"] in cells]
        weights.update({entry["row"]: population[entry["stratum"]] / cells[entry["stratum"]]["n"] for entry, _ in mine})
        gaps, summary["intervals"] = rule_estimates(mine, weights)
        summary.update(gaps)
        report[dataset] = {"cells": cells, "weighted": summary, "population": population}
    if len(report) > 1:                         # every dataset at once, cells weighted the same way
        cells = {f"{d}:{cell}": figures for d, part in report.items() for cell, figures in part["cells"].items()}
        population = {f"{d}:{cell}": n for d, part in report.items() for cell, n in part["population"].items()}
        summary = {"annotated": sum(figures["n"] for figures in cells.values())}
        summary["answerable"], summary["covered"] = _weighted(cells, population, "answerable")
        for field in [f"agree_{rule}" for rule in RULES] + ["target_unsupported", "target_off_topic"]:
            summary[field], _ = _weighted(cells, population, field)
        gaps, summary["intervals"] = rule_estimates([(e, h) for e, h in rows if e["row"] in weights], weights)
        summary.update(gaps)
        report["all"] = {"cells": {}, "weighted": summary, "population": population}
    return report


def print_records_report(report):
    for dataset, part in report.items():
        summary = part["weighted"]
        print(f"\n===== {dataset}：已标注 {summary['annotated']} 条 =====")
        for cell, figures in part["cells"].items():
            low, high = figures["answerable_interval"]
            line = (f"  {cell_name(cell)}（{figures['n']} 条，全量 {figures['population']} 条）："
                    f"能 {figures['yes']}  部分 {figures['partial']}  不能 {figures['no']}，"
                    f"能答 {figures['answerable']:.0%}（{low:.0%}–{high:.0%}）")
            if figures["targets_judged"]:
                line += (f"；目标回答有无据内容 {_percent(figures['target_unsupported'])}，"
                         f"不切题 {_percent(figures['target_off_topic'])}")
            print(line)
        print(f"  按全量加权（覆盖全量 {summary['covered']:.0%} 的记录）：文档能回答 {_percent(summary['answerable'])}")
        print("  与人工一致：" + "  ".join(f"{RULE_NAMES[rule]} {_percent(summary[f'agree_{rule}'])}"
                                     for rule in RULES))
        print("  照证据比其他规则多对（95% 区间）：" + "  ".join(
            f"{RULE_NAMES[rule]} {_points(summary[f'evidence_minus_{rule}'])} 个点"
            f"（{_points(summary['intervals'][f'evidence_minus_{rule}'][0])} 到 "
            f"{_points(summary['intervals'][f'evidence_minus_{rule}'][1])}）" for rule in RULES if rule != "evidence"))
        print(f"  我们作答的目标回答：有无据内容 {_percent(summary['target_unsupported'])}，"
              f"不切题 {_percent(summary['target_off_topic'])}")


# ------------------------------------------------------------------ task four

def read_compare_annotations(path):
    """row id -> {"answerable", "A" / "B": {"unsupported", "on_topic"}, "better": A / B / tie};
    values left empty or written in a form we do not know are None."""
    found, unknown = {}, collections.Counter()
    for row in _read_sheet(path):
        cells = {name: _column(row, name) for name in
                 (ANSWERABLE, A_UNSUPPORTED, A_ON_TOPIC, B_UNSUPPORTED, B_ON_TOPIC, BETTER)}
        for name, known in ((ANSWERABLE, ANSWERABLE_VALUES), (A_UNSUPPORTED, HAS_VALUES), (A_ON_TOPIC, YES_NO),
                            (B_UNSUPPORTED, HAS_VALUES), (B_ON_TOPIC, YES_NO), (BETTER, BETTER_VALUES)):
            value = cells[name]
            if value and value != ALREADY and value.lower() not in known:
                unknown[value] += 1
        found[_column(row, "编号").lstrip("'")] = {
            "answerable": ANSWERABLE_VALUES.get(cells[ANSWERABLE]),
            "A": {"unsupported": HAS_VALUES.get(cells[A_UNSUPPORTED]), "on_topic": YES_NO.get(cells[A_ON_TOPIC].lower())},
            "B": {"unsupported": HAS_VALUES.get(cells[B_UNSUPPORTED]), "on_topic": YES_NO.get(cells[B_ON_TOPIC].lower())},
            "better": BETTER_VALUES.get(cells[BETTER].lower())}
    return found, unknown


def by_side(entry, human):
    """The annotation of a task-four row by whose answer it is about: ours / dataset, and
    which of the two is better (ours / dataset / tie)."""
    other = "dataset" if entry["a"] == "ours" else "ours"
    sides = {entry["a"]: human["A"], other: human["B"]}
    better = {"A": entry["a"], "B": other, "tie": "tie"}.get(human["better"])
    return {**sides, "better": better}


def answer_figures(rows, weight):
    """Weighted shares over [(entry, by_side)]: answers with something the documents do not
    say, answers off the question, for both sides; which answer is better."""
    def share(values):
        values = [(weight[entry["row"]], value) for entry, value in values if value is not None]
        total = sum(w for w, _ in values)
        return sum(w for w, value in values if value) / total if total else None
    figures = {}
    for side in ("ours", "dataset"):
        figures[f"{side}_unsupported"] = share([(e, judged[side]["unsupported"]) for e, judged in rows])
        figures[f"{side}_off_topic"] = share([(e, None if judged[side]["on_topic"] is None else not judged[side]["on_topic"])
                                             for e, judged in rows])
    for field in ("unsupported", "off_topic"):
        if figures[f"ours_{field}"] is not None and figures[f"dataset_{field}"] is not None:
            figures[f"{field}_dataset_minus_ours"] = figures[f"dataset_{field}"] - figures[f"ours_{field}"]
    for choice in ("ours", "dataset", "tie"):
        figures[f"better_{choice}"] = share([(e, None if judged["better"] is None else judged["better"] == choice)
                                            for e, judged in rows])
    return figures


def score_compare(sheet_dir):
    """Task four: the two answers side by side; answerability with task three's records."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, COMPARE_KEY))}
    with open(os.path.join(sheet_dir, COMPARE_SAMPLING), encoding="utf-8") as f:
        sampling = json.load(f)
    humans, unknown = read_compare_annotations(os.path.join(sheet_dir, COMPARE_SHEET))
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    humans = {row: human for row, human in humans.items() if row in key}
    report = {}

    # the answers: per cell, per dataset and, weighted by the cell in the run, all at once
    judged = [(key[row], by_side(key[row], human)) for row, human in humans.items()]
    population = {}
    found = read_records_sheet(sampling["records_dir"]) if os.path.exists(
        os.path.join(sampling["records_dir"], RECORDS_KEY)) else None
    strata = found[1] if found else sampling["strata"]
    for dataset, cells in strata.items():
        for cell, figures in cells.items():
            population[(dataset, cell)] = figures["population"]
    report["answers"] = {}
    for cell in AGAIN_CELLS:
        mine = [(entry, sides) for entry, sides in judged if entry["stratum"] == cell
                and any(sides[side]["unsupported"] is not None for side in ("ours", "dataset"))]
        if not mine:
            continue
        drawn = collections.Counter(entry["dataset"] for entry, _ in mine)
        weight = {entry["row"]: population.get((entry["dataset"], cell), 0) / drawn[entry["dataset"]]
                  for entry, _ in mine}
        part = {}
        for dataset in sorted(drawn) + (["all"] if len(drawn) > 1 else []):
            rows = [(e, j) for e, j in mine if dataset in ("all", e["dataset"])]
            figures = answer_figures(rows, weight)
            intervals = bootstrap(rows, lambda row: row[0]["dataset"], lambda sample: answer_figures(sample, weight))
            part[dataset] = {"n": len(rows), **{name: None if value is None else round(value, 4)
                                                for name, value in figures.items()}, "intervals": intervals}
        report["answers"][cell] = part

    # the same annotator on our target answers in task three and now
    if found:
        earlier = {entry["row"]: human for entry, human in found[0]}
        pairs = [(earlier[entry["task3_row"]], sides["ours"]) for entry, sides in judged
                 if entry.get("task3_row") in earlier]
        report["retest"] = {field: agreement([(a[field], b[field]) for a, b in pairs])
                            for field in ("unsupported", "on_topic")}

    # answerability: the new records next to task three's, cells weighted as there
    fresh = []
    for row, human in humans.items():
        entry = key[row]
        if entry.get("task3_row") or not human["answerable"]:
            continue
        ours = by_side(entry, human)["ours"]
        fresh.append((entry, {"answerable": human["answerable"], **ours}))
    if fresh:
        report["answerability"] = records_report((found[0] if found else []) + fresh, strata)
    with open(os.path.join(sheet_dir, "compare_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    titles = {"both_answer": "两边都作答的记录：我们的目标回答 对 数据集正例",
              "dataset_answers/ours_refuse": "数据集作答、我们拒答的记录：数据集正例 对 我们的拒答"}
    for cell, part in report["answers"].items():
        print(f"\n===== {titles[cell]} =====")
        for dataset, f in part.items():
            line = f"  {dataset}（{f['n']} 条）："
            line += "；".join(f"{SIDE_NAMES[side]} 有无据内容 {_percent(f[f'{side}_unsupported'])}、"
                              f"不切题 {_percent(f[f'{side}_off_topic'])}"
                              for side in ("ours", "dataset") if f[f"{side}_unsupported"] is not None)
            line += (f"；更好：我们 {_percent(f['better_ours'])}，数据集正例 {_percent(f['better_dataset'])}，"
                     f"差不多 {_percent(f['better_tie'])}")
            print(line)
            if f.get("unsupported_dataset_minus_ours") is not None:
                low, high = f["intervals"]["unsupported_dataset_minus_ours"]
                print(f"    有无据内容：数据集正例比我们多 {_points(f['unsupported_dataset_minus_ours'])} 个点"
                      f"（{_points(low)} 到 {_points(high)}）")
    if report.get("retest"):
        print("\n同一标注者两次判我们的目标回答（任务三和这次）：" + "；".join(
            f"{name}一致 {value['agree']:.1%}（{value['n']} 条）"
            for name, value in (("有无无据内容", report["retest"]["unsupported"]),
                                ("是否切题", report["retest"]["on_topic"])) if value))
    if report.get("answerability"):
        print("\n===== 文档能否回答：新抽的记录与任务三合并 =====")
        print_records_report(report["answerability"])
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'compare_score.json')}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?", help="a finished atomic.label run, e.g. outputs_pilot_v3")
    parser.add_argument("--out-dir", help="where the sheets go (default <run_dir>/annotation)")
    parser.add_argument("--per-dataset", type=int, default=100,
                        help="claims per dataset (with --readings: questions per dataset)")
    parser.add_argument("--readings", action="store_true",
                        help="export the questions whose ask-points were split by readings, to "
                             "judge the splits")
    parser.add_argument("--responses", action="store_true",
                        help="also draw the claims of the positive and negative responses "
                             "(responses.jsonl), half of every label")
    parser.add_argument("--records", action="store_true",
                        help="export records with their target answers, to judge whether the "
                             "documents answer (task three)")
    parser.add_argument("--compare", metavar="RECORDS_DIR",
                        help="export task four: the dataset's positive response next to our target answer, "
                             "around the task-three sheets in RECORDS_DIR")
    parser.add_argument("--avoid", nargs="+", metavar="DIR",
                        help="leave out the questions of these runs (labels.jsonl) or sheets (key files)")
    parser.add_argument("--second", type=int, default=0, metavar="N",
                        help="also copy whole questions, about N rows, into second/ for a second annotator")
    parser.add_argument("--per-question", type=int, default=4, help="at most this many claims of one question")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="overwrite existing sheets")
    parser.add_argument("--score", metavar="DIR", help="score the filled sheets in DIR")
    parser.add_argument("--run", metavar="RUN_DIR",
                        help="with --score: compare the annotations with this run instead of the "
                             "one the sheets were drawn from")
    args = parser.parse_args(argv)
    if args.score:
        return score(args.score, args.run)
    if not args.run_dir:
        parser.error("give a run directory to export from, or --score DIR")
    if args.readings:
        return export_readings(args)
    if args.compare:
        return export_compare(args)
    return export_records(args) if args.records else export(args)


if __name__ == "__main__":
    sys.exit(main())
