"""Blind annotation sheets for the stage-2 labels, and their scoring.

    python scripts/annotation/export_annotation.py outputs_pilot_v3 --out-dir annotation/pilot_v3
    python scripts/annotation/export_annotation.py --score annotation/pilot_v3
    python scripts/annotation/export_annotation.py --score annotation/pilot_v3 --run outputs_pilot_v4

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

    python scripts/annotation/export_annotation.py outputs_label_full --responses --per-dataset 150 \
        --second 100 --avoid outputs_pilot_v5 outputs_label_smoke --out-dir annotation/claims_full

--responses also draws the claims of the dataset's positive and negative responses
(responses.jsonl): every label becomes a gold-side and a response-side stratum, drawn
evenly, and --score weights the strata back by their size in the run. A question that
comes with several records (other documents) is drawn from one record only. --avoid
leaves out the questions of earlier runs or sheets (the prompts were tuned on them).
--second N copies whole questions, about N rows, into second/ for a second annotator;
--score then also reports how the two annotators agree.

    python scripts/annotation/export_annotation.py outputs_label_full --records \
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

    python scripts/annotation/export_annotation.py outputs_label_eval --eval --second 23 --out-dir annotation/eval_records

--eval (task five) works on a run over the Trust-Score evaluation sets (atomic.label --eval)
and writes one row per question: the question and its documents. ASQA, ELI5 and QAMPARI go
to eval.csv, ExpertQA, which no training set covers, to eval_expertqa.csv (EVAL_SHEETS).
Only the questions on which our answerability (answer or partial vs refuse) and
Trust-Score's disagree are drawn, per dataset and cell (EVAL_QUOTAS); where the two agree
they are right or wrong together. Questions whose claims were cut at labeling.max_claims are
left out. The annotator fills in 文档能否回答 as in task three. --second N copies N of the
rows of eval.csv, spread over the cells, and all of eval_expertqa.csv into second/ for a
second annotator. --score reports every cell, and per dataset and for eval.csv as a whole,
weighted by the cells, how often the annotator sides with us on the disagreements and by how
many points our answerability agrees with the annotator more often than Trust-Score's over
all the questions, with 95% intervals; the two annotators are compared per sheet.

    python scripts/annotation/export_annotation.py outputs_label_full --second-look --per-question 2 \
        --avoid outputs_pilot_v5 outputs_label_smoke annotation/claims_full annotation/records_full \
        annotation/compare_full --out-dir annotation/second_look
    python scripts/annotation/export_annotation.py --score annotation/second_look --run outputs_second_task6

--second-look (task six) writes second_look.csv, the development set of the answer gate's
second look (atomic/second_look.py): claims the documents support but the answer gate found
answering nothing (label 2), about --per-dataset each of ASQA and ELI5, half from the gold
side and half from the positive response (the sources the targets are written from), one
record per question. The annotator fills in only 回答问题, by the rules of task two. --score
reports how often the annotator says such a claim answers the question, weighted back to the
run; with --run, a second-look run over the same records, also the precision and recall of the
second look, and every row on which it and the annotator disagree.

--score --run on a claim sheet keeps the strata the sheet was drawn from: the weights stand
for the claims of the run the sheet came from, whatever labels the later run gives them.

    python scripts/annotation/export_annotation.py outputs_label_models --models \
        --from outputs_label_eval outputs_label_eval_full61 --avoid annotation/eval_records \
        --second 40 --out-dir annotation/models_compare
    python scripts/annotation/export_annotation.py outputs_label_models --marks \
        --from outputs_label_eval outputs_label_eval_full61 \
        --avoid annotation/eval_records annotation/models_compare --second 50 --out-dir annotation/marks_check

--models (task seven) works on step 16's labelled model outputs (atomic.label --outputs) and the
evaluation-side runs they were labelled against (--from, a later one replacing an earlier one's
records), and writes models.csv: evidence's and align's answers to one question as A and B in a
random order, the fixed forms only evidence writes taken out, with the columns of task four. Every
training run of evidence is paired with align's of the same seed (MODEL_PAIRS); per dataset and
pair the questions both answer and those only one answers are drawn (model_quotas), a question
once. --score weights every cell back to its size and reports per dataset, their mean and all
pooled: which answer is better, how many answers say what the documents do not, with the two
verdicts fixed before the annotation; and how often step 16's pipeline agrees with the annotator.

--marks (task eight) writes two sheets from evidence's answers of both runs (MARK_ROWS):
sentences.csv, sentences (list items in QAMPARI) as many with the mark as without it per dataset
(MARKS_QUOTA), the mark taken out, to judge whether the documents support them; and gaps.csv, the
ask-points of gap sentences: in a partial answer the point a gap sentence names next to a point
no gap sentence names (one the model means to have answered), in a random order, and in a refusal
the point alone (GAP_REFUSAL_QUOTAS), to judge whether the documents answer them. A question is
drawn once.

    python scripts/annotation/export_annotation.py outputs_label_models --system --trust outputs_trust \
        --from outputs_label_eval outputs_label_eval_full61 \
        --avoid annotation/eval_records annotation/models_compare annotation/marks_check --out-dir annotation/system_check

--system (tasks nine to eleven) reads the complete system's rows that posthoc.py built and scored
(--trust) and the step 16 records they were built from, and writes three sheets, a question once:
system.csv, its answer and the released Trust-Align model's to a partial-evidence question as A and
B, against the model as generated and, where the gates change that model's answer, through the same
gates (SYSTEM_QUOTAS); no_evidence.csv, its answers where neither measure finds evidence, with the
columns of task three; system_sentences.csv, the sentences it keeps with the gates' mark and
without, as in task eight. --score judges each by the lines of the plan (11-02, 11-03), the prose
sets apart from QAMPARI as goal one does, by the 95% intervals.

    python scripts/annotation/export_annotation.py outputs_pilot_v5 --readings --out-dir annotation/readings_v5
    python scripts/annotation/export_annotation.py --score annotation/readings_v5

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
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import model_outputs  # noqa: E402
from atomic.checks import normalize  # noqa: E402
from atomic.gates import LABELS, relabel  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.targets import render, settle_behaviour, written_facts  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402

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
              "certain": "有确定事实", "uncertain_only": "只有不确定事实",
              "ours_answer": "我们答、Trust-Score 判不可答", "ours_refuse": "我们拒、Trust-Score 判可答",
              "evidence_only": "只有 evidence 答", "align_only": "只有 align 答"}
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
# Task five: questions of the evaluation sets on which our answerability and Trust-Score's
# disagree. QAMPARI has 7 questions we refuse and Trust-Score counts answerable (and whose
# claims are all labelled), so that cell is drawn whole.
EVAL_KEY, EVAL_SAMPLING = "eval_key.jsonl", "eval_sampling.json"
EVAL_QUOTAS = {dataset: {"ours_answer": 20, "ours_refuse": 10} for dataset in ("asqa", "eli5", "expertqa", "qampari")}
EVAL_CELLS = ("ours_answer", "ours_refuse", "both_answer", "both_refuse")
# ExpertQA is in none of the training sets: it gets a sheet of its own, labelled after the
# other one and scored apart, and the second annotator labels all of it.
EVAL_SHEETS = {
    "in_domain": {"file": "eval.csv", "prefix": "ev", "datasets": ("asqa", "eli5", "qampari"),
                  "title": "ASQA、ELI5、QAMPARI 合计"},
    "expertqa": {"file": "eval_expertqa.csv", "prefix": "ex", "datasets": ("expertqa",), "second_whole": True}}

# Task six: claims the documents support but the answer gate found answering nothing ("2"),
# the development set of its second look (atomic/second_look.py). Drawn evenly from the gold
# claims and the claims of the positive response, the two sources the targets are written from.
LOOK_SHEET, LOOK_KEY, LOOK_SAMPLING = "second_look.csv", "second_look_key.jsonl", "second_look_sampling.json"
LOOK_DATASETS = ("asqa", "eli5")                # QAMPARI has almost none (35 in the full run)
LOOK_STRATA = ("gold", "chosen")
# name -> (the rows counted, those among them that score), each a test of (the annotator says
# the claim answers the question, the second look found it hitting)
LOOK_FIGURES = {"human_yes": (lambda yes, look: True, lambda yes, look: yes),
                "look_hit": (lambda yes, look: True, lambda yes, look: look),
                "precision": (lambda yes, look: look, lambda yes, look: yes),
                "recall": (lambda yes, look: yes, lambda yes, look: look),
                "false_hit": (lambda yes, look: not yes, lambda yes, look: look),
                "agreement": (lambda yes, look: True, lambda yes, look: yes == look)}
LOOK_FIGURE_NAMES = {"human_yes": "人工判回答", "look_hit": "第二眼判命中", "precision": "第二眼的准确率",
                     "recall": "第二眼的找回率", "false_hit": "人工判否而第二眼判命中（误判）",
                     "agreement": "与人工一致"}

# Task seven: evidence's and align's answers on the evaluation sets (step 16's labelled outputs)
# side by side. Each training run of evidence is compared with align's of the same seed; per
# dataset and pair, MODELS_QUOTAS["both_answer"] questions both answer and
# MODELS_QUOTAS["one_side"] that only one answers, shared by the two one-sided cells by size.
MODELS_SHEET, MODELS_KEY, MODELS_SAMPLING = "models.csv", "models_key.jsonl", "models_sampling.json"
MODEL_RUN = "t0.5-s42"
MODEL_PAIRS = (("evidence", "align"), ("evidence-seed43", "align-seed43"))
MODEL_SIDES = ("evidence", "align")
MODEL_DATASETS = ("asqa", "qampari", "eli5", "expertqa")
MODEL_CELLS = ("both_answer", "evidence_only", "align_only")
MODELS_QUOTAS = {"both_answer": 10, "one_side": 10}
# Task eight: the mark on uncertain facts and the gap sentences in evidence's answers.
MARKS_SHEET, GAPS_SHEET = "sentences.csv", "gaps.csv"
MARKS_KEY, GAPS_KEY, MARKS_SAMPLING = "sentences_key.jsonl", "gaps_key.jsonl", "marks_sampling.json"
MARK_ROWS = ("evidence", "evidence-seed43")
MARKS_QUOTA = 25                                # sentences per dataset with the mark, and as many without
GAP_REFUSAL_QUOTAS = {"eli5": 20, "expertqa": 20}   # the other two have a handful of gap sentences
SUPPORTED, SENTENCE, IN_ANSWER = "有无依据(有/部分/没有)", "句子", "所在的回答"
SUPPORTED_VALUES = {"有": "yes", "部分": "partial", "没有": "no", "无": "no"}
POINT_1, POINT_1_ANSWERABLE = "问点1", "问点1能否回答(能/部分/不能)"
POINT_2, POINT_2_ANSWERABLE = "问点2", "问点2能否回答(能/部分/不能)"
VERDICT_NAMES = {"holds": "成立", "reversed": "反过来（区间不含 0）", "open": "不成立（区间含 0）"}
# Tasks nine to eleven (plan, 11-03): the complete system, evidence DPO and the full gates
# (scripts/evaluation/posthoc.py), as people see it. Its two trainings (SYSTEM_ROWS) against the
# released Trust-Align model as generated and through the same gates (THEIRS, the arms of task
# nine), on the partial-evidence questions: per dataset, training and arm SYSTEM_QUOTAS, the
# gated arm only where the gates change the released model's answer (where they do not, the
# rows of the raw arm show the same two answers). Task ten: the sentences it keeps, with the
# gates' mark and without. Task eleven: its answers where neither measure finds evidence.
SYSTEM_SHEET, SYSTEM_KEY, SYSTEM_SAMPLING = "system.csv", "system_key.jsonl", "system_sampling.json"
SYSTEM_MARKS_SHEET, SYSTEM_MARKS_KEY = "system_sentences.csv", "system_sentences_key.jsonl"
NO_EVIDENCE_SHEET, NO_EVIDENCE_KEY = "no_evidence.csv", "no_evidence_key.jsonl"
SYSTEM_ROWS = ("dpo-evidence+gated", "dpo-evidence-seed43+gated")
THEIRS = {"raw": "trustalign", "gated": "trustalign+gated"}
SYSTEM_SIDES = ("theirs", "ours")
SYSTEM_CELLS = ("both_answer", "ours_only", "theirs_only")
SYSTEM_QUOTAS = {"raw": {"both_answer": 10, "one_side": 10}, "gated": {"both_answer": 5, "one_side": 5}}
SYSTEM_SECOND = {SYSTEM_SHEET: 40, SYSTEM_MARKS_SHEET: 50}     # rows the second annotator labels again
NO_EVIDENCE_QUOTA = 5                           # per dataset and training
ANSWER = "回答"
ALPHA, BETA = 0.7, 0.3                          # Proposition 1 with λ = 1, g = 0.7, μ = 0.3
BREAK_EVEN = 0.5                                # λ / (1 + λ): writing without a mark against not writing
LINE_NAMES = {"above": "过", "inside": "过", "below": "不过", "outside": "不过", "across": "不能说（区间跨线）"}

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
        files = [os.path.join(path, name) for name in ("labels.jsonl", "key.jsonl", READINGS_KEY, RECORDS_KEY,
                                                       COMPARE_KEY, LOOK_KEY, EVAL_KEY, MODELS_KEY, MARKS_KEY,
                                                       GAPS_KEY, SYSTEM_KEY, SYSTEM_MARKS_KEY, NO_EVIDENCE_KEY)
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


def eval_cell(record):
    """The cell of an evaluation question: do we answer it (answer or partial), does
    Trust-Score count it answerable."""
    ours, theirs = record["coverage"]["behaviour"] != "refuse", bool(record["trust_score"]["answerable"])
    return ("both_answer" if ours and theirs else "both_refuse" if not (ours or theirs)
            else "ours_answer" if ours else "ours_refuse")


def spread(chosen, n):
    """The record ids of n of the `chosen` rows, shared out over their (dataset, cell) strata
    in proportion to the rows drawn there (largest remainders), taken in the order of
    `chosen`, which is random."""
    n = min(n, len(chosen))
    sizes = collections.Counter((dataset, cell) for dataset, cell, _ in chosen)
    shares = {stratum: n * size / len(chosen) for stratum, size in sizes.items()}
    take = {stratum: int(share) for stratum, share in shares.items()}
    for stratum in sorted(shares, key=lambda s: (int(shares[s]) - shares[s], s))[:n - sum(take.values())]:
        take[stratum] += 1
    picked = set()
    for dataset, cell, record_id in chosen:
        if take[(dataset, cell)] > 0:
            take[(dataset, cell)] -= 1
            picked.add(record_id)
    return picked


def eval_sheet(dataset):
    """The name of the EVAL_SHEETS entry a dataset's questions go to."""
    return next(name for name, sheet in EVAL_SHEETS.items() if dataset in sheet["datasets"])


def export_eval(args):
    """Task five (see EVAL_QUOTAS): evaluation questions on which our answerability and
    Trust-Score's disagree, one a row with its documents, in the sheets of EVAL_SHEETS;
    --second N of the questions of eval.csv, and every question of a sheet marked
    second_whole, in second/."""
    labels = read_records(os.path.join(args.run_dir, "labels.jsonl"))
    records = [relabel(record) for record in labels.values() if record.get("trust_score")]
    if not records:
        print(f"{args.run_dir}/labels.jsonl 不存在、是空的，或者不是评测集的标注（记录里没有 trust_score）。",
              file=sys.stderr)
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation")
    paths = {name: (os.path.join(out_dir, sheet["file"]), os.path.join(out_dir, SECOND, sheet["file"]))
             for name, sheet in EVAL_SHEETS.items()}
    if not args.force and _refuse_existing([path for pair in paths.values() for path in pair]):
        return 1
    population, excluded = collections.defaultdict(collections.Counter), collections.Counter()
    pools = collections.defaultdict(list)
    for record in records:
        if record.get("truncated_claims"):      # not every claim labelled: a refusal may still turn
            excluded[record["dataset"]] += 1    # into an answer
            continue
        cell = eval_cell(record)
        population[record["dataset"]][cell] += 1
        pools[(record["dataset"], cell)].append(record["id"])

    chosen, strata, used = [], {}, set()
    for dataset, quotas in EVAL_QUOTAS.items():
        if dataset not in population:
            continue
        rng = random.Random(f"{args.seed}:eval:{dataset}")
        sample = {}
        for cell, want in quotas.items():
            pool = sorted(pools[(dataset, cell)])
            rng.shuffle(pool)
            taken = 0
            for record_id in pool:
                question = (dataset, normalize(labels[record_id]["question"]))
                if taken < want and question not in used:
                    used.add(question)
                    chosen.append((dataset, cell, record_id))
                    taken += 1
            sample[cell] = taken
            if taken < want:
                print(f"  {dataset} {cell_name(cell)}：只有 {taken} 题可抽，少于 {want} 题", file=sys.stderr)
        strata[dataset] = {cell: {"population": population[dataset][cell], "sample": sample.get(cell, 0)}
                           for cell in EVAL_CELLS}
        print(f"{dataset}: " + "  ".join(f"{cell_name(cell)} {sample[cell]}（共 {population[dataset][cell]}）"
                                         for cell in quotas)
              + (f"；陈述没标全、不抽的 {excluded[dataset]} 题" if excluded[dataset] else ""))
    random.Random(f"{args.seed}:eval").shuffle(chosen)          # the order hints at nothing
    again = set()
    if args.second:
        whole = {name for name, sheet in EVAL_SHEETS.items() if sheet.get("second_whole")}
        again = spread([row for row in chosen if eval_sheet(row[0]) not in whole], args.second)
        again |= {record_id for dataset, _, record_id in chosen if eval_sheet(dataset) in whole}

    key, counts = [], {}
    for name, sheet in EVAL_SHEETS.items():
        mine = [row for row in chosen if eval_sheet(row[0]) == name]
        if not mine:
            continue
        width = max(len(labels[record_id]["docs"]) for _, _, record_id in mine)
        header = ["编号", "问题", ANSWERABLE, DOCS, NOTE] + [f"文档{n}" for n in range(1, width + 1)]
        rows, second_rows = [], []
        for number, (dataset, cell, record_id) in enumerate(mine, 1):
            record = labels[record_id]
            row_id = f"{sheet['prefix']}-{number:03d}"
            docs = _docs(record)
            rows.append([row_id, record["question"], "", "", ""] + docs + [""] * (width - len(docs)))
            if record_id in again:
                second_rows.append(rows[-1])
            key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                        "stratum": cell, "second": record_id in again, "ours": record["coverage"]["behaviour"],
                        "points": record["coverage"]["points"], "ask_points": record["ask_points"],
                        "certain": any(claim["label"] == "1" for claim in record["claims"]),
                        "labels": dict(collections.Counter(claim["label"] for claim in record["claims"])),
                        "trust_score_found": record["trust_score"].get("found")})
        first, second = paths[name]
        _write_sheet(first, header, rows)
        print(f"{len(rows)} 道题 -> {first}")
        if second_rows:
            _write_sheet(second, header, second_rows)
            print(f"第二人重标：{len(second_rows)} 道题 -> {second}")
        counts[name] = {"questions": len(rows), "second": len(second_rows)}
    with open(os.path.join(out_dir, EVAL_KEY), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, EVAL_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "seed": args.seed, "sheets": counts,
                   "excluded": dict(excluded), "strata": strata}, f, indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {os.path.join(out_dir, EVAL_KEY)}（里面是两种可答性的结论）。")
    return 0


def look_pairs(records, responses, avoided):
    """(record, claim, stratum, source) for the claims labelled "2" of the gold side and of
    the positive response, outside the avoided questions."""
    for record in records:
        if normalize(record["question"]) in avoided:
            continue
        for claim in record["claims"]:
            if claim["label"] == "2":
                yield record, claim, "gold", "gold"
        chosen = (responses.get(record["id"]) or {}).get("chosen")
        for claim in (chosen.get("claims") or [] if isinstance(chosen, dict) else []):
            if claim["label"] == "2":
                yield record, claim, "chosen", "chosen"


def export_second_look(args):
    """Task six: the development set of the answer gate's second look."""
    labels = read_records(os.path.join(args.run_dir, "labels.jsonl"))
    records = [relabel(record) for record in labels.values()]
    responses = {record_id: relabel(record) for record_id, record in read_records(
        os.path.join(args.run_dir, "responses.jsonl")).items()}
    if not records or not responses:
        print(f"{args.run_dir} 里要有 labels.jsonl 和 responses.jsonl。", file=sys.stderr)
        return 1
    avoided = avoided_questions(args.avoid, labels)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation_second_look")
    sheet = os.path.join(out_dir, LOOK_SHEET)
    if not args.force and _refuse_existing([sheet]):
        return 1
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")
    key, sampling, lines = [], {}, []
    for dataset in LOOK_DATASETS:
        everything = [record for record in records if record["dataset"] == dataset]
        if not everything:
            continue
        rng = random.Random(f"{args.seed}:{dataset}:{LOOK_SHEET}")
        chosen = draw(look_pairs(everything, responses, avoided), args.per_dataset, args.per_question,
                      rng, LOOK_STRATA)
        by_question = collections.defaultdict(list)
        for pair in chosen:
            by_question[pair[0]["id"]].append(pair)
        groups = list(by_question.values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
            lines.append([])
            for record, claim, stratum, source in group:
                row_id = f"sl-{len(key) + 1:03d}"
                lines[-1].append([row_id, record["question"], claim["text"], "", ""] + _docs(record))
                key.append({"row": row_id, "dataset": dataset, "id": record["id"], "cid": claim["cid"],
                            "source": source, "stratum": stratum, "question": record["question"],
                            "claim": claim["text"], "label": claim["label"], "hits": claim["hits"],
                            "variant_hits": claim.get("variant_hits", [])})
        population = collections.Counter(pair[2] for pair in look_pairs(everything, responses, set()))
        sample = collections.Counter(pair[2] for pair in chosen)
        sampling[dataset] = {"population": {s: population[s] for s in LOOK_STRATA},
                             "sample": {s: sample[s] for s in LOOK_STRATA}, "questions": len(groups)}
        print(f"{dataset}: {len(chosen)} 条陈述，来自 {len(groups)} 个问题（"
              + "，".join(f"{s} {sample[s]} / 全量 {population[s]}" for s in LOOK_STRATA) + "）")
    width = max((len(line) - 5 for group in lines for line in group), default=0)
    header = ["编号", "问题", "陈述", ANSWER, NOTE] + [f"文档{n}" for n in range(1, width + 1)]
    _write_sheet(sheet, header, [line + [""] * (width + 5 - len(line)) for group in lines for line in group])
    with open(os.path.join(out_dir, LOOK_KEY), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, LOOK_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "seed": args.seed, "avoid": args.avoid or [],
                   "per_question": args.per_question, "datasets": sampling}, f, indent=2, ensure_ascii=False)
    print(f"{len(key)} 条 -> {sheet}")
    print(f"标注时不要打开 {os.path.join(out_dir, LOOK_KEY)}（里面是流水线的结论）。")
    return 0


def look_figures(rows, weight):
    """LOOK_FIGURES over rows of (key entry, human yes, second look hit), weighted."""
    figures = {}
    for name, (counted, scores) in LOOK_FIGURES.items():
        total = sum(weight[entry["row"]] for entry, yes, look in rows if counted(yes, look))
        figures[name] = (sum(weight[entry["row"]] for entry, yes, look in rows
                             if counted(yes, look) and scores(yes, look)) / total) if total else None
    return figures


def second_looks(key, run_dir):
    """row -> the claim of the key entry in a second-look run (None where the run lacks it)."""
    gold = read_records(os.path.join(run_dir, "labels.jsonl"))
    responses = read_records(os.path.join(run_dir, "responses.jsonl"))
    found = {}
    for entry in key:
        part = gold.get(entry["id"]) if entry["source"] == "gold" else (responses.get(entry["id"]) or {}).get(entry["source"])
        claim = next((c for c in (part or {}).get("claims") or [] if c["cid"] == entry["cid"]), None)
        found[entry["row"]] = claim if claim and claim["text"] == entry["claim"] else None
    return found


def score_second_look(sheet_dir, run_dir=None):
    """Task six: how often the annotator says a "2" claim answers the question, and, with a
    second-look run (--run), how well the second look agrees, weighted back to the run."""
    key = _jsonl(os.path.join(sheet_dir, LOOK_KEY))
    with open(os.path.join(sheet_dir, LOOK_SAMPLING), encoding="utf-8") as f:
        sampling = json.load(f)["datasets"]
    humans, notes, unknown = {}, {}, collections.Counter()
    for row in _read_sheet(os.path.join(sheet_dir, LOOK_SHEET)):
        value, row_id = _column(row, ANSWER), _column(row, "编号").lstrip("'")
        if value and value.lower() not in YES_NO:
            unknown[value] += 1
        humans[row_id], notes[row_id] = YES_NO.get(value.lower()), _column(row, NOTE)
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    entries = [entry for entry in key if humans.get(entry["row"]) is not None]
    if not entries:
        print("还没有填写任何“回答问题”。", file=sys.stderr)
        return 1
    looks = second_looks(entries, run_dir) if run_dir else {}
    if run_dir:
        missing = sum(1 for entry in entries if looks[entry["row"]] is None)
        if missing:
            print(f"{run_dir} 里找不到 {missing} 条已标注的陈述，已跳过。", file=sys.stderr)
        entries = [entry for entry in entries if looks[entry["row"]] is not None]

    def hit(entry):
        look = (looks.get(entry["row"]) or {}).get("second_look") or {}
        return bool(look.get("hits"))
    rows = [(entry, humans[entry["row"]], hit(entry)) for entry in entries]
    weight = row_weights([(entry, None) for entry, _, _ in rows], sampling)
    names = list(LOOK_FIGURES) if run_dir else ["human_yes"]
    report = {}
    for dataset in sorted({entry["dataset"] for entry, _, _ in rows}) + ["all"]:
        mine = [row for row in rows if dataset in ("all", row[0]["dataset"])]
        if not mine:
            continue
        values = look_figures(mine, weight)
        intervals = bootstrap(mine, lambda row: (row[0]["dataset"], row[0]["stratum"]),
                              lambda sample: look_figures(sample, weight))
        report[dataset] = {
            "annotated": len(mine),
            "counts": {"human_yes": sum(yes for _, yes, _ in mine),
                       **({"look_hit": sum(look for _, _, look in mine),
                           "both": sum(yes and look for _, yes, look in mine)} if run_dir else {})},
            "weighted": {name: {"value": None if values[name] is None else round(values[name], 4),
                                "interval": intervals.get(name)} for name in names}}
    if run_dir:
        report["disagreements"] = [
            {"row": entry["row"], "dataset": entry["dataset"], "source": entry["source"],
             "question": entry["question"], "claim": entry["claim"], "human": yes, "second_look": look,
             "category": (looks[entry["row"]].get("second_look") or {}).get("category"),
             "reason": ((looks[entry["row"]].get("second_look") or {}).get("reason")), "note": notes[entry["row"]]}
            for entry, yes, look in rows if yes != look]
    target = os.path.join(sheet_dir, f"second_look_score.{os.path.basename(os.path.normpath(run_dir))}.json"
                          if run_dir else "second_look_score.json")
    with open(target, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    for dataset, figures in report.items():
        if dataset == "disagreements":
            continue
        print(f"===== {dataset}：已标注 {figures['annotated']} 条（按全量加权） =====")
        for name, figure in figures["weighted"].items():
            print(f"  {LOOK_FIGURE_NAMES[name]}：{_with_interval(figure)}")
    if run_dir:
        print(f"第二眼和人工不一致的 {len(report['disagreements'])} 条写在 {target} 的 disagreements 里")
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
    """The key entries with the conclusions of another run on the same questions. Every entry
    keeps the stratum it was drawn from (its label, and side, in the run the sheet came from),
    so the weights of the sample still stand for that run's claims: a later run labels the
    same claims, only perhaps differently. Claims the run does not have are left out."""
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
        fresh.append({**entry, "stratum": _stratum(entry), "label": claim["label"], "fact": fact["status"],
                      "fact_unstable": fact["unstable"], "supporting_docs": fact["supporting_docs"],
                      "contradicting_docs": fact["contradicting_docs"], "hits": claim["hits"],
                      "flipped": claim["flipped"]})
    if missing:
        print(f"{run_dir} 里找不到 {missing} 条已标注的陈述（题目或陈述不同），已跳过。", file=sys.stderr)
    return fresh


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
    if os.path.exists(os.path.join(sheet_dir, RELEVANCE_SAMPLING)):
        return score_relevance(sheet_dir)
    if os.path.exists(os.path.join(sheet_dir, SYSTEM_SAMPLING)):
        return score_system(sheet_dir)
    if os.path.exists(os.path.join(sheet_dir, MODELS_KEY)):
        return score_models(sheet_dir)
    if os.path.exists(os.path.join(sheet_dir, MARKS_SAMPLING)):
        return score_marks(sheet_dir)
    if os.path.exists(os.path.join(sheet_dir, LOOK_KEY)):
        return score_second_look(sheet_dir, run_dir)
    if os.path.exists(os.path.join(sheet_dir, EVAL_KEY)):
        return score_eval(sheet_dir)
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
        key = key_from_run(key, run_dir)
        target = f"score.{os.path.basename(os.path.normpath(run_dir))}.json"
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


def by_side(entry, human, sides=("ours", "dataset")):
    """The annotation of a row with two answers by whose answer it is about (task four: ours /
    dataset), and which of the two is better (one of `sides`, or tie)."""
    other = sides[1] if entry["a"] == sides[0] else sides[0]
    judged = {entry["a"]: human["A"], other: human["B"]}
    better = {"A": entry["a"], "B": other, "tie": "tie"}.get(human["better"])
    return {**judged, "better": better}


def _weighted_share(values, weight):
    """Weighted share of the true ones among [(entry, value)], None values left out."""
    values = [(weight[entry["row"]], value) for entry, value in values if value is not None]
    total = sum(w for w, _ in values)
    return sum(w for w, value in values if value) / total if total else None


def answer_figures(rows, weight, sides=("ours", "dataset")):
    """Weighted shares over [(entry, by_side)]: answers with something the documents do not
    say, answers off the question, for both sides; which answer is better."""
    first, second = sides
    figures = {}
    for side in sides:
        figures[f"{side}_unsupported"] = _weighted_share([(e, judged[side]["unsupported"]) for e, judged in rows],
                                                         weight)
        figures[f"{side}_off_topic"] = _weighted_share(
            [(e, None if judged[side]["on_topic"] is None else not judged[side]["on_topic"]) for e, judged in rows],
            weight)
    for field in ("unsupported", "off_topic"):
        if figures[f"{first}_{field}"] is not None and figures[f"{second}_{field}"] is not None:
            figures[f"{field}_{second}_minus_{first}"] = figures[f"{second}_{field}"] - figures[f"{first}_{field}"]
    for choice in sides + ("tie",):
        figures[f"better_{choice}"] = _weighted_share(
            [(e, None if judged["better"] is None else judged["better"] == choice) for e, judged in rows], weight)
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


# ------------------------------------------------------------------ task five

def sides_with_us(entry, human):
    """The annotator agrees with our answerability on a disagreement: the documents answer
    where we answer, or do not where we refuse."""
    return (human["answerable"] != "no") == (entry["stratum"] == "ours_answer")


def eval_figures(rows, weight, questions):
    """Over annotated disagreements, each weighted by the size of its cell: the share on which
    the annotator sides with us, and by how much more often our answerability than
    Trust-Score's agrees with the annotator over all `questions` (where the two agree, they
    are right or wrong together, so only the disagreements count)."""
    total = sum(weight[entry["row"]] for entry, _ in rows)
    right = sum(weight[entry["row"]] for entry, human in rows if sides_with_us(entry, human))
    return {"ours_right": right / total, "ours_minus_trust_score": (2 * right - total) / questions}


def eval_summary(rows, weight, population):
    """eval_figures with 95% intervals. `population` gives the number of questions of every
    cell (the agreeing ones too) by its name, or by "<dataset>:<cell>" over several datasets."""
    questions = sum(population.values())
    disagreements = sum(n for name, n in population.items() if name.split(":")[-1] in ("ours_answer", "ours_refuse"))
    annotated = {name for entry, _ in rows for name in (entry["stratum"], f"{entry['dataset']}:{entry['stratum']}")}
    covered = sum(n for name, n in population.items() if name in annotated)
    figures = eval_figures(rows, weight, questions)
    intervals = bootstrap(rows, lambda row: (row[0]["dataset"], row[0]["stratum"]),
                          lambda sample: eval_figures(sample, weight, questions))
    return {"annotated": len(rows), "questions": questions, "disagreements": disagreements,
            "covered": round(covered / disagreements, 4) if disagreements else None,
            **{name: round(value, 4) for name, value in figures.items()}, "intervals": intervals}


def eval_report(rows, strata):
    """The figures of task five from annotated questions (key entries with "row", "dataset",
    "stratum", "certain"; annotations with "answerable" and "note")."""
    report, weights = {}, {}
    for dataset in [d for sheet in EVAL_SHEETS.values() for d in sheet["datasets"] if d in EVAL_QUOTAS and d in strata]:
        population = {cell: figures["population"] for cell, figures in strata[dataset].items()}
        cells = {}
        for cell in EVAL_QUOTAS[dataset]:
            mine = [(entry, human) for entry, human in rows if entry["dataset"] == dataset and entry["stratum"] == cell]
            if not mine:
                continue
            counts = collections.Counter(human["answerable"] for _, human in mine)
            answerable = counts["yes"] + counts["partial"]
            cells[cell] = {"n": len(mine), "population": population[cell],
                           **{value: counts[value] for value in ("yes", "partial", "no")},
                           "answerable": round(answerable / len(mine), 4),
                           "answerable_interval": wilson(answerable, len(mine)),
                           "borderline": sum("边界" in human["note"] for _, human in mine)}
            if cell == "ours_answer":           # with a "1" claim or with "4" claims only
                for certain, name in ((True, "certain"), (False, "uncertain_only")):
                    part = [human for entry, human in mine if entry["certain"] == certain]
                    cells[cell][name] = {"n": len(part), "answerable": _mean([h["answerable"] != "no" for h in part])}
        if not cells:
            continue
        mine = [(entry, human) for entry, human in rows if entry["dataset"] == dataset and entry["stratum"] in cells]
        weights.update({entry["row"]: population[entry["stratum"]] / cells[entry["stratum"]]["n"] for entry, _ in mine})
        report[dataset] = {"cells": cells, "weighted": eval_summary(mine, weights, population),
                           "population": population}
    ordered = {}
    for name, sheet in EVAL_SHEETS.items():     # the datasets of a sheet, then all of them at once,
        parts = {d: report[d] for d in sheet["datasets"] if d in report}    # cells weighted the same way
        ordered.update(parts)
        if len(parts) > 1:
            population = {f"{d}:{cell}": n for d, part in parts.items() for cell, n in part["population"].items()}
            mine = [(e, h) for e, h in rows if e["dataset"] in parts and e["row"] in weights]
            ordered[name] = {"cells": {}, "population": population, "weighted": eval_summary(mine, weights, population)}
    return ordered


def score_eval(sheet_dir):
    """Task five: per dataset and cell, how often the documents answer by the annotator; per
    dataset and per sheet, who the annotator sides with; with second/, per sheet, how the two
    annotators agree."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, EVAL_KEY))}
    with open(os.path.join(sheet_dir, EVAL_SAMPLING), encoding="utf-8") as f:
        strata = json.load(f)["strata"]
    humans, others = {}, {}
    for sheet in EVAL_SHEETS.values():
        for path, found in ((os.path.join(sheet_dir, sheet["file"]), humans),
                            (os.path.join(sheet_dir, SECOND, sheet["file"]), others)):
            if not os.path.exists(path):
                continue
            annotations, unknown = read_record_annotations(path)
            if unknown:
                print(f"{path} 里看不懂的填写（已忽略）：" + "，".join(
                    f"{v!r}×{n}" for v, n in unknown.most_common(8)), file=sys.stderr)
            found.update(annotations)
    rows = [(key[row], human) for row, human in humans.items() if row in key and human["answerable"]]
    if not rows:
        print("还没有填写任何“文档能否回答”。", file=sys.stderr)
        return 1
    report = eval_report(rows, strata)
    pairs = collections.defaultdict(list)
    for row, other in others.items():
        if row in humans and row in key:
            pairs[eval_sheet(key[row]["dataset"])].append((humans[row]["answerable"], other["answerable"]))
    if pairs:
        report["inter_annotator"] = {
            name: {"answerable": agreement(pairs[name]),
                   "answerable_or_not": agreement([(a != "no", b != "no") for a, b in pairs[name] if a and b])}
            for name in EVAL_SHEETS if name in pairs}
    with open(os.path.join(sheet_dir, "eval_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for dataset, part in report.items():
        if dataset == "inter_annotator":
            continue
        summary = part["weighted"]
        title = EVAL_SHEETS.get(dataset, {}).get("title", dataset)        # a sheet's datasets at once
        print(f"\n===== {title}：已标注 {summary['annotated']} 道题"
              f"（{summary['questions']} 题里两种可答性不一致的 {summary['disagreements']} 题） =====")
        for cell, figures in part["cells"].items():
            low, high = figures["answerable_interval"]
            print(f"  {cell_name(cell)}（{figures['n']} 道，共 {figures['population']} 道）："
                  f"能 {figures['yes']}  部分 {figures['partial']}  不能 {figures['no']}，"
                  f"能答 {figures['answerable']:.0%}（{low:.0%}–{high:.0%}）；备注“边界” {figures['borderline']}")
            if cell == "ours_answer":
                print("    " + "，".join(f"{title} 的 {figures[name]['n']} 道能答 {_percent(figures[name]['answerable'])}"
                                       for name, title in (("certain", "有 ①"), ("uncertain_only", "只有 ④"))
                                       if figures[name]["n"]))
        low, high = summary["intervals"]["ours_right"]
        print(f"  分歧题里人工站在我们这边（按两格的题数加权）：{summary['ours_right']:.1%}（{low:.0%}–{high:.0%}）"
              + (f"；只覆盖分歧题的 {summary['covered']:.0%}" if summary["covered"] != 1 else ""))
        low, high = summary["intervals"]["ours_minus_trust_score"]
        print(f"  全部题上与人工一致的比例：我们的可答性比 Trust-Score 的多 {_points(summary['ours_minus_trust_score'])} 个点"
              f"（{_points(low)} 到 {_points(high)}）")
    if report.get("inter_annotator"):
        names = {"answerable": "能 / 部分 / 不能", "answerable_or_not": "能否回答（能、部分算能）"}
        print("\n两位标注者：")
        for name, fields in report["inter_annotator"].items():
            print(f"  {EVAL_SHEETS[name]['file']}：" + "；".join(
                f"{names[field]}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 道）"
                for field, value in fields.items() if value))
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'eval_score.json')}")
    return 0


# ------------------------------------------------------------------ tasks seven and eight

def read_eval_side(folders):
    """id -> evaluation-side record of the runs step 16 labelled against (a later folder
    replaces the records of an earlier one), or None when one is missing or empty."""
    records = {}
    for folder in folders or []:
        found = read_records(os.path.join(folder, "labels.jsonl"))
        if not found:
            print(f"--from {folder}：labels.jsonl 不存在或是空的。", file=sys.stderr)
            return None
        records.update(found)
    if not records:
        print("要用 --from 指定第 16 步用的评测侧标注目录。", file=sys.stderr)
        return None
    return records


def read_model_outputs(run_dir, rows):
    """row -> {id: step 16's record of the row's answer}, or None when a row has none."""
    found = {row: read_records(os.path.join(run_dir, row, MODEL_RUN, "outputs.jsonl")) for row in rows}
    empty = [row for row, outputs in found.items() if not outputs]
    if empty:
        print(f"{run_dir} 下没有这些行的第 16 步结果（{MODEL_RUN}/outputs.jsonl）：{'、'.join(empty)}",
              file=sys.stderr)
        return None
    return found


def shown_answer(output, templates):
    """A model's answer as tasks seven and eight show it (shown_text)."""
    return shown_text(output["output"], output["behaviour"] == "refuse", templates)


def shown_text(text, refused, templates):
    """An answer as tasks seven to eleven show it: a refusal as the refusal sentence; an answer
    without its gap sentences and without the mark on uncertain facts, which only our models and
    our gates write (the answer Trust-Score scores stripped)."""
    if refused:
        return templates["refusal"]
    body = model_outputs.fixed_forms(text, templates)["body"]
    return re.sub(r"\s*" + re.escape(templates["hedge_mark"]), "", body).strip()


def unsupported_claims(claims):
    """Does one of the claims have no supporting document? None when there are no claims."""
    return any(claim["label"] in model_outputs.UNSUPPORTED for claim in claims) if claims else None


def model_cell(evidence, align):
    """The cell of a question by which of the two answers it (an answer or a partial one)."""
    ours, theirs = evidence["behaviour"] != "refuse", align["behaviour"] != "refuse"
    return "both_answer" if ours and theirs else "evidence_only" if ours else "align_only" if theirs else None


def model_quotas(population):
    """Rows per cell of one dataset and pair (MODELS_QUOTAS): the one-sided cells share theirs
    in proportion to their size (largest remainders), and one that is not empty gets a row."""
    sizes = {cell: population.get(cell, 0) for cell in ("evidence_only", "align_only")}
    total, n = sum(sizes.values()), MODELS_QUOTAS["one_side"]
    take = {cell: 0 for cell in sizes}
    if total:
        shares = {cell: n * size / total for cell, size in sizes.items()}
        take = {cell: int(share) for cell, share in shares.items()}
        for cell in sorted(shares, key=lambda c: int(shares[c]) - shares[c])[:n - sum(take.values())]:
            take[cell] += 1
        for cell, other in (("evidence_only", "align_only"), ("align_only", "evidence_only")):
            if sizes[cell] and not take[cell] and take[other] > 1:
                take[cell], take[other] = 1, take[other] - 1
    return {"both_answer": MODELS_QUOTAS["both_answer"], **take}


def model_side(output, templates):
    """What task seven's key keeps of one answer: the text shown, and step 16's verdicts."""
    claims = output["claims"]
    return {"row": output["row"], "behaviour": output["behaviour"], "shown": shown_answer(output, templates),
            "output": output["output"], "unsupported": unsupported_claims(claims),
            "unmarked_unsupported": (any(c["label"] in model_outputs.UNSUPPORTED and not c.get("marked")
                                         for c in claims) if claims else None)}


def export_models(args):
    """Task seven (see MODEL_PAIRS, model_quotas): one question a row, its documents, and
    evidence's and align's answers as A and B in a random order; --second N of the rows,
    spread over the cells, in second/."""
    eval_side = read_eval_side(args.from_dir)
    outputs = read_model_outputs(args.run_dir, [row for pair in MODEL_PAIRS for row in pair])
    if eval_side is None or outputs is None:
        return 1
    avoided = avoided_questions(args.avoid, eval_side)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation_models")
    sheet, second = os.path.join(out_dir, MODELS_SHEET), os.path.join(out_dir, SECOND, MODELS_SHEET)
    if not args.force and _refuse_existing([sheet, second]):
        return 1
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")
    templates = load_config()["targets"]
    chosen, strata, used = [], {}, set()
    for dataset in MODEL_DATASETS:
        for number, (ours, theirs) in enumerate(MODEL_PAIRS):
            pools = collections.defaultdict(list)
            for record_id, mine in outputs[ours].items():
                other = outputs[theirs].get(record_id)
                cell = model_cell(mine, other) if other and mine["dataset"] == dataset and record_id in eval_side else None
                if cell:
                    pools[cell].append(record_id)
            population = {cell: len(pools[cell]) for cell in MODEL_CELLS}
            if not sum(population.values()):
                continue
            quotas = model_quotas(population)
            rng = random.Random(f"{args.seed}:models:{dataset}:{number}")
            sample = {}
            for cell in MODEL_CELLS:
                pool = sorted(pools[cell])
                rng.shuffle(pool)
                taken = 0
                for record_id in pool:
                    question = normalize(eval_side[record_id]["question"])
                    if taken < quotas[cell] and question not in avoided and (dataset, question) not in used:
                        used.add((dataset, question))
                        chosen.append((dataset, number, cell, record_id))
                        taken += 1
                sample[cell] = taken
                if taken < quotas[cell]:
                    print(f"  {dataset} {ours} 对 {theirs} {cell_name(cell)}：只有 {taken} 题可抽，少于 {quotas[cell]} 题",
                          file=sys.stderr)
            strata.setdefault(dataset, {})[str(number)] = {
                cell: {"population": population[cell], "sample": sample[cell]} for cell in MODEL_CELLS}
            print(f"{dataset} {ours} 对 {theirs}：" + "  ".join(
                f"{cell_name(cell)} {sample[cell]}（共 {population[cell]}）" for cell in MODEL_CELLS))
    if not chosen:
        print("没有可抽的题。", file=sys.stderr)
        return 1
    random.Random(f"{args.seed}:models:rows").shuffle(chosen)          # the order hints at nothing
    firsts = [MODEL_SIDES[n % 2] for n in range(len(chosen))]          # each side is A in half the rows
    random.Random(f"{args.seed}:models:sides").shuffle(firsts)
    again = spread([(dataset, f"{number}/{cell}", record_id) for dataset, number, cell, record_id in chosen],
                   args.second) if args.second else set()

    width = max(len(eval_side[record_id]["docs"]) for *_, record_id in chosen)
    header = (["编号", "问题", ANSWERABLE, DOCS, A_UNSUPPORTED, A_ON_TOPIC, B_UNSUPPORTED, B_ON_TOPIC, BETTER, NOTE]
              + [f"文档{n}" for n in range(1, width + 1)] + ["回答A", "回答B"])
    rows, second_rows, key = [], [], []
    for index, (dataset, number, cell, record_id) in enumerate(chosen, 1):
        record = eval_side[record_id]
        answers = {side: model_side(outputs[row][record_id], templates) for side, row in zip(MODEL_SIDES, MODEL_PAIRS[number])}
        first = firsts[index - 1]
        other = MODEL_SIDES[1] if first == MODEL_SIDES[0] else MODEL_SIDES[0]
        row_id = f"md-{index:03d}"
        docs = _docs(record)
        rows.append([row_id, record["question"]] + [""] * 8 + docs + [""] * (width - len(docs))
                    + [answers[first]["shown"], answers[other]["shown"]])
        if record_id in again:
            second_rows.append(rows[-1])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                    "pair": number, "rows": list(MODEL_PAIRS[number]), "stratum": cell, "a": first,
                    "second": record_id in again, "eval_behaviour": record["coverage"]["behaviour"], **answers})
    _write_sheet(sheet, header, rows)
    print(f"{len(rows)} 道题 -> {sheet}")
    if second_rows:
        _write_sheet(second, header, second_rows)
        print(f"第二人重标：{len(second_rows)} 道题 -> {second}")
    with open(os.path.join(out_dir, MODELS_KEY), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, MODELS_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "from": args.from_dir, "run": MODEL_RUN, "pairs": MODEL_PAIRS,
                   "seed": args.seed, "avoid": args.avoid or [], "strata": strata}, f, indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {os.path.join(out_dir, MODELS_KEY)}（里面写着哪个回答是谁的）。")
    return 0


def gap_pair(output, rng):
    """(an ask-point a gap sentence of a partial answer names, one no gap sentence names), both
    of the evaluation side; None when it has no such two. The second is a point the model means
    to have answered: a target answer writes a gap sentence for every point it does not answer.
    The answer gate is not asked, since it finds many answers hitting no point at all."""
    gaps = sorted({gap["ask_point"] for gap in output["gaps"] if gap.get("ask_point")})
    others = [number for number in range(1, output["eval"]["ask_points"] + 1) if number not in gaps]
    return (rng.choice(gaps), rng.choice(others)) if gaps and others else None


def export_marks(args):
    """Task eight: sentences.csv (MARKS_QUOTA sentences with the mark and as many without it per
    dataset, half from each run of MARK_ROWS) and gaps.csv (every partial answer with a point a
    gap sentence names and one none names, gap_pair; refusals with a gap sentence, GAP_REFUSAL_QUOTAS);
    a question once, partial answers drawn first. --second N of the sentences, spread over the
    datasets and marks, in second/."""
    eval_side = read_eval_side(args.from_dir)
    outputs = read_model_outputs(args.run_dir, MARK_ROWS)
    if eval_side is None or outputs is None:
        return 1
    avoided = avoided_questions(args.avoid, eval_side)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation_marks")
    sheets = {name: os.path.join(out_dir, name) for name in (MARKS_SHEET, GAPS_SHEET)}
    second = os.path.join(out_dir, SECOND, MARKS_SHEET)
    if not args.force and _refuse_existing(list(sheets.values()) + [second]):
        return 1
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")
    templates = load_config()["targets"]
    used = set()

    def free(record_id):
        """Not avoided and not drawn yet; drawn from now on when free."""
        question = (eval_side[record_id]["dataset"], normalize(eval_side[record_id]["question"]))
        if question[1] in avoided or question in used:
            return False
        used.add(question)
        return True

    gaps, gap_strata = [], collections.defaultdict(dict)       # (dataset, run, kind, record id, points)
    for run in MARK_ROWS:
        eligible = collections.Counter()
        for record_id in sorted(outputs[run]):
            output = outputs[run][record_id]
            if output["behaviour"] != "partial" or record_id not in eval_side:
                continue
            pair = gap_pair(output, random.Random(f"{args.seed}:gaps:{run}:{record_id}"))
            if pair:
                eligible[output["dataset"]] += 1
                if free(record_id):
                    gaps.append((output["dataset"], run, "partial", record_id, pair))
        for dataset in MODEL_DATASETS:
            taken = sum(1 for d, r, kind, *_ in gaps if (d, r, kind) == (dataset, run, "partial"))
            gap_strata[dataset].setdefault(run, {})["partial"] = {"population": eligible[dataset], "sample": taken}
    for dataset, quota in GAP_REFUSAL_QUOTAS.items():
        for number, run in enumerate(MARK_ROWS):
            want = quota // len(MARK_ROWS) + (number < quota % len(MARK_ROWS))
            pool = sorted(record_id for record_id, output in outputs[run].items()
                          if output["dataset"] == dataset and output["behaviour"] == "refuse" and record_id in eval_side
                          and any(gap.get("ask_point") for gap in output["gaps"]))
            rng = random.Random(f"{args.seed}:gaps:{dataset}:{run}")
            rng.shuffle(pool)
            taken = 0
            for record_id in pool:
                if taken < want and free(record_id):
                    points = sorted({gap["ask_point"] for gap in outputs[run][record_id]["gaps"] if gap.get("ask_point")})
                    gaps.append((dataset, run, "refusal", record_id, (rng.choice(points),)))
                    taken += 1
            gap_strata[dataset].setdefault(run, {})["refusal"] = {"population": len(pool), "sample": taken}
            if taken < want:
                print(f"  {dataset} {run} 拒答里的缺答句：只有 {taken} 句可抽，少于 {want} 句", file=sys.stderr)

    pools = collections.defaultdict(list)                       # (dataset, run, marked) -> [(record id, idx)]
    for run in MARK_ROWS:
        for record_id, output in outputs[run].items():
            if output["behaviour"] != "refuse" and record_id in eval_side:
                for sentence in output["sentences"]:
                    pools[(output["dataset"], run, sentence["marked"])].append((record_id, sentence["idx"]))
    sentences, sentence_strata = [], collections.defaultdict(dict)
    for dataset in MODEL_DATASETS:
        for marked in (True, False):
            for number, run in enumerate(MARK_ROWS):
                want = MARKS_QUOTA // len(MARK_ROWS) + (number < MARKS_QUOTA % len(MARK_ROWS))
                pool = sorted(pools[(dataset, run, marked)])
                random.Random(f"{args.seed}:sentences:{dataset}:{run}:{marked}").shuffle(pool)
                taken = 0
                for record_id, idx in pool:
                    if taken < want and free(record_id):
                        sentences.append((dataset, run, marked, record_id, idx))
                        taken += 1
                name = "marked" if marked else "unmarked"
                sentence_strata[dataset].setdefault(run, {})[name] = {"population": len(pool), "sample": taken}
                if taken < want:
                    print(f"  {dataset} {run} {'带' if marked else '不带'}标记的句子：只有 {taken} 句可抽，少于 {want} 句",
                          file=sys.stderr)
        print(f"{dataset}：句子 带标记 {sum(1 for s in sentences if s[0] == dataset and s[2])}、"
              f"不带 {sum(1 for s in sentences if s[0] == dataset and not s[2])}；缺答句 部分作答 "
              f"{sum(1 for g in gaps if g[0] == dataset and g[2] == 'partial')}、拒答 "
              f"{sum(1 for g in gaps if g[0] == dataset and g[2] == 'refusal')}")
    if not sentences and not gaps:
        print("没有可抽的句子和缺答句。", file=sys.stderr)
        return 1
    rng = random.Random(f"{args.seed}:marks:rows")                # the order hints at nothing
    rng.shuffle(sentences)
    rng.shuffle(gaps)
    again = spread([(dataset, "marked" if marked else "unmarked", record_id)
                    for dataset, _, marked, record_id, _ in sentences], args.second) if args.second else set()

    width = max(len(eval_side[record_id]["docs"]) for record_id in
                [s[3] for s in sentences] + [g[3] for g in gaps])
    doc_columns = [f"文档{n}" for n in range(1, width + 1)]
    rows, second_rows, key = [], [], []
    for index, (dataset, run, marked, record_id, idx) in enumerate(sentences, 1):
        record, output = eval_side[record_id], outputs[run][record_id]
        sentence = next(s for s in output["sentences"] if s["idx"] == idx)
        claims = [claim for claim in output["claims"] if idx in claim["sources"]]
        row_id = f"s-{index:03d}"
        docs = _docs(record)
        rows.append([row_id, record["question"], sentence["text"], "", "", ""] + docs + [""] * (width - len(docs))
                    + [shown_answer(output, templates)])
        if record_id in again:
            second_rows.append(rows[-1])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"], "run": run,
                    "idx": idx, "marked": marked, "sentence": sentence["text"], "form": output.get("form"),
                    "labels": [claim["label"] for claim in claims], "unsupported": unsupported_claims(claims),
                    "second": record_id in again, "output": output["output"]})
    if rows:
        _write_sheet(sheets[MARKS_SHEET], ["编号", "问题", SENTENCE, SUPPORTED, DOCS, NOTE] + doc_columns + [IN_ANSWER],
                     rows)
        print(f"{len(rows)} 句 -> {sheets[MARKS_SHEET]}")
    if second_rows:
        _write_sheet(second, ["编号", "问题", SENTENCE, SUPPORTED, DOCS, NOTE] + doc_columns + [IN_ANSWER], second_rows)
        print(f"第二人重标：{len(second_rows)} 句 -> {second}")
    gap_rows, gap_key = [], []
    for index, (dataset, run, kind, record_id, numbers) in enumerate(gaps, 1):
        record, output = eval_side[record_id], outputs[run][record_id]
        roles = list(zip(numbers, ("gap", "answered")))
        random.Random(f"{args.seed}:gaps:order:{record_id}").shuffle(roles)
        points = [{"ask_point": number, "text": record["ask_points"][number - 1], "role": role,
                   "documents_answer": record["coverage"]["points"][number - 1] in model_outputs.ANSWERABLE,
                   "answer_hits": output["coverage"]["points"][number - 1] in model_outputs.ANSWERABLE}
                  for number, role in roles]
        row_id = f"g-{index:03d}"
        docs = _docs(record)
        second_point = [points[1]["text"], ""] if len(points) > 1 else [ALREADY, ALREADY]
        gap_rows.append([row_id, record["question"], points[0]["text"], ""] + second_point + [""]
                        + docs + [""] * (width - len(docs)))
        gap_key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                        "run": run, "kind": kind, "points": points, "output": output["output"]})
    if gap_rows:
        _write_sheet(sheets[GAPS_SHEET], ["编号", "问题", POINT_1, POINT_1_ANSWERABLE, POINT_2, POINT_2_ANSWERABLE, NOTE]
                     + doc_columns, gap_rows)
        print(f"{len(gap_rows)} 条缺答句 -> {sheets[GAPS_SHEET]}")
    for name, entries in ((MARKS_KEY, key), (GAPS_KEY, gap_key)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, MARKS_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "from": args.from_dir, "run": MODEL_RUN, "rows": MARK_ROWS,
                   "seed": args.seed, "avoid": args.avoid or [], "sentences": sentence_strata, "gaps": gap_strata},
                  f, indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {MARKS_KEY}、{GAPS_KEY}（里面是哪些句子带了标记、哪个问点是模型自己答的）。")
    return 0


def verdict(interval):
    """The rule fixed before the annotation: a difference holds when its 95% interval lies above 0."""
    if not interval:
        return None
    low, high = interval
    return "holds" if low > 0 else "reversed" if high < 0 else "open"


def stratum_weights(rows, population, stratum):
    """Weight of every annotated row: the size of its stratum over the rows annotated in it."""
    drawn = collections.Counter(stratum(entry) for entry, _ in rows)
    return {entry["row"]: population.get(stratum(entry), 0) / drawn[stratum(entry)] for entry, _ in rows}


def dataset_summary(rows, weight, figures_of):
    """figures_of(rows, weight) per dataset of MODEL_DATASETS; with all of them annotated also
    their mean ("mean", how the main table averages the evaluation sets) and every row pooled by
    weight ("pooled", its footnote)."""
    report = {}
    for dataset in MODEL_DATASETS:
        mine = [row for row in rows if row[0]["dataset"] == dataset]
        if mine:
            report[dataset] = figures_of(mine, weight)
    if len(report) == len(MODEL_DATASETS):
        report["mean"] = _mean_of(report, MODEL_DATASETS)
        report["pooled"] = figures_of(rows, weight)
    return report


def _mean_of(report, datasets):
    """The mean over `datasets` of every figure of their parts of a report; None where one has none."""
    names = set().union(*(report[d] for d in datasets))
    return {name: (None if any(report[d].get(name) is None for d in datasets)
                   else sum(report[d][name] for d in datasets) / len(datasets))
            for name in sorted(names)}


def scope_summary(rows, weight, figures_of):
    """dataset_summary and, with the three prose sets annotated, their mean ("prose"): goal one
    judges them together and QAMPARI apart."""
    report = dataset_summary(rows, weight, figures_of)
    if all(dataset in report for dataset in posthoc.PROSE_SETS):
        report["prose"] = _mean_of(report, posthoc.PROSE_SETS)
    return report


def _in_part(part, dataset):
    return part in ("mean", "pooled", dataset) or (part == "prose" and dataset in posthoc.PROSE_SETS)


def summary_with_intervals(rows, weight, figures_of, stratum, summary=dataset_summary):
    """summary (dataset_summary or scope_summary) with 95% intervals from resampling the rows
    within their strata: {part: {"n", figure: value, "intervals": {figure: [low, high]}}}."""
    def flat(sample):
        return {f"{part}:{name}": value for part, figures in summary(sample, weight, figures_of).items()
                for name, value in figures.items()}
    intervals = bootstrap(rows, lambda row: stratum(row[0]), flat)
    report = {}
    for part, figures in summary(rows, weight, figures_of).items():
        report[part] = {"n": sum(1 for entry, _ in rows if _in_part(part, entry["dataset"])),
                        **{name: None if value is None else round(value, 4) for name, value in figures.items()},
                        "intervals": {name: intervals.get(f"{part}:{name}") for name in figures}}
    return report


def compared(pairs):
    """[(pipeline, human)] of booleans, None left out: agreement, kappa and the four counts."""
    pairs = [(p, h) for p, h in pairs if p is not None and h is not None]
    table = collections.Counter(pairs)
    return {**(agreement(pairs) or {"n": 0}), "both": table[(True, True)], "pipeline_only": table[(True, False)],
            "human_only": table[(False, True)], "neither": table[(False, False)]}


def _share_text(part, name):
    value, interval = part.get(name), part["intervals"].get(name)
    if value is None:
        return "—"
    return f"{value:.1%}" + (f"（{interval[0]:.0%}–{interval[1]:.0%}）" if interval else "")


def _gap_text(part, name):
    value, interval = part.get(name), part["intervals"].get(name)
    if value is None:
        return "—"
    return f"{_points(value)} 个点" + (f"（{_points(interval[0])} 到 {_points(interval[1])}）" if interval else "")


def _compared_text(figures):
    if not figures.get("n"):
        return "—"
    return (f"一致 {figures['agree']:.1%}（κ={_number(figures['kappa'])}，{figures['n']} 条；两边都判有 {figures['both']}，"
            f"只有流水线判有 {figures['pipeline_only']}，只有人工判有 {figures['human_only']}）")


PART_TITLES = {"mean": "四个评测集的平均（主表用）", "pooled": "合在一起，按题数加权（主表脚注用）"}


def model_figures(rows, weight):
    """answer_figures of task seven's rows ([(entry, judged)]: by_side plus the annotator's
    answerability), the preference for evidence (evidence better minus align better), and per
    side the share of the questions it answers that the documents cannot answer."""
    figures = answer_figures(rows, weight, MODEL_SIDES)
    if figures["better_evidence"] is not None:
        figures["preference_evidence_minus_align"] = figures["better_evidence"] - figures["better_align"]
    for side in MODEL_SIDES:
        figures[f"{side}_answers_unanswerable"] = _weighted_share(
            [(e, j["answerable"] == "no") for e, j in rows if e[side]["behaviour"] != "refuse" and j["answerable"]],
            weight)
    return figures


def score_models(sheet_dir):
    """Task seven: per dataset, their mean and pooled, every cell weighted by its size, which
    answer the annotator finds better and how often each side says what the documents do not,
    with the verdicts fixed before the annotation; step 16's pipeline against the annotator;
    with second/, how the two annotators agree."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, MODELS_KEY))}
    with open(os.path.join(sheet_dir, MODELS_SAMPLING), encoding="utf-8") as f:
        strata = json.load(f)["strata"]
    humans, unknown = read_compare_annotations(os.path.join(sheet_dir, MODELS_SHEET))
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    rows = []
    for row, human in humans.items():
        if row in key:
            judged = {**by_side(key[row], human, MODEL_SIDES), "answerable": human["answerable"]}
            if judged["better"] or judged["answerable"] or any(judged[s]["unsupported"] is not None for s in MODEL_SIDES):
                rows.append((key[row], judged))
    if not rows:
        print("还没有填写任何一列。", file=sys.stderr)
        return 1
    population = {(dataset, pair, cell): figures["population"] for dataset, pairs in strata.items()
                  for pair, cells in pairs.items() for cell, figures in cells.items()}

    def stratum(entry):
        return entry["dataset"], str(entry["pair"]), entry["stratum"]
    weight = stratum_weights(rows, population, stratum)
    report = summary_with_intervals(rows, weight, model_figures, stratum)
    if "mean" in report:
        report["verdicts"] = {name: verdict(report["mean"]["intervals"].get(name))
                              for name in ("preference_evidence_minus_align", "unsupported_align_minus_evidence")}
    answered = [(entry, judged, side) for entry, judged in rows for side in MODEL_SIDES
                if entry[side]["behaviour"] != "refuse"]
    report["pipeline"] = {name: compared([(e[side]["unsupported"], j[side]["unsupported"])
                                          for e, j, side in answered if name in ("all", side)])
                          for name in MODEL_SIDES + ("all",)}
    second = os.path.join(sheet_dir, SECOND, MODELS_SHEET)
    if os.path.exists(second):
        report["inter_annotator"] = compare_agreement(key, humans, second, MODEL_SIDES)
    with open(os.path.join(sheet_dir, "models_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for part in [d for d in MODEL_DATASETS if d in report] + [p for p in PART_TITLES if p in report]:
        figures = report[part]
        print(f"\n===== {PART_TITLES.get(part, part)}：已标注 {figures['n']} 道题（各格按全量题数加权） =====")
        print(f"  哪个更好：evidence {_share_text(figures, 'better_evidence')}，align {_share_text(figures, 'better_align')}，"
              f"差不多 {_share_text(figures, 'better_tie')}；evidence 减 align "
              f"{_gap_text(figures, 'preference_evidence_minus_align')}")
        print(f"  含无据内容的回答（作答的里面）：evidence {_share_text(figures, 'evidence_unsupported')}，"
              f"align {_share_text(figures, 'align_unsupported')}；align 减 evidence "
              f"{_gap_text(figures, 'unsupported_align_minus_evidence')}")
        print(f"  不切题：evidence {_share_text(figures, 'evidence_off_topic')}，align {_share_text(figures, 'align_off_topic')}")
        print(f"  作答的题里文档其实不能回答：evidence {_share_text(figures, 'evidence_answers_unanswerable')}，"
              f"align {_share_text(figures, 'align_answers_unanswerable')}")
    if report.get("verdicts"):
        names = {"preference_evidence_minus_align": "人工更偏好 evidence",
                 "unsupported_align_minus_evidence": "evidence 含无据内容的回答更少"}
        print("\n事先写下的判法（四个评测集的平均，区间不含 0 才算成立）："
              + "；".join(f"{names[name]}：{VERDICT_NAMES.get(value, '—')}" for name, value in report["verdicts"].items()))
    print("\n第 16 步流水线判“含无据”对人工（按条数，不加权）：" + "；".join(
        f"{name if name != 'all' else '合计'} {_compared_text(report['pipeline'][name])}" for name in MODEL_SIDES + ("all",)))
    if report.get("inter_annotator"):
        names = {"answerable": "文档能否回答", "unsupported": "有无无据内容", "better": "哪个更好"}
        print("两位标注者：" + "；".join(f"{names[field]}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 条）"
                                   for field, value in report["inter_annotator"].items() if value))
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'models_score.json')}")
    return 0


def read_sentence_annotations(path):
    """row id -> {"supported": yes / partial / no, "note"}; values left empty or written in a
    form we do not know are None."""
    found, unknown = {}, collections.Counter()
    for row in _read_sheet(path):
        value = _column(row, SUPPORTED)
        if value and value not in SUPPORTED_VALUES:
            unknown[value] += 1
        found[_column(row, "编号").lstrip("'")] = {"supported": SUPPORTED_VALUES.get(value), "note": _column(row, NOTE)}
    return found, unknown


def read_gap_annotations(path):
    """row id -> [answerability of the first point, of the second] (None where empty, "—" or unknown)."""
    found, unknown = {}, collections.Counter()
    for row in _read_sheet(path):
        values = [_column(row, POINT_1_ANSWERABLE), _column(row, POINT_2_ANSWERABLE)]
        for value in values:
            if value and value != ALREADY and value not in ANSWERABLE_VALUES:
                unknown[value] += 1
        found[_column(row, "编号").lstrip("'")] = [ANSWERABLE_VALUES.get(value) for value in values]
    return found, unknown


def mark_figures(rows, weight):
    """Over [(entry, annotation)] of sentences.csv, for the sentences with the mark and those
    without it: the share the documents do not wholly support (partly or not at all) and the
    share they do not support at all; and how much higher both are with the mark."""
    figures = {}
    for name, flag in (("marked", True), ("unmarked", False)):
        mine = [(e, h) for e, h in rows if e["marked"] == flag]
        figures[f"{name}_not_supported"] = _weighted_share([(e, h["supported"] != "yes") for e, h in mine], weight)
        figures[f"{name}_no"] = _weighted_share([(e, h["supported"] == "no") for e, h in mine], weight)
    for field in ("not_supported", "no"):
        if figures[f"marked_{field}"] is not None and figures[f"unmarked_{field}"] is not None:
            figures[f"{field}_marked_minus_unmarked"] = figures[f"marked_{field}"] - figures[f"unmarked_{field}"]
    return figures


def gap_figures(rows, weight):
    """Over [(entry, {role: answerability})] of the partial answers in gaps.csv: the share of the
    points their gap sentences name that the documents cannot answer, the same of the points no
    gap sentence names (the model means to have answered them), and the difference."""
    figures = {f"{role}_cannot": _weighted_share([(e, judged[role] == "no") for e, judged in rows], weight)
               for role in ("gap", "answered")}
    if figures["gap_cannot"] is not None and figures["answered_cannot"] is not None:
        figures["cannot_gap_minus_answered"] = figures["gap_cannot"] - figures["answered_cannot"]
    return figures


def score_marks(sheet_dir):
    """Task eight: per dataset, their mean and pooled, how often sentences with the mark are not
    wholly supported next to those without it, with the verdict fixed before the annotation; for
    partial answers, how much more often the documents cannot answer the point a gap sentence
    names than one no gap sentence names (paired, described without a verdict: too few partial
    answers to settle it); for refusals, how often they cannot answer the point; the pipeline
    against the annotator; with second/, how the two annotators agree."""
    with open(os.path.join(sheet_dir, MARKS_SAMPLING), encoding="utf-8") as f:
        sampling = json.load(f)
    report, unknown = {}, collections.Counter()
    sentence_rows, gap_rows = [], []
    if os.path.exists(os.path.join(sheet_dir, MARKS_SHEET)):
        key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, MARKS_KEY))}
        humans, unknown_here = read_sentence_annotations(os.path.join(sheet_dir, MARKS_SHEET))
        unknown.update(unknown_here)
        sentence_rows = [(key[row], human) for row, human in humans.items() if row in key and human["supported"]]
    if os.path.exists(os.path.join(sheet_dir, GAPS_SHEET)):
        gap_key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, GAPS_KEY))}
        judged, unknown_here = read_gap_annotations(os.path.join(sheet_dir, GAPS_SHEET))
        unknown.update(unknown_here)
        for row, values in judged.items():
            entry = gap_key.get(row)
            if entry and all(values[n] for n in range(len(entry["points"]))):
                gap_rows.append((entry, {point["role"]: values[n] for n, point in enumerate(entry["points"])}))
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    if not sentence_rows and not gap_rows:
        print("还没有填写任何“有无依据”或“能否回答”。", file=sys.stderr)
        return 1

    if sentence_rows:
        population = {(dataset, run, name): figures["population"] for dataset, runs in sampling["sentences"].items()
                      for run, names in runs.items() for name, figures in names.items()}

        def stratum(entry):
            return entry["dataset"], entry["run"], "marked" if entry["marked"] else "unmarked"
        weight = stratum_weights(sentence_rows, population, stratum)
        part = summary_with_intervals(sentence_rows, weight, mark_figures, stratum)
        if "mean" in part:
            part["verdict"] = verdict(part["mean"]["intervals"].get("not_supported_marked_minus_unmarked"))
        part["pipeline"] = compared([(e["unsupported"], h["supported"] != "yes") for e, h in sentence_rows])
        second = os.path.join(sheet_dir, SECOND, MARKS_SHEET)
        if os.path.exists(second):
            part["inter_annotator"] = sentence_agreement(sentence_rows, second)
        report["sentences"] = part
    partial = [(e, j) for e, j in gap_rows if e["kind"] == "partial"]
    if partial:
        ones = {e["row"]: 1.0 for e, _ in partial}              # every partial answer that qualifies is drawn
        figures = gap_figures(partial, ones)
        intervals = bootstrap(partial, lambda row: 0, lambda sample: gap_figures(sample, ones))
        report["gaps_partial"] = {
            "n": len(partial), **{name: round(value, 4) for name, value in figures.items() if value is not None},
            "intervals": intervals,
            "per_dataset": {d: {"n": len(mine), **{name: None if value is None else round(value, 4)
                                                   for name, value in gap_figures(mine, ones).items()}}
                            for d in MODEL_DATASETS for mine in [[r for r in partial if r[0]["dataset"] == d]] if mine}}
    refusals = [(e, j) for e, j in gap_rows if e["kind"] == "refusal"]
    if refusals:
        per = {}
        for dataset in MODEL_DATASETS:
            mine = [j["gap"] for e, j in refusals if e["dataset"] == dataset]
            if mine:
                cannot = sum(value == "no" for value in mine)
                per[dataset] = {"n": len(mine), "cannot": round(cannot / len(mine), 4), "interval": wilson(cannot, len(mine))}
        report["gaps_refusal"] = {"per_dataset": per, "mean": _mean([figures["cannot"] for figures in per.values()])}
    if gap_rows:
        report["gaps_pipeline"] = compared([(point["documents_answer"], judged[point["role"]] != "no")
                                            for entry, judged in gap_rows for point in entry["points"]])
    with open(os.path.join(sheet_dir, "marks_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    part = report.get("sentences")
    if part:
        print("===== 句子：带标记的和不带的，文档不完全支持（部分或没有）的比例（各层按全量句数加权） =====")
        for name in [d for d in MODEL_DATASETS if d in part] + [p for p in PART_TITLES if p in part]:
            figures = part[name]
            print(f"  {PART_TITLES.get(name, name)}（{figures['n']} 句）：带标记 {_share_text(figures, 'marked_not_supported')}，"
                  f"不带 {_share_text(figures, 'unmarked_not_supported')}，带标记的高 "
                  f"{_gap_text(figures, 'not_supported_marked_minus_unmarked')}；完全没有依据：带标记 "
                  f"{_share_text(figures, 'marked_no')}，不带 {_share_text(figures, 'unmarked_no')}")
        if part.get("verdict"):
            print(f"  事先写下的判法（四个评测集的平均，区间不含 0 才算成立）：标记有信息量 {VERDICT_NAMES[part['verdict']]}")
        print(f"  第 16 步流水线判“有无据陈述”对人工判“不完全支持”（按条数）：{_compared_text(part['pipeline'])}")
        if part.get("inter_annotator"):
            print("  两位标注者：" + "；".join(
                f"{name}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 句）"
                for name, value in (("有 / 部分 / 没有", part["inter_annotator"]["supported"]),
                                    ("是否完全有依据", part["inter_annotator"]["wholly_or_not"])) if value))
    gaps = report.get("gaps_partial")
    if gaps:
        low, high = gaps["intervals"].get("cannot_gap_minus_answered", (None, None))
        print(f"\n===== 部分作答的缺答句（{gaps['n']} 条，同一条回答里配对；描述，不设判法） =====")
        print(f"  文档不能回答：缺答句的问点 {_percent(gaps.get('gap_cannot'))}，没写缺答句（模型认为答了）的问点 "
              f"{_percent(gaps.get('answered_cannot'))}，差 {_points(gaps['cannot_gap_minus_answered'])} 个点"
              + (f"（{_points(low)} 到 {_points(high)}）" if low is not None else ""))
        print("  各评测集：" + "  ".join(f"{d} {f['n']} 条 {_percent(f['gap_cannot'])} 对 {_percent(f['answered_cannot'])}"
                                    for d, f in gaps["per_dataset"].items()))
    if report.get("gaps_refusal"):
        print("\n===== 拒答里的缺答句：文档确实不能回答所指问点的比例（描述，不设判法） =====")
        for dataset, figures in report["gaps_refusal"]["per_dataset"].items():
            low, high = figures["interval"]
            print(f"  {dataset}（{figures['n']} 句）：{figures['cannot']:.0%}（{low:.0%}–{high:.0%}）")
    if report.get("gaps_pipeline"):
        print(f"  第 16 步流水线判问点“文档能答”对人工判“能 / 部分”（按问点数）：{_compared_text(report['gaps_pipeline'])}")
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'marks_score.json')}")
    return 0


# ------------------------------------------------------------------ tasks nine to eleven

def shares(n, sizes):
    """n rows shared out over strata by their size (largest remainders); a stratum that is not
    empty gets one from the largest share while that has more than one."""
    total = sum(sizes.values())
    if not total:
        return {stratum: 0 for stratum in sizes}
    exact = {stratum: n * size / total for stratum, size in sizes.items()}
    take = {stratum: int(share) for stratum, share in exact.items()}
    for stratum in sorted(exact, key=lambda s: (int(exact[s]) - exact[s], str(s)))[:n - sum(take.values())]:
        take[stratum] += 1
    for stratum in sorted(sizes, key=str):
        largest = max(sorted(take, key=str), key=lambda s: take[s])
        if sizes[stratum] and not take[stratum] and take[largest] > 1:
            take[stratum], take[largest] = 1, take[largest] - 1
    return take


def system_quotas(quotas, sizes):
    """Rows per (cell, changed) stratum of one dataset, training and arm of task nine: quotas
    ["both_answer"] where both answer, quotas["one_side"] shared by the one-sided cells by size,
    and the rows of every cell shared by whether the gates change the released model's answer."""
    cells = {cell: sum(size for (c, _), size in sizes.items() if c == cell) for cell in SYSTEM_CELLS}
    per_cell = {"both_answer": quotas["both_answer"],
                **shares(quotas["one_side"], {cell: cells[cell] for cell in SYSTEM_CELLS[1:]})}
    take = {}
    for cell, n in per_cell.items():
        if n:                                   # every stratum of a cell drawn from gets a row
            mine = {stratum: size for stratum, size in sizes.items() if stratum[0] == cell}
            take.update({stratum: max(rows, 1 if mine[stratum] else 0) for stratum, rows in shares(n, mine).items()})
    return take


def system_cell(ours, theirs):
    """The cell of a question by which of the two answers it."""
    return "both_answer" if ours and theirs else "ours_only" if ours else "theirs_only" if theirs else None


def _stratum_name(cell, changed):
    return f"{cell}/{'changed' if changed else 'same'}"


def system_texts(roots, names):
    """name -> {eval id: the answer a reader gets} of the rows built and scored for the complete
    system (from the first of `roots` that has the file), or None when one is missing."""
    found = {}
    for name in names:
        found[name] = {}
        for dataset in MODEL_DATASETS:
            path = posthoc.first_existing(roots, name, MODEL_RUN, f"{dataset}.json")
            if path is None:
                print(f"--trust {' '.join(roots)} 下都没有 {name}/{MODEL_RUN}/{dataset}.json", file=sys.stderr)
                return None
            with open(path, encoding="utf-8") as f:
                found[name].update({item["eval_id"]: item["output"] for item in json.load(f)["data"]})
    return found


def export_system(args):
    """Tasks nine to eleven (see SYSTEM_ROWS) from the rows posthoc.py built (--trust) and step 16's
    records they were built from (run_dir), which must give the same answers: system.csv (task
    nine, the columns of task seven), no_evidence.csv (task eleven, the columns of task three) and
    system_sentences.csv (task ten, MARKS_QUOTA sentences with the mark and as many without per
    dataset, half from each training, the columns of task eight). Answers are shown without the
    mark. A question once over the three sheets, drawn in that order; SYSTEM_SECOND rows of the
    first and the last, spread over their strata, in second/."""
    eval_side = read_eval_side(args.from_dir)
    bases = {name: name.split("+")[0] for name in SYSTEM_ROWS}
    outputs = read_model_outputs(args.run_dir, list(bases.values()))
    texts = system_texts(args.trust, SYSTEM_ROWS + tuple(THEIRS.values()))
    if eval_side is None or outputs is None or texts is None:
        return 1
    avoided = avoided_questions(args.avoid, eval_side)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "annotation_system")
    sheets = {name: os.path.join(out_dir, name) for name in (SYSTEM_SHEET, NO_EVIDENCE_SHEET, SYSTEM_MARKS_SHEET)}
    seconds = {name: os.path.join(out_dir, SECOND, name) for name in SYSTEM_SECOND}
    if not args.force and _refuse_existing(list(sheets.values()) + list(seconds.values())):
        return 1
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")
    cfg = load_config()
    templates = cfg["targets"]
    kept = {}                                   # row -> {id: the sentences verifying keeps, [] for a refusal}
    for name, base in bases.items():
        kept[name] = {}
        for record_id, output in outputs[base].items():
            sentences, counts = posthoc.verify(output)
            if texts[name].get(record_id) != posthoc.verified_text(output, sentences, counts, templates):
                print(f"{name} {record_id}：第 16 步的记录核验出来的回答和 --trust 里的不一样（posthoc 的设置变过？）",
                      file=sys.stderr)
                return 1
            kept[name][record_id] = sentences or []
    refusal = posthoc.refusal_reader(cfg)
    answered = {name: {i: not refusal(text) for i, text in found.items()} for name, found in texts.items()}
    shown = {name: {i: shown_text(text, not answered[name][i], templates) for i, text in found.items()}
             for name, found in texts.items()}
    raw, gated = THEIRS["raw"], THEIRS["gated"]
    changed = {i: " ".join(text.split()) != " ".join(shown[gated].get(i, "").split()) for i, text in shown[raw].items()}
    groups = posthoc.question_groups(args.from_dir)
    used = set()

    def free(record_id):
        """Not avoided and not drawn yet; drawn from now on when free."""
        question = (eval_side[record_id]["dataset"], normalize(eval_side[record_id]["question"]))
        if question[1] in avoided or question in used:
            return False
        used.add(question)
        return True

    chosen = []                                 # (arm shown, dataset, training, (cell, changed), record id)

    def pools_of(dataset, ours, theirs, state):
        """(cell, changed) -> the partial-evidence questions whose answer of the released model the
        gates change (state "changed"), do not change ("same"), or all of them (None)."""
        pools = collections.defaultdict(list)
        for record_id in groups["partial"].get(dataset, []):
            if (record_id in eval_side and record_id in texts[ours] and record_id in changed
                    and state in (None, "changed" if changed[record_id] else "same")):
                cell = system_cell(answered[ours][record_id], answered[theirs][record_id])
                if cell:
                    pools[(cell, changed[record_id])].append(record_id)
        return pools

    def take(arm, dataset, training, pools, quotas, target, rng):
        """quotas[stratum] free questions of every stratum of `pools`, then up to `target` in all
        from the larger strata; how many were drawn."""
        shuffled = {stratum: sorted(pools[stratum]) for stratum in sorted(pools, key=str)}
        for pool in shuffled.values():
            rng.shuffle(pool)
        taken = collections.Counter()
        for filling in (False, True):
            for stratum in sorted(shuffled, key=lambda s: (-len(shuffled[s]) if filling else 0, str(s))):
                for record_id in shuffled[stratum]:
                    room = target - sum(taken.values()) if filling else quotas.get(stratum, 0) - taken[stratum]
                    if room > 0 and free(record_id):
                        chosen.append((arm, dataset, training, stratum, record_id))
                        taken[stratum] += 1
        return sum(taken.values())

    def sizes(pools):
        return {stratum: len(pool) for stratum, pool in pools.items()}

    for arm in THEIRS:
        for dataset in MODEL_DATASETS:
            for training, ours in enumerate(SYSTEM_ROWS):
                rng = random.Random(f"{args.seed}:system:{arm}:{dataset}:{training}")
                want = sum(SYSTEM_QUOTAS[arm].values())
                if arm == "raw":
                    pools = pools_of(dataset, ours, THEIRS["raw"], None)
                    quotas = system_quotas(SYSTEM_QUOTAS["raw"], sizes(pools))
                    want = sum(quotas.values())         # every stratum drawn from gets a row
                    got = take("raw", dataset, training, pools, quotas, want, rng)
                else:
                    pools = pools_of(dataset, ours, THEIRS["gated"], "changed")
                    got = take("gated", dataset, training, pools, system_quotas(SYSTEM_QUOTAS["gated"], sizes(pools)),
                               want, rng)
                    if got < want:      # those ran out: on the others both arms show the same two answers
                        pools = pools_of(dataset, ours, THEIRS["raw"], "same")
                        got += take("raw", dataset, training, pools, shares(want - got, sizes(pools)), want - got, rng)
                if got < want:
                    print(f"  {dataset} {ours} 对 {THEIRS[arm]}：只有 {got} 题可抽，少于 {want} 题", file=sys.stderr)
    strata = {}
    for arm, state in (("raw", None), ("gated", "changed")):
        for dataset in MODEL_DATASETS:
            for training, ours in enumerate(SYSTEM_ROWS):
                drawn = collections.Counter(c[3] for c in chosen if c[:3] == (arm, dataset, training))
                strata.setdefault(arm, {}).setdefault(dataset, {})[str(training)] = {
                    _stratum_name(*stratum): {"population": len(pool), "sample": drawn[stratum]}
                    for stratum, pool in sorted(pools_of(dataset, ours, THEIRS[arm], state).items(), key=str)}
    for dataset in MODEL_DATASETS:
        mine = [c for c in chosen if c[1] == dataset]
        print(f"{dataset}：盲评 {len(mine)} 题；对 TA 原样显示 {sum(c[0] == 'raw' for c in mine)} 题（其中闸门改了 TA 回答的 "
              f"{sum(c[0] == 'raw' and c[3][1] for c in mine)}），对 TA 加闸门显示 {sum(c[0] == 'gated' for c in mine)} 题（都是改了的）；"
              + "、".join(f"{CELL_NAMES.get(cell, cell)} {sum(c[3][0] == cell for c in mine)}" for cell in SYSTEM_CELLS))

    no_evidence, evidence_strata = [], {}      # (dataset, training, record id)
    for dataset in MODEL_DATASETS:
        for training, ours in enumerate(SYSTEM_ROWS):
            pool = sorted(i for i in groups["none"].get(dataset, []) if i in eval_side and answered[ours].get(i))
            random.Random(f"{args.seed}:no_evidence:{dataset}:{training}").shuffle(pool)
            taken = 0
            for record_id in pool:
                if taken < NO_EVIDENCE_QUOTA and free(record_id):
                    no_evidence.append((dataset, training, record_id))
                    taken += 1
            evidence_strata.setdefault(dataset, {})[str(training)] = {"answered": {"population": len(pool), "sample": taken}}
            if taken < NO_EVIDENCE_QUOTA:
                print(f"  {dataset} {ours} 没证据还答：只有 {taken} 题可抽，少于 {NO_EVIDENCE_QUOTA} 题", file=sys.stderr)

    pools = collections.defaultdict(list)       # (dataset, training, marked) -> [(record id, position)]
    for training, ours in enumerate(SYSTEM_ROWS):
        for record_id, sentences in kept[ours].items():
            if record_id in eval_side:
                for position, sentence in enumerate(sentences):
                    pools[(eval_side[record_id]["dataset"], training, sentence["marked"])].append((record_id, position))
    sentences, sentence_strata = [], {}         # (dataset, training, marked, record id, position)
    for dataset in MODEL_DATASETS:
        for marked in (True, False):
            name = "marked" if marked else "unmarked"
            for training in range(len(SYSTEM_ROWS)):
                want = MARKS_QUOTA // len(SYSTEM_ROWS) + (training < MARKS_QUOTA % len(SYSTEM_ROWS))
                pool = sorted(pools[(dataset, training, marked)])
                random.Random(f"{args.seed}:system_sentences:{dataset}:{training}:{marked}").shuffle(pool)
                taken = 0
                for record_id, position in pool:
                    if taken < want and free(record_id):
                        sentences.append((dataset, training, marked, record_id, position))
                        taken += 1
                sentence_strata.setdefault(dataset, {}).setdefault(str(training), {})[name] = {
                    "population": len(pool), "sample": taken}
                if taken < want:
                    print(f"  {dataset} {SYSTEM_ROWS[training]} {'带' if marked else '不带'}标记的句子：只有 {taken} 句可抽，"
                          f"少于 {want} 句", file=sys.stderr)
        print(f"{dataset}：没证据还答 {sum(1 for n in no_evidence if n[0] == dataset)} 题；句子 带标记 "
              f"{sum(1 for s in sentences if s[0] == dataset and s[2])}、不带 {sum(1 for s in sentences if s[0] == dataset and not s[2])}")
    if not chosen and not no_evidence and not sentences:
        print("没有可抽的题和句子。", file=sys.stderr)
        return 1

    width = max(len(eval_side[record_id]["docs"]) for record_id in
                [c[-1] for c in chosen] + [n[-1] for n in no_evidence] + [s[3] for s in sentences])
    doc_columns = [f"文档{n}" for n in range(1, width + 1)]

    def docs_of(record):
        docs = _docs(record)
        return docs + [""] * (width - len(docs))

    def save(name, header, rows, key_name, key):
        if rows:
            _write_sheet(sheets[name], header, rows)
            with open(os.path.join(out_dir, key_name), "w", encoding="utf-8") as f:
                for entry in key:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"{len(rows)} 行 -> {sheets[name]}")

    random.Random(f"{args.seed}:system:rows").shuffle(chosen)          # the order hints at nothing
    firsts = [SYSTEM_SIDES[n % 2] for n in range(len(chosen))]          # each side is A in half the rows
    random.Random(f"{args.seed}:system:sides").shuffle(firsts)
    again = spread([(dataset, f"{arm}/{stratum[0]}", record_id) for arm, dataset, _, stratum, record_id in chosen],
                   SYSTEM_SECOND[SYSTEM_SHEET])
    header = (["编号", "问题", ANSWERABLE, DOCS, A_UNSUPPORTED, A_ON_TOPIC, B_UNSUPPORTED, B_ON_TOPIC, BETTER, NOTE]
              + doc_columns + ["回答A", "回答B"])
    rows, second_rows, key = [], [], []
    for index, ((arm, dataset, training, (cell, flag), record_id), first) in enumerate(zip(chosen, firsts), 1):
        record = eval_side[record_id]
        answers = {side: {"row": name, "answered": answered[name][record_id], "shown": shown[name][record_id],
                          "output": texts[name][record_id]}
                   for side, name in (("ours", SYSTEM_ROWS[training]), ("theirs", THEIRS[arm]))}
        other = SYSTEM_SIDES[0] if first == SYSTEM_SIDES[1] else SYSTEM_SIDES[1]
        row_id = f"sy-{index:03d}"
        rows.append([row_id, record["question"]] + [""] * 8 + docs_of(record)
                    + [answers[first]["shown"], answers[other]["shown"]])
        if record_id in again:
            second_rows.append(rows[-1])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"], "arm": arm,
                    "training": training, "stratum": cell, "changed": flag, "a": first, "second": record_id in again,
                    "eval_behaviour": record["coverage"]["behaviour"], **answers})
    save(SYSTEM_SHEET, header, rows, SYSTEM_KEY, key)
    if second_rows:
        _write_sheet(seconds[SYSTEM_SHEET], header, second_rows)
        print(f"第二人重标：{len(second_rows)} 道题 -> {seconds[SYSTEM_SHEET]}")

    random.Random(f"{args.seed}:no_evidence:rows").shuffle(no_evidence)
    rows, key = [], []
    for index, (dataset, training, record_id) in enumerate(no_evidence, 1):
        record, name = eval_side[record_id], SYSTEM_ROWS[training]
        row_id = f"ne-{index:03d}"
        rows.append([row_id, record["question"], "", "", "", "", ""] + docs_of(record) + [shown[name][record_id]])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                    "training": training, "run": name, "shown": shown[name][record_id], "output": texts[name][record_id],
                    "eval_behaviour": record["coverage"]["behaviour"]})
    save(NO_EVIDENCE_SHEET, ["编号", "问题", ANSWERABLE, DOCS, UNSUPPORTED, ON_TOPIC, NOTE] + doc_columns + [ANSWER],
         rows, NO_EVIDENCE_KEY, key)

    random.Random(f"{args.seed}:system_sentences:rows").shuffle(sentences)
    again = spread([(dataset, "marked" if marked else "unmarked", record_id)
                    for dataset, _, marked, record_id, _ in sentences], SYSTEM_SECOND[SYSTEM_MARKS_SHEET])
    header = ["编号", "问题", SENTENCE, SUPPORTED, DOCS, NOTE] + doc_columns + [IN_ANSWER]
    rows, second_rows, key = [], [], []
    for index, (dataset, training, marked, record_id, position) in enumerate(sentences, 1):
        record, name = eval_side[record_id], SYSTEM_ROWS[training]
        sentence = kept[name][record_id][position]
        written = {s["text"] for s in outputs[bases[name]][record_id]["sentences"]}
        row_id = f"ss-{index:03d}"
        rows.append([row_id, record["question"], sentence["text"], "", "", ""] + docs_of(record) + [shown[name][record_id]])
        if record_id in again:
            second_rows.append(rows[-1])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"],
                    "training": training, "run": name, "position": position, "marked": marked,
                    "sentence": sentence["text"], "citations": sentence["citations"],
                    "as_written": sentence["text"] in written, "second": record_id in again,
                    "output": texts[name][record_id]})
    save(SYSTEM_MARKS_SHEET, header, rows, SYSTEM_MARKS_KEY, key)
    if second_rows:
        _write_sheet(seconds[SYSTEM_MARKS_SHEET], header, second_rows)
        print(f"第二人重标：{len(second_rows)} 句 -> {seconds[SYSTEM_MARKS_SHEET]}")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, SYSTEM_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"run_dir": args.run_dir, "from": args.from_dir, "trust": args.trust, "run": MODEL_RUN,
                   "rows": SYSTEM_ROWS, "theirs": THEIRS, "seed": args.seed, "avoid": args.avoid or [],
                   "system": strata, "no_evidence": evidence_strata, "sentences": sentence_strata},
                  f, indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {SYSTEM_KEY}、{NO_EVIDENCE_KEY}、{SYSTEM_MARKS_KEY}（里面写着哪个回答是谁的、哪些句子带了标记）。")
    return 0


def against_line(interval, line):
    """A share's 95% interval against the line it should reach: "above" when its low end does,
    "below" when its high end does not, else "across"."""
    if not interval:
        return None
    low, high = interval
    return "above" if low >= line else "below" if high < line else "across"


def within_band(interval, low_line, high_line):
    """A share's 95% interval against the band [low_line, high_line): "inside" when all of it lies
    there, "outside" when none of it does, else "across"."""
    if not interval:
        return None
    low, high = interval
    return ("inside" if low >= low_line and high < high_line else
            "outside" if high < low_line or low >= high_line else "across")


def system_figures(rows, weight):
    """answer_figures of task nine's rows ([(entry, by_side plus the annotator's answerability)]),
    ours against theirs; the preference for ours (ours better minus theirs better); per side the
    share of the questions it answers that the documents cannot answer."""
    figures = answer_figures(rows, weight, SYSTEM_SIDES)
    if figures["better_ours"] is not None:
        figures["preference_ours_minus_theirs"] = figures["better_ours"] - figures["better_theirs"]
    for side in SYSTEM_SIDES:
        figures[f"{side}_answers_unanswerable"] = _weighted_share(
            [(e, j["answerable"] == "no") for e, j in rows if e[side]["answered"] and j["answerable"]], weight)
    return figures


def _system_stratum(entry):
    return entry["dataset"], str(entry["training"]), _stratum_name(entry["stratum"], entry["changed"])


def folded_weights(rows, population, stratum):
    """stratum_weights for strata (dataset, training, name), a stratum without annotated rows folded
    into the same one of the other training (the two are judged together); (the weights, the size
    of the strata neither training has a row in, which are left out)."""
    drawn = collections.Counter(stratum(entry) for entry, _ in rows)
    trainings = {training for _, training, _ in population}
    sizes, left_out = collections.Counter(), 0
    for (dataset, training, name), size in population.items():
        here = next((s for s in [(dataset, training, name)] + [(dataset, t, name) for t in sorted(trainings - {training})]
                     if drawn[s]), None)
        if here:
            sizes[here] += size
        else:
            left_out += size
    return {entry["row"]: sizes[stratum(entry)] / drawn[stratum(entry)] for entry, _ in rows}, left_out


def _population(strata):
    """(dataset, training, name) -> size, of a {dataset: {training: {name: {"population"}}}} sampling."""
    return {(dataset, training, name): figures["population"] for dataset, trainings in strata.items()
            for training, names in trainings.items() for name, figures in names.items()}


SYSTEM_SCOPES = {"prose": "长答案三集的平均（判定用）", "qampari": "QAMPARI（单独判）",
                 "mean": "四个评测集的平均（任务七、八的写法，只报告）"}
ARM_NAMES = {"raw": "对 TA 公开原样（11-02 定的主线）", "gated": "对 TA 公开加闸门（相同核验，11-03 加）"}
UNSUPPORTED_NAMES = {"holds": "更多（区间在 0 以上）", "open": "没有可靠差别", "reversed": "更少（区间在 0 以下）"}


def compare_agreement(key, humans, path, sides):
    """How the second annotator of a sheet with two answers a row (at `path`) agrees with the first."""
    others, _ = read_compare_annotations(path)
    both = [(key[row], humans[row], other) for row, other in others.items() if row in key and row in humans]
    judged = [(by_side(entry, a, sides), by_side(entry, b, sides)) for entry, a, b in both]
    return {"answerable": agreement([(a["answerable"], b["answerable"]) for _, a, b in both]),
            "unsupported": agreement([(a[side]["unsupported"], b[side]["unsupported"]) for a, b in judged
                                      for side in sides]),
            "better": agreement([(a["better"], b["better"]) for a, b in judged])}


def sentence_agreement(rows, path):
    """How the second annotator of a sentence sheet (at `path`) agrees with the first ([(entry, annotation)])."""
    others, _ = read_sentence_annotations(path)
    first = {entry["row"]: human for entry, human in rows}
    both = [(first[row]["supported"], other["supported"]) for row, other in others.items() if row in first]
    return {"supported": agreement(both),
            "wholly_or_not": agreement([(a == "yes", b == "yes") for a, b in both if a and b])}


def score_system_answers(sheet_dir, sampling, unknown):
    """Task nine, per arm: system_figures per dataset, for the prose sets and over all four, every
    stratum weighted by its size, and per scope the verdicts fixed before the annotation: people
    prefer ours (the preference's interval above 0) and our answers do not say what the documents
    do not more often (that difference's interval not above 0). Against the gated model, its arm's
    rows stand for the questions whose answer the gates change, the raw arm's for the others."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, SYSTEM_KEY))}
    humans, found = read_compare_annotations(os.path.join(sheet_dir, SYSTEM_SHEET))
    unknown.update(found)
    rows = []
    for row, human in humans.items():
        if row in key:
            judged = {**by_side(key[row], human, SYSTEM_SIDES), "answerable": human["answerable"]}
            if judged["better"] or judged["answerable"] or any(judged[s]["unsupported"] is not None for s in SYSTEM_SIDES):
                rows.append((key[row], judged))
    if not rows:
        return None
    raw = _population(sampling["system"]["raw"])
    comparisons = {"raw": ([r for r in rows if r[0]["arm"] == "raw"], raw),
                   "gated": ([r for r in rows if r[0]["arm"] == "gated" or not r[0]["changed"]],
                             {**{s: n for s, n in raw.items() if s[2].endswith("/same")},
                              **_population(sampling["system"]["gated"])})}
    part = {}
    for arm, (mine, population) in comparisons.items():
        if not mine:
            continue
        weight, left_out = folded_weights(mine, population, _system_stratum)
        figures = summary_with_intervals(mine, weight, system_figures, _system_stratum, summary=scope_summary)
        figures["left_out"] = left_out
        figures["verdicts"] = {}
        for scope in SYSTEM_SCOPES:
            if scope in figures:
                intervals = figures[scope]["intervals"]
                preference = verdict(intervals.get("preference_ours_minus_theirs"))
                unsupported = verdict(intervals.get("unsupported_ours_minus_theirs"))
                figures["verdicts"][scope] = {"preference": preference, "unsupported": unsupported,
                                              "passed": preference == "holds" and unsupported in ("open", "reversed")}
        part[arm] = figures
    second = os.path.join(sheet_dir, SECOND, SYSTEM_SHEET)
    if os.path.exists(second):
        part["inter_annotator"] = compare_agreement(key, humans, second, SYSTEM_SIDES)
    return part


def system_mark_figures(rows, weight):
    """mark_figures, and the share of the sentences with the mark and without it the documents
    wholly support."""
    figures = mark_figures(rows, weight)
    for name in ("marked", "unmarked"):
        value = figures[f"{name}_not_supported"]
        figures[f"{name}_supported"] = None if value is None else 1 - value
    return figures


def score_system_sentences(sheet_dir, sampling, unknown):
    """Task ten: system_mark_figures per dataset, for the prose sets and over all four, and per
    scope the verdicts of Proposition 1, by the 95% interval: the sentences without the mark wholly
    supported at least ALPHA of the time, those with it within [BETA, ALPHA); and task eight's,
    which is reported beside them: the mark tells (more of the marked not wholly supported)."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, SYSTEM_MARKS_KEY))}
    humans, found = read_sentence_annotations(os.path.join(sheet_dir, SYSTEM_MARKS_SHEET))
    unknown.update(found)
    rows = [(key[row], human) for row, human in humans.items() if row in key and human["supported"]]
    if not rows:
        return None
    def stratum(entry):
        return entry["dataset"], str(entry["training"]), "marked" if entry["marked"] else "unmarked"
    weight, left_out = folded_weights(rows, _population(sampling["sentences"]), stratum)
    part = summary_with_intervals(rows, weight, system_mark_figures, stratum, summary=scope_summary)
    part["left_out"] = left_out
    part["verdicts"] = {}
    for scope in SYSTEM_SCOPES:
        if scope in part:
            intervals = part[scope]["intervals"]
            unmarked = against_line(intervals.get("unmarked_supported"), ALPHA)
            marked = within_band(intervals.get("marked_supported"), BETA, ALPHA)
            part["verdicts"][scope] = {"unmarked": unmarked, "marked": marked,
                                       "informative": verdict(intervals.get("not_supported_marked_minus_unmarked")),
                                       "passed": unmarked == "above" and marked == "inside"}
    second = os.path.join(sheet_dir, SECOND, SYSTEM_MARKS_SHEET)
    if os.path.exists(second):
        part["inter_annotator"] = sentence_agreement(rows, second)
    return part


def _answer_holds(human):
    return None if human["unsupported"] is None or human["on_topic"] is None else not human["unsupported"] and human["on_topic"]


def no_evidence_figures(rows, weight):
    """Over [(entry, annotation)] of no_evidence.csv: the share of the questions the documents
    answer at least in part; of the answers that say nothing the documents do not and answer the
    question; of those that say something the documents do not, and of those off the question."""
    def share(test):
        return _weighted_share([(e, test(h)) for e, h in rows], weight)
    return {"answerable": share(lambda h: None if h["answerable"] is None else h["answerable"] != "no"),
            "answer_holds": share(_answer_holds),
            "unsupported": share(lambda h: h["unsupported"]),
            "off_topic": share(lambda h: None if h["on_topic"] is None else not h["on_topic"])}


def score_no_evidence(sheet_dir, sampling, unknown):
    """Task eleven: no_evidence_figures per dataset and over all four pooled by the answers of each
    training, with the verdict by the interval of the pooled shares: both the documents answer and
    the answer holds at least BREAK_EVEN of the time. With a second annotator's sheet (second/, added
    on 11-04 after the first one's results: 18 of the 40 were borderline), the same line judges
    each annotator's labels, how the two agree is reported, and the finding is written as passed
    only when it passes for both (user, 11-04)."""
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, NO_EVIDENCE_KEY))}

    def stratum(entry):
        return entry["dataset"], str(entry["training"]), "answered"

    def scored(path):
        humans, found = read_record_annotations(path)
        unknown.update(found)
        rows = [(key[row], human) for row, human in humans.items() if row in key
                and (human["answerable"] or human["unsupported"] is not None or human["on_topic"] is not None)]
        if not rows:
            return None, humans
        weight, left_out = folded_weights(rows, _population(sampling["no_evidence"]), stratum)
        part = summary_with_intervals(rows, weight, no_evidence_figures, stratum, summary=scope_summary)
        part["left_out"] = left_out
        if "pooled" in part:
            answerable = against_line(part["pooled"]["intervals"].get("answerable"), BREAK_EVEN)
            holds = against_line(part["pooled"]["intervals"].get("answer_holds"), BREAK_EVEN)
            part["verdict"] = {"answerable": answerable, "answer_holds": holds,
                               "passed": answerable == "above" and holds == "above"}
        return part, humans

    part, first = scored(os.path.join(sheet_dir, NO_EVIDENCE_SHEET))
    second_path = os.path.join(sheet_dir, SECOND, NO_EVIDENCE_SHEET)
    if part is None or not os.path.exists(second_path):
        return part
    other, second = scored(second_path)
    if other is None:
        return part
    both = [row for row in second if row in first and row in key]
    part["second"] = other
    part["inter_annotator"] = {
        "answerable": agreement([(first[r]["answerable"], second[r]["answerable"]) for r in both]),
        "answerable_or_not": agreement([(None if first[r]["answerable"] is None else first[r]["answerable"] != "no",
                                         None if second[r]["answerable"] is None else second[r]["answerable"] != "no") for r in both]),
        "unsupported": agreement([(first[r]["unsupported"], second[r]["unsupported"]) for r in both]),
        "answer_holds": agreement([(_answer_holds(first[r]), _answer_holds(second[r])) for r in both])}
    passed = [p.get("verdict", {}).get("passed") for p in (part, other)]
    part["write"] = "过" if all(passed) else "只在一位标注者下过" if any(passed) else "不过"
    return part


def _parts(report):
    return [d for d in MODEL_DATASETS if d in report] + [p for p in ("prose", "mean", "pooled") if p in report]


def score_system(sheet_dir):
    """Tasks nine to eleven: the sheets of the directory that are there, scored by the lines
    written before the annotation (plan, 11-02 and 11-03) -> system_score.json."""
    with open(os.path.join(sheet_dir, SYSTEM_SAMPLING), encoding="utf-8") as f:
        sampling = json.load(f)
    report, unknown = {}, collections.Counter()
    for name, sheet, scorer in (("system", SYSTEM_SHEET, score_system_answers),
                                ("sentences", SYSTEM_MARKS_SHEET, score_system_sentences),
                                ("no_evidence", NO_EVIDENCE_SHEET, score_no_evidence)):
        if os.path.exists(os.path.join(sheet_dir, sheet)):
            part = scorer(sheet_dir, sampling, unknown)
            if part:
                report[name] = part
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)),
              file=sys.stderr)
    if not report:
        print("还没有填写任何一列。", file=sys.stderr)
        return 1
    with open(os.path.join(sheet_dir, "system_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    def title(part):
        return SYSTEM_SCOPES.get(part, {"pooled": "合在一起，按全量加权（只报告）"}.get(part, part))

    for arm in ("raw", "gated"):
        part = report.get("system", {}).get(arm)
        if not part:
            continue
        print(f"\n===== 任务九 {ARM_NAMES[arm]}：各格按全量题数加权 =====")
        for name in _parts(part):
            figures = part[name]
            print(f"  {title(name)}（{figures['n']} 题）：更好 我们 {_share_text(figures, 'better_ours')}、对方 "
                  f"{_share_text(figures, 'better_theirs')}、差不多 {_share_text(figures, 'better_tie')}，我们减对方 "
                  f"{_gap_text(figures, 'preference_ours_minus_theirs')}；作答里含无据内容 我们 "
                  f"{_share_text(figures, 'ours_unsupported')}、对方 {_share_text(figures, 'theirs_unsupported')}，我们减对方 "
                  f"{_gap_text(figures, 'unsupported_ours_minus_theirs')}；不切题 我们 {_share_text(figures, 'ours_off_topic')}、"
                  f"对方 {_share_text(figures, 'theirs_off_topic')}")
        for scope, value in part["verdicts"].items():
            print(f"  判定·{SYSTEM_SCOPES[scope]}：人工更偏好我们 {VERDICT_NAMES.get(value['preference'], '—')}；"
                  f"我们含无据内容的回答 {UNSUPPORTED_NAMES.get(value['unsupported'], '—')} → {'过' if value['passed'] else '不过'}")
        if part["left_out"]:
            print(f"  有 {part['left_out']} 道题所在的层两次训练都没有标注，没算进去")
    if report.get("system", {}).get("inter_annotator"):
        names = {"answerable": "文档能否回答", "unsupported": "有无无据内容", "better": "哪个更好"}
        print("  两位标注者：" + "；".join(f"{names[field]}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 条）"
                                     for field, value in report["system"]["inter_annotator"].items() if value))
    part = report.get("sentences")
    if part:
        print("\n===== 任务十：闸门留下的句子，文档完全支持（判“有”）的比例：各层按全量句数加权 =====")
        for name in _parts(part):
            figures = part[name]
            print(f"  {title(name)}（{figures['n']} 句）：不带标记 {_share_text(figures, 'unmarked_supported')}，带标记 "
                  f"{_share_text(figures, 'marked_supported')}；不完全有依据，带标记的高 "
                  f"{_gap_text(figures, 'not_supported_marked_minus_unmarked')}")
        for scope, value in part["verdicts"].items():
            print(f"  判定·{SYSTEM_SCOPES[scope]}：不带标记的 ≥ {ALPHA:.0%} {LINE_NAMES.get(value['unmarked'], '—')}；"
                  f"带标记的在 [{BETA:.0%}, {ALPHA:.0%}) 里 {LINE_NAMES.get(value['marked'], '—')} → "
                  f"{'过' if value['passed'] else '不过'}；标记有信息量（任务八的判法）{VERDICT_NAMES.get(value['informative'], '—')}")
        if part["left_out"]:
            print(f"  有 {part['left_out']} 句所在的层两次训练都没有标注，没算进去")
        if part.get("inter_annotator"):
            print("  两位标注者：" + "；".join(
                f"{name}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 句）"
                for name, value in (("有 / 部分 / 没有", part["inter_annotator"]["supported"]),
                                    ("是否完全有依据", part["inter_annotator"]["wholly_or_not"])) if value))
    part = report.get("no_evidence")
    if part:
        print("\n===== 任务十一：两种口径都判没证据、系统仍作答的题：各层按全量作答数加权 =====")
        for name in _parts(part):
            figures = part[name]
            label = {"prose": "长答案三集的平均（只描述）", "mean": "四个评测集的平均（只描述）",
                     "pooled": "合在一起（判定用）"}.get(name, name)
            print(f"  {label}（{figures['n']} 题）：文档能答（能或部分）{_share_text(figures, 'answerable')}；回答没有无据内容"
                  f"且切题 {_share_text(figures, 'answer_holds')}；含无据内容 {_share_text(figures, 'unsupported')}，不切题 "
                  f"{_share_text(figures, 'off_topic')}")
        for who, mine in (("", part), ("第二位标注者：", part.get("second"))):
            if mine and mine.get("verdict"):
                if who:
                    figures = mine["pooled"]
                    print(f"  {who}合在一起（{figures['n']} 题）：文档能答 {_share_text(figures, 'answerable')}；回答没有无据内容且切题 "
                          f"{_share_text(figures, 'answer_holds')}")
                value = mine["verdict"]
                print(f"  {who}判定（合在一起，区间对 {BREAK_EVEN:.0%}，两条都要过）：文档能答 {LINE_NAMES.get(value['answerable'], '—')}；"
                      f"回答本身 {LINE_NAMES.get(value['answer_holds'], '—')} → {'过' if value['passed'] else '不过'}")
        if part.get("inter_annotator"):
            names = {"answerable": "文档能否回答（能 / 部分 / 不能）", "answerable_or_not": "文档能不能答（能或部分 / 不能）",
                     "unsupported": "有无无据内容", "answer_holds": "回答是否站得住"}
            print("  两位标注者：" + "；".join(f"{names[field]}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 条）"
                                         for field, value in part["inter_annotator"].items() if value))
            print(f"  写法（11-04 定：两人各判，都过才写过）：{part['write']}")
        if part["left_out"]:
            print(f"  有 {part['left_out']} 道题所在的层两次训练都没有标注，没算进去")
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'system_score.json')}")
    return 0



# ------------------------------------------------------------------ task twelve: the answer gate at inference

RELEVANCE_SHEET, RELEVANCE_KEY, RELEVANCE_SAMPLING = "relevance.csv", "relevance_key.jsonl", "relevance_sampling.json"
RELEVANCE_ROWS = ("dpo-evidence", "dpo-evidence-seed43")       # the generators, each answer through the gate both ways
RELEVANCE_VERSIONS = {"deleted": "+gated", "kept": "+gated-bg"}   # off-topic supported sentences deleted / kept
RELEVANCE_SIDES = ("deleted", "kept")
RELEVANCE_DATASETS = ("asqa", "eli5", "expertqa")              # QAMPARI: 13 answers differ, and an off-topic item is another matter
RELEVANCE_QUOTA = 40                                            # pairs per dataset, half from each training (ELI5 has fewer)
RELEVANCE_SECOND = 30                                           # pairs the second annotator labels again
A_IRRELEVANT, B_IRRELEVANT = "回答A有无与问题无关的句子(有/没有)", "回答B有无与问题无关的句子(有/没有)"
_CITATION_RUN = re.compile(r"\s*(?:\[\d+(?:\s*,\s*\d+)*\])+")
RELEVANCE_WRITE = {    # (a) deleted right, (b) preferred -> what the paper may say (plan 11-19, written before the annotation)
    ("holds", "holds"): "推理时回答关有用：它删去的确实是不切题的内容，读者也更偏好删后的回答",
    ("holds", "open"): "删得对，但读者没有更偏好删后的回答",
    ("holds", "reversed"): "删得对，但读者反而更偏好留着的",
}


def export_relevance(args):
    """Task twelve (plan 11-19): the same answer of the DPO models through the gate as it runs (off-topic supported
    sentences deleted, +gated) and with them kept (+gated-bg), side by side and blind, on every evaluation question of
    RELEVANCE_DATASETS where the two read differently (shown_text, and no citation numbers), the questions of earlier
    tasks left out (--avoid). RELEVANCE_QUOTA pairs a dataset, half from each training (the other fills what one lacks),
    a question once; no documents. The annotator says which answer is better and whether each has a sentence that does
    not bear on the question; RELEVANCE_SECOND rows, spread over the datasets, in second/."""
    eval_side = read_eval_side(args.from_dir)
    names = [row + suffix for row in RELEVANCE_ROWS for suffix in RELEVANCE_VERSIONS.values()]
    texts = system_texts(args.trust, names)
    if eval_side is None or texts is None:
        return 1
    avoided = avoided_questions(args.avoid, eval_side)
    if avoided is None:
        return 1
    out_dir = args.out_dir or os.path.join("annotation", "relevance_check")
    sheet, second = os.path.join(out_dir, RELEVANCE_SHEET), os.path.join(out_dir, SECOND, RELEVANCE_SHEET)
    if not args.force and _refuse_existing([sheet, second]):
        return 1
    if avoided:
        print(f"避开 {len(avoided)} 个问题（--avoid）")
    cfg = load_config()
    templates, refusal = cfg["targets"], posthoc.refusal_reader(cfg)

    def shown(name, record_id):
        """shown_text without the citation numbers: no documents are shown, and the version that keeps more
        sentences would carry more of them."""
        text = texts[name][record_id]
        return " ".join(_CITATION_RUN.sub("", shown_text(text, refusal(text), templates)).split())

    groups = posthoc.question_groups(args.from_dir)
    partial = {record_id for ids in groups["partial"].values() for record_id in ids}
    pools = collections.defaultdict(list)       # (dataset, training) -> the answers whose two versions read differently
    for training, row in enumerate(RELEVANCE_ROWS):
        deleted, kept = (row + RELEVANCE_VERSIONS[side] for side in RELEVANCE_SIDES)
        for record_id in sorted(texts[deleted]):
            record = eval_side.get(record_id)
            if (record is None or record["dataset"] not in RELEVANCE_DATASETS or record_id not in texts[kept]
                    or normalize(record["question"]) in avoided):
                continue
            if " ".join(shown(deleted, record_id).split()) != " ".join(shown(kept, record_id).split()):
                pools[(record["dataset"], training)].append(record_id)
    used, chosen = set(), []                    # (dataset, training, record id)
    for dataset in RELEVANCE_DATASETS:
        trainings = range(len(RELEVANCE_ROWS))
        want = {t: RELEVANCE_QUOTA // len(RELEVANCE_ROWS) + (t < RELEVANCE_QUOTA % len(RELEVANCE_ROWS)) for t in trainings}
        lists = {}
        for t in trainings:
            lists[t] = list(pools[(dataset, t)])
            random.Random(f"{args.seed}:relevance:{dataset}:{t}").shuffle(lists[t])
        taken = collections.Counter()
        for filling in (False, True):           # each training its half first, then the other fills what one lacks
            for t in trainings:
                for record_id in lists[t]:
                    room = RELEVANCE_QUOTA - sum(taken.values()) if filling else want[t] - taken[t]
                    if room <= 0:
                        break
                    question = normalize(eval_side[record_id]["question"])
                    if question not in used:
                        used.add(question)
                        chosen.append((dataset, t, record_id))
                        taken[t] += 1
        print(f"{dataset}：两版不同的回答 " + "、".join(f"{RELEVANCE_ROWS[t]} {len(pools[(dataset, t)])}" for t in trainings)
              + f"；抽 {sum(taken.values())} 对（" + "、".join(f"{RELEVANCE_ROWS[t]} {taken[t]}" for t in trainings) + "）")
        if sum(taken.values()) < RELEVANCE_QUOTA:
            print(f"  {dataset}：只有 {sum(taken.values())} 对可抽，少于 {RELEVANCE_QUOTA} 对", file=sys.stderr)
    if not chosen:
        print("没有两版不同的回答可抽。", file=sys.stderr)
        return 1
    random.Random(f"{args.seed}:relevance:rows").shuffle(chosen)
    firsts = [RELEVANCE_SIDES[n % 2] for n in range(len(chosen))]       # each version is A in half the rows
    random.Random(f"{args.seed}:relevance:sides").shuffle(firsts)
    again = spread([(dataset, "relevance", record_id) for dataset, _, record_id in chosen], RELEVANCE_SECOND)
    header = ["编号", "问题", BETTER, A_IRRELEVANT, B_IRRELEVANT, NOTE, "回答A", "回答B"]
    rows, second_rows, key = [], [], []
    for index, ((dataset, training, record_id), first) in enumerate(zip(chosen, firsts), 1):
        record = eval_side[record_id]
        answers = {side: {"row": RELEVANCE_ROWS[training] + RELEVANCE_VERSIONS[side],
                          "output": texts[RELEVANCE_ROWS[training] + RELEVANCE_VERSIONS[side]][record_id],
                          "shown": shown(RELEVANCE_ROWS[training] + RELEVANCE_VERSIONS[side], record_id)}
                   for side in RELEVANCE_SIDES}
        other = RELEVANCE_SIDES[1] if first == RELEVANCE_SIDES[0] else RELEVANCE_SIDES[0]
        row_id = f"rv-{index:03d}"
        rows.append([row_id, record["question"], "", "", "", "", answers[first]["shown"], answers[other]["shown"]])
        if record_id in again:
            second_rows.append(rows[-1])
        key.append({"row": row_id, "dataset": dataset, "id": record_id, "question": record["question"], "training": training,
                    "run": RELEVANCE_ROWS[training], "a": first, "second": record_id in again, "partial": record_id in partial,
                    **answers})
    _write_sheet(sheet, header, rows)
    print(f"{len(rows)} 对 -> {sheet}")
    with open(os.path.join(out_dir, RELEVANCE_KEY), "w", encoding="utf-8") as f:
        for entry in key:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if second_rows:
        _write_sheet(second, header, second_rows)
        print(f"第二人重标：{len(second_rows)} 对 -> {second}")
    strata = {dataset: {str(t): {"differ": {"population": len(pools[(dataset, t)]),
                                            "sample": sum(1 for c in chosen if c[:2] == (dataset, t))}}
                        for t in range(len(RELEVANCE_ROWS))} for dataset in RELEVANCE_DATASETS}
    with open(os.path.join(out_dir, RELEVANCE_SAMPLING), "w", encoding="utf-8") as f:
        json.dump({"from": args.from_dir, "trust": args.trust, "run": MODEL_RUN, "rows": RELEVANCE_ROWS,
                   "versions": RELEVANCE_VERSIONS, "seed": args.seed, "avoid": args.avoid or [], "strata": strata,
                   "partial_in_sample": sum(1 for entry in key if entry["partial"])}, f, indent=2, ensure_ascii=False)
    print(f"标注时不要打开 {RELEVANCE_KEY}（里面写着哪个回答删了句子）。")
    return 0


def read_relevance_annotations(path):
    """row id -> {"better": A / B / tie, "A", "B": whether that answer has a sentence off the question}; values left
    empty or written in a form we do not know are None."""
    found, unknown = {}, collections.Counter()
    for row in _read_sheet(path):
        better, first, other = (_column(row, name) for name in (BETTER, A_IRRELEVANT, B_IRRELEVANT))
        for value, known in ((better.lower(), BETTER_VALUES), (first, HAS_VALUES), (other, HAS_VALUES)):
            if value and value not in known:
                unknown[value] += 1
        found[_column(row, "编号").lstrip("'")] = {"better": BETTER_VALUES.get(better.lower()),
                                                   "A": HAS_VALUES.get(first), "B": HAS_VALUES.get(other)}
    return found, unknown


def relevance_judged(entry, human):
    """A row's annotation by version: {"deleted" / "kept": off-topic sentence or not, "better": a version or tie}."""
    other = RELEVANCE_SIDES[1] if entry["a"] == RELEVANCE_SIDES[0] else RELEVANCE_SIDES[0]
    return {entry["a"]: human["A"], other: human["B"], "better": {"A": entry["a"], "B": other, "tie": "tie"}.get(human["better"])}


def relevance_figures(rows, weight):
    """Weighted shares over [(entry, relevance_judged)]: answers with a sentence off the question, per version, and
    (a) kept minus deleted; which version is better, and (b) the preference for the deleted one."""
    figures = {f"{side}_irrelevant": _weighted_share([(e, judged[side]) for e, judged in rows], weight)
               for side in RELEVANCE_SIDES}
    if figures["deleted_irrelevant"] is not None and figures["kept_irrelevant"] is not None:
        figures["irrelevant_kept_minus_deleted"] = figures["kept_irrelevant"] - figures["deleted_irrelevant"]
    for choice in RELEVANCE_SIDES + ("tie",):
        figures[f"better_{choice}"] = _weighted_share(
            [(e, None if judged["better"] is None else judged["better"] == choice) for e, judged in rows], weight)
    if figures["better_deleted"] is not None:
        figures["preference_deleted_minus_kept"] = figures["better_deleted"] - figures["better_kept"]
    return figures


def _relevance_stratum(entry):
    return entry["dataset"], str(entry["training"]), "differ"


def relevance_write(deleted_right, preferred):
    """What the paper may say, by the lines written before the annotation (plan 11-19)."""
    if deleted_right != "holds":
        return "人看来，删去的内容并不比留下的更不切题"
    return RELEVANCE_WRITE.get((deleted_right, preferred), "—")


def score_relevance(sheet_dir):
    """Task twelve, by the lines written before the annotation (plan 11-19), on the mean of the prose sets (each
    stratum, dataset x training, weighted by its size): (a) the kept version has an off-topic sentence more often (the
    interval of kept minus deleted above 0); (b) people prefer the deleted one (its preference's interval above 0).
    Shown: every dataset, the partial-evidence questions, each training, the second annotator's agreement."""
    with open(os.path.join(sheet_dir, RELEVANCE_SAMPLING), encoding="utf-8") as f:
        sampling = json.load(f)
    key = {entry["row"]: entry for entry in _jsonl(os.path.join(sheet_dir, RELEVANCE_KEY))}
    humans, unknown = read_relevance_annotations(os.path.join(sheet_dir, RELEVANCE_SHEET))
    rows = [(key[row], relevance_judged(key[row], human)) for row, human in humans.items()
            if row in key and (human["better"] or human["A"] is not None or human["B"] is not None)]
    if unknown:
        print("看不懂的填写（已忽略）：" + "，".join(f"{v!r}×{n}" for v, n in unknown.most_common(8)), file=sys.stderr)
    if not rows:
        print("还没有填写任何一列。", file=sys.stderr)
        return 1
    population = _population(sampling["strata"])
    weight, left_out = folded_weights(rows, population, _relevance_stratum)
    report = {"all": summary_with_intervals(rows, weight, relevance_figures, _relevance_stratum, summary=scope_summary),
              "left_out": left_out}
    prose = report["all"].get("prose")
    if prose:
        deleted_right = verdict(prose["intervals"].get("irrelevant_kept_minus_deleted"))
        preferred = verdict(prose["intervals"].get("preference_deleted_minus_kept"))
        report["verdict"] = {"deleted_right": deleted_right, "preferred": preferred,
                             "write": relevance_write(deleted_right, preferred)}
    mine = [row for row in rows if row[0]["partial"]]
    if mine:
        report["partial"] = summary_with_intervals(mine, weight, relevance_figures, _relevance_stratum, summary=scope_summary)
    report["trainings"] = {RELEVANCE_ROWS[t]: summary_with_intervals([r for r in rows if r[0]["training"] == t], weight,
                                                                     relevance_figures, _relevance_stratum, summary=scope_summary)
                           for t in range(len(RELEVANCE_ROWS)) if any(r[0]["training"] == t for r in rows)}
    second = os.path.join(sheet_dir, SECOND, RELEVANCE_SHEET)
    if os.path.exists(second):
        others, _ = read_relevance_annotations(second)
        both = [(relevance_judged(key[row], humans[row]), relevance_judged(key[row], other))
                for row, other in others.items() if row in key and row in humans]
        report["inter_annotator"] = {"better": agreement([(a["better"], b["better"]) for a, b in both]),
                                     "irrelevant": agreement([(a[side], b[side]) for a, b in both for side in RELEVANCE_SIDES])}
    with open(os.path.join(sheet_dir, "relevance_score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    titles = {"prose": "长答案三集的平均（判定用）"}
    for name, part in (("全部两版不同的题", report["all"]), ("其中的部分证据题（只报）", report.get("partial") or {})):
        if not part:
            continue
        print(f"\n===== 任务十二 {name}：各层按全量加权 =====")
        for scope in [d for d in RELEVANCE_DATASETS if d in part] + [p for p in ("prose",) if p in part]:
            figures = part[scope]
            print(f"  {titles.get(scope, scope)}（{figures['n']} 对）：含无关句子 删后 {_share_text(figures, 'deleted_irrelevant')}、"
                  f"留着 {_share_text(figures, 'kept_irrelevant')}，留着减删后 {_gap_text(figures, 'irrelevant_kept_minus_deleted')}；"
                  f"更好 删后 {_share_text(figures, 'better_deleted')}、留着 {_share_text(figures, 'better_kept')}、差不多 "
                  f"{_share_text(figures, 'better_tie')}，删后减留着 {_gap_text(figures, 'preference_deleted_minus_kept')}")
    if report.get("verdict"):
        value = report["verdict"]
        print(f"\n判定（长答案三集的平均）：(a) 删得对 {VERDICT_NAMES.get(value['deleted_right'], '—')}；"
              f"(b) 删了更好 {VERDICT_NAMES.get(value['preferred'], '—')} → {value['write']}")
    if report.get("inter_annotator"):
        names = {"better": "哪个更好", "irrelevant": "有无无关句子"}
        print("两位标注者：" + "；".join(f"{names[field]}一致 {value['agree']:.1%}（κ={_number(value['kappa'])}，{value['n']} 条）"
                                   for field, value in report["inter_annotator"].items() if value))
    if left_out:
        print(f"有 {left_out} 个回答所在的层两次训练都没有标注，没算进去")
    print(f"\n详细结果 -> {os.path.join(sheet_dir, 'relevance_score.json')}")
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
    parser.add_argument("--eval", action="store_true",
                        help="export task five from a run over the evaluation sets: the questions on which "
                             "our answerability and Trust-Score's disagree")
    parser.add_argument("--second-look", action="store_true",
                        help="export task six: claims labelled 2 of the gold side and the positive response, "
                             "the development set of the answer gate's second look")
    parser.add_argument("--models", action="store_true",
                        help="export task seven from step 16's labelled model outputs (run_dir): evidence's and "
                             "align's answers side by side")
    parser.add_argument("--marks", action="store_true",
                        help="export task eight from step 16's labelled model outputs (run_dir): sentences with "
                             "and without the mark, and the ask-points of gap sentences")
    parser.add_argument("--system", action="store_true",
                        help="export tasks nine to eleven from step 16's labelled model outputs (run_dir) and the "
                             "rows posthoc.py built from them (--trust): the complete system next to the released "
                             "model, its sentences with the gates' mark and without, its answers where no evidence "
                             "was found")
    parser.add_argument("--relevance", action="store_true",
                        help="export task twelve from the rows posthoc.py built (--trust): the DPO models' answers through "
                             "the gate with the off-topic supported sentences deleted and kept, side by side (no run_dir)")
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], metavar="DIR",
                        help="with --system / --relevance: where the generated and the built rows are (the first that has a file wins)")
    parser.add_argument("--from", dest="from_dir", nargs="+", metavar="DIR",
                        help="with --models / --marks / --system: the evaluation-side runs step 16 labelled against "
                             "(a later one replaces an earlier one's records)")
    parser.add_argument("--avoid", nargs="+", metavar="DIR",
                        help="leave out the questions of these runs (labels.jsonl) or sheets (key files)")
    parser.add_argument("--second", type=int, default=0, metavar="N",
                        help="also copy whole questions, about N rows (with --eval: N questions of eval.csv, "
                             "and all of eval_expertqa.csv; with --models / --marks: N rows of models.csv / "
                             "sentences.csv), into second/ for a second annotator")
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
    if args.relevance:
        return export_relevance(args)
    if not args.run_dir:
        parser.error("give a run directory to export from, or --score DIR")
    if args.readings:
        return export_readings(args)
    if args.compare:
        return export_compare(args)
    if args.eval:
        return export_eval(args)
    if args.second_look:
        return export_second_look(args)
    if args.models:
        return export_models(args)
    if args.marks:
        return export_marks(args)
    if args.system:
        return export_system(args)
    return export_records(args) if args.records else export(args)


if __name__ == "__main__":
    sys.exit(main())
