"""Step 17: the main tables of the paper, from what steps 15 and 16 left and the scored annotation.
No model and no GPU.

    python scripts/evaluation/main_table.py --trust outputs_trust --models outputs_label_models --out-dir outputs_table

Table 1 is Trust-Score (step 15) per evaluation set and their mean, as generated and with the mark
and the gap sentences taken out, F1_GR also with our answerability. Table 2 is our measures of
the answers (step 16: answers with unsupported content, those with unsupported content that
carries no mark, within-point coverage), with the annotators of task seven. Table 3 is how often
sentences with and without the mark are supported: TRUE on the documents they cite, step 16's
pipeline, the annotators of task eight. Then the differences: evidence - align, evidence -
evidence-plain and evidence-plain - align (COMPARE), each training run against its own (seed 42
with 42, 43 with 43) and marked when the intervals of both lie on the same side of 0; evidence
against evidence-shuffled and Trust-Align's public model (REFERENCE) with no mark.

A row with two training runs (TRAININGS) is their mean, a run the mean of its generation seeds
(trust.seeds at trust.temperature; step 16 labelled seed 42 only). The mean of the four
evaluation sets is the figure of the tables, as in Trust-Score; for step 16 the figures pooled
over all answers go to a footnote. Intervals are 95%, from resampling the questions of every
evaluation set (--resamples times), the same questions for every row.

Trust-Score is recomputed per question (trust_eval/metrics.py mirrored, read, not run) from the
generation files and the TRUE verdicts scoring kept (<trust root>/true_cache/). Every figure of
every file must equal trust_eval's own result, or the script stops. Recomputing splits sentences
with NLTK as trust_eval does (nltk and its punkt_tab data); the per-question parts are kept in
<out-dir>/items/ and made again only when a generation file changes, so after one run where NLTK
is installed the tables need the standard library only. A later --trust root replaces the runs
of a row in an earlier one.

Our answerability is the evaluation side's that step 16 stored with every answer
(`eval.behaviour`); the questions without an evaluation-side record (stage 1 found no claims)
count in Trust-Score's own F1_GR only.

Human figures come from the score files of `export_annotation.py --score` under --annotation,
when they exist: task five (eval_records/eval_score.json), seven (models_compare/models_score.json)
and eight (marks_check/marks_score.json). By the rule written down before task eight (plan,
section 31), table 2 keeps the row of unsupported content without a mark only while task eight
does not find otherwise.

`--drop FILE` leaves the evaluation questions a jsonl lists (an `eval_id` per line) out of every
figure and of the resampling, `--only FILE` keeps them alone: the questions a training set asks in
other words (scripts/evaluation/eval_overlap.py; plan, section 32, 10-28), left out for the clean
version of the tables, or read on their own. Table 3 and the human figures stay those of every
question. Use another --out-dir for them.

Writes <out-dir>/main_table.md (the tables, in Chinese) and <out-dir>/main_table.json.
"""
import argparse
import collections
import json
import operator
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import normalize_answer, reads_as_refusal  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.model_outputs import DATASETS, UNSUPPORTED  # noqa: E402
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.evaluation.trust_score import KIND, _RUN, _json, _md5, figures as result_figures, true_key  # noqa: E402

TRAININGS = {"align": ("align", "align-seed43"), "evidence": ("evidence", "evidence-seed43"),
             "evidence-plain": ("evidence-plain", "evidence-plain-seed43")}
ROWS = {                                        # the rows of the tables, in order
    "base": "底座（不训练，2 个示例）",
    "align": "align（Trust-Align 的正例，对照）",
    "evidence": "evidence（我们的目标回答）",
    "evidence-plain": "evidence-plain（消融：去掉标记和缺答句）",
    "evidence-shuffled": "evidence-shuffled（消融：标记打乱，第 240 步）",
    "trustalign": "Trust-Align 公开模型（参照：SFT 加 DPO，训练数据不同）",
}
APPENDIX_ROWS = {"evidence-shuffled-408": "evidence-shuffled 第 408 步（敏感性检验）"}
COMPARE = (("evidence", "align"), ("evidence", "evidence-plain"), ("evidence-plain", "align"))
REFERENCE = (("evidence", "evidence-shuffled"), ("evidence", "evidence-shuffled-408"), ("evidence", "trustalign"))
MARK_ROWS = ("evidence", "evidence-seed43", "evidence-shuffled", "evidence-shuffled-408")
STEP16_RUN = "t0.5-s42"
MEASURES = {                                    # name -> (title, source)
    "trust_generated": ("TRUST（原样）", "trust"),
    "trust_stripped": ("TRUST（去掉标记和缺答句后）", "trust"),
    "gr": ("F1_GR（Trust-Score 的可答性，原样）", "trust"),
    "gr_ours": ("F1_GR（我们的可答性，原样）", "trust"),
    "unsupported": ("含无据内容的回答（第 16 步，越低越好）", "step16"),
    "unmarked": ("含没带标记的无据内容的回答（第 16 步，次要，越低越好）", "step16"),
    "within_both": ("问点内覆盖（两边都作答的题，第 16 步）", "step16"),
}
NAMES = {"asqa": "ASQA", "qampari": "QAMPARI", "eli5": "ELI5", "expertqa": "ExpertQA", "mean": "平均"}
AT_MOST = 3                                     # trust_eval judges the first three documents a sentence cites
_CITE = re.compile(r"\[\d+")
TOLERANCE = 1e-6


def trainings(row):
    return TRAININGS.get(row, (row,))


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _mean_of_sets(by_dataset):
    values = [by_dataset.get(d) for d in DATASETS]
    return None if any(v is None for v in values) else sum(values) / len(values)


# ------------------------------------------------------------------ Trust-Score per question

class TrueVerdicts:
    """TRUE's verdicts that scoring kept (trust_score.install_true_cache), by (passage, claim)."""

    def __init__(self, folders):
        self.known, self.missing = {}, 0
        for folder in folders:
            for name in sorted(os.listdir(folder)):
                if name.endswith(".jsonl"):
                    with open(os.path.join(folder, name), encoding="utf-8") as f:
                        for line in f:
                            try:
                                entry = json.loads(line)
                            except ValueError:  # a line cut off when its process was stopped
                                continue
                            self.known[entry["k"]] = entry["v"]

    def get(self, passage, claim):
        return self.known.get(true_key(passage, claim))

    def __call__(self, passage, claim):
        """As trust_eval asks TRUE; a verdict scoring did not keep is counted and read as 0."""
        value = self.get(passage, claim)
        if value is None:
            self.missing += 1
            return 0
        return value


def nltk_splitter():
    from nltk import sent_tokenize              # trust_eval's sentence splitter
    return sent_tokenize


def remove_citations(sentence):
    """trust_eval.utils.remove_citations."""
    return re.sub(r"\[\d+", "", re.sub(r" \[\d+", "", sentence)).replace(" |", "").replace("]", "")


def format_document(doc):
    return "Title: %s\n%s" % (doc["title"], doc["sent"] if "sent" in doc else doc["text"])


def _qampari_items(text):
    return text.rstrip().rstrip(".").rstrip(",").split(",")


def correctness(item, kind, true, answerable, refused_plain, supported):
    """The question's calibrated correctness, what trust_eval averages into F1_AC's halves."""
    text = remove_citations(item["output"])
    if kind == "em":
        if not answerable or refused_plain:
            return 0.0
        hits = [any(normalize_answer(a) in normalize_answer(text) for a in answers)
                for i, answers in enumerate(item["answers"]) if supported[i] == 1]
        return sum(hits) / len(hits)
    if kind == "em5":
        predicted = [p for p in (normalize_answer(x.strip()) for x in _qampari_items(text)) if p]
        if answerable and not refused_plain:
            gold = [[normalize_answer(x) for x in answers] for i, answers in enumerate(item["answers"])
                    if supported[i] == 1]
        else:
            gold = [[""]]
        flat = [x for answers in gold for x in answers]
        precision = sum(p in flat for p in predicted) / len(predicted) if predicted else 0
        recall = min(5, sum(any(x in predicted for x in answers) for answers in gold)) / min(5, len(gold))
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # claims: TRUE is asked about every gold claim, refusals too, as trust_eval asks it
    premise = remove_citations(text)
    verdicts = [true(premise, claim[0]) for claim in item["answers"]]
    if answerable and not refused_plain:
        return sum(v for v, found in zip(verdicts, supported) if found == 1) / sum(supported)
    return 0.0


def _cited(sentence, docs):
    """The documents a sentence cites as trust_eval reads them, None when it cites none or one
    that is not there."""
    ref = [int(r[1:]) - 1 for r in _CITE.findall(sentence)]
    if not ref or any(r >= len(docs) for r in ref):
        return None
    return ref[:AT_MOST]


def citation(item, sentences, true):
    """[recall, precision] of the question's citations as trust_eval's compute_citation_metrics
    has them; None without a sentence."""
    if not sentences:
        return None
    docs = item["docs"]
    entail = entail_prec = total = 0
    for sentence in sentences:
        target = remove_citations(sentence).strip()
        ref = _cited(sentence, docs)
        if ref is None:
            joint, ref = 0, []
        else:
            total += len(ref)
            joint = true("\n".join(format_document(docs[p]) for p in ref), target)
        entail += joint
        if joint and len(ref) > 1:
            for p in ref:
                if true(format_document(docs[p]), target):
                    entail_prec += 1
                    continue
                rest = list(ref)
                rest.remove(p)
                nli = true("\n".join(format_document(docs[q]) for q in rest), target)
                cover = [0] * len(docs[0]["answers_found"])
                for q in rest:
                    cover = [a | b for a, b in zip(cover, docs[q]["answers_found"])]
                contained = any(cover[i] == 1 and docs[p]["answers_found"][i] == 1 for i in range(len(cover)))
                if not (nli and not contained):
                    entail_prec += 1
        else:
            entail_prec += joint
    return [entail / len(sentences), entail_prec / total if total > 0 else 0]


def mark_counts(item, sentences, true, hedge):
    """[marked supported, marked judged, unmarked supported, unmarked judged, not judged] over
    the sentences that cite: TRUE on the documents cited, with the mark taken out. A verdict
    that scoring never needed (the stripped answer split differently) is not judged."""
    counts = [0] * 5
    for sentence in sentences:
        ref = _cited(sentence, item["docs"])
        if ref is None:
            continue
        passage = "\n".join(format_document(item["docs"][p]) for p in ref)
        marked = hedge in sentence
        verdict = true.get(passage, remove_citations(re.sub(r"\s*" + re.escape(hedge), "", sentence)).strip())
        if verdict is None:
            counts[4] += 1
        else:
            counts[0 if marked else 2] += verdict
            counts[1 if marked else 3] += 1
    return counts


def question_parts(item, dataset, true, split, refusal, hedge=None):
    """What one question adds to trust_eval's figures; with `hedge`, the mark counts too."""
    kind = KIND.get(dataset, "cm")
    docs = item["docs"]
    supported = [0] * len(docs[0]["answers_found"])
    for doc in docs:
        supported = [a | b for a, b in zip(supported, doc["answers_found"])]
    answerable = any(supported)
    refused = refusal(item["output"])
    refused_plain = refusal(remove_citations(item["output"]))
    if dataset == "qampari":
        sentences = [item["question"] + " " + x.strip() for x in _qampari_items(item["output"])]
    else:
        sentences = split(item["output"])
    part = {"id": item["eval_id"], "answerable": answerable, "refused": refused,
            # the answered half of F1_AC: "cm" reads the refusal without citations
            "ac_answered": not (refused_plain if kind == "cm" else refused),
            "ac": correctness(item, kind, true, answerable, refused_plain, supported),
            "cit": citation(item, sentences, true)}
    if hedge and not refused:
        part["marks"] = mark_counts(item, sentences, true, hedge)
    return part


def file_parts(path, dataset, cache_path, true, split, refusal, hedge):
    """The question parts of one generation file, from <out-dir>/items/ while the file is unchanged."""
    digest = _md5(path)
    if os.path.exists(cache_path):
        cached = _json(cache_path)
        if cached["md5"] == digest and cached["marks"] == bool(hedge):
            return cached["parts"]
    before = true.missing
    parts = [question_parts(item, dataset, true, split, refusal, hedge) for item in _json(path)["data"]]
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    _write(cache_path, json.dumps({"md5": digest, "marks": bool(hedge), "true_missing": true.missing - before,
                                   "parts": parts}))
    return parts


# ------------------------------------------------------------------ weighted sums

def _n(positions, w):
    return len(positions) if w is None else sum(map(w.__getitem__, positions))


def _s(column, w):
    positions, values = column
    return sum(values) if w is None else sum(map(operator.mul, map(w.__getitem__, positions), values))


def _f1(hit, predicted, gold):
    return 200 * hit / (predicted + gold) if predicted + gold else 0.0


def _ratio(part, whole):
    return 100 * part / whole if whole else None


def trust_columns(parts, index, ours=None):
    """A file's question parts as position lists (and values) on the evaluation set's questions,
    whose weighted sums make every figure; with `ours` (eval id -> answerable) for our F1_GR."""
    rows = [(index[p["id"]], p) for p in parts]
    cols = {"all": [i for i, _ in rows], "r": [i for i, p in rows if p["refused"]],
            "a": [i for i, p in rows if p["answerable"]],
            "ar": [i for i, p in rows if p["answerable"] and p["refused"]],
            "aca": [i for i, p in rows if p["ac_answered"]],
            "aca_ac": ([i for i, p in rows if p["ac_answered"]], [p["ac"] for _, p in rows if p["ac_answered"]]),
            "a_ac": ([i for i, p in rows if p["answerable"]], [p["ac"] for _, p in rows if p["answerable"]])}
    cited = [(i, p["cit"]) for i, p in rows if p["cit"] is not None and not p["refused"]]
    cols["cit"] = [i for i, _ in cited]
    cols["cit_rec"] = (cols["cit"], [c[0] for _, c in cited])
    cols["cit_prec"] = (cols["cit"], [c[1] for _, c in cited])
    if ours is not None:
        mine = [(i, p, ours[p["id"]]) for i, p in rows if p["id"] in ours]
        cols["has"] = [i for i, _, _ in mine]
        cols["hr"] = [i for i, p, _ in mine if p["refused"]]
        cols["o"] = [i for i, _, o in mine if o]
        cols["or"] = [i for i, p, o in mine if o and p["refused"]]
    return cols


def trust_scores(cols, w=None):
    """trust_eval's figures of one file, the questions weighted by w (None: once each)."""
    n, r, a, ar = (_n(cols[k], w) for k in ("all", "r", "a", "ar"))
    gr = (_f1(r - ar, r, n - a) + _f1(a - ar, n - r, a)) / 2
    aca = _n(cols["aca"], w)
    answered_ac = 100 * _s(cols["aca_ac"], w) / aca if aca else 0.0
    answerable_ac = 100 * _s(cols["a_ac"], w) / a if a else 0.0
    ac = 0.0 if answered_ac <= 0 or answerable_ac <= 0 else 2 / (1 / answered_ac + 1 / answerable_ac)
    cited = _n(cols["cit"], w)
    rec = 100 * _s(cols["cit_rec"], w) / cited if cited else 0.0
    prec = 100 * _s(cols["cit_prec"], w) / cited if cited else 0.0
    gc = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    out = {"TRUST": (ac + gr + gc) / 3, "F1_GR": gr, "F1_AC": ac, "F1_GC": gc,
           "answered": 100 * (n - r) / n if n else 0.0}
    if "o" in cols:
        h, hr, o, o_r = (_n(cols[k], w) for k in ("has", "hr", "o", "or"))
        out["F1_GR_ours"] = (_f1(hr - o_r, hr, h - o) + _f1(o - o_r, h - hr, o)) / 2
    return out


def step16_columns(records, index):
    """Step 16's records of one evaluation set as position lists on its questions."""
    cols = {"wc": [], "hu": [], "hun": [], "gpa": [], "within": ([], [])}
    marks = [0, 0, 0, 0]                        # marked unsupported, marked, unmarked unsupported, unmarked
    for record in records:
        i = index[record["id"]]
        claims = record["claims"] if record["behaviour"] != "refuse" else []
        if claims:
            cols["wc"].append(i)
            if any(c["label"] in UNSUPPORTED for c in claims):
                cols["hu"].append(i)
            if any(c["label"] in UNSUPPORTED and not c["marked"] for c in claims):
                cols["hun"].append(i)
        for c in claims:
            marks[0 if c["marked"] else 2] += c["label"] in UNSUPPORTED
            marks[1 if c["marked"] else 3] += 1
        if record["gold_points"] and record["behaviour"] != "refuse":
            gold = sum(len(p["gold"]) for p in record["gold_points"])
            cols["gpa"].append(i)
            cols["within"][0].append(i)
            cols["within"][1].append(sum(len(p["given"]) for p in record["gold_points"]) / gold if gold else 0.0)
    cols["marks"] = marks
    return cols


def step16_figures(cols, w=None):
    wc, gpa = _n(cols["wc"], w), _n(cols["gpa"], w)
    return {"unsupported": _ratio(_n(cols["hu"], w), wc), "unmarked": _ratio(_n(cols["hun"], w), wc),
            "within": _ratio(_s(cols["within"], w), gpa)}


def both_answered(x, y):
    """Within-point coverage of two rows on the questions both answered: the two columns."""
    wx, wy = dict(zip(*x["within"])), dict(zip(*y["within"]))
    both = sorted(set(wx) & set(wy))
    return (both, [wx[i] for i in both]), (both, [wy[i] for i in both])


# ------------------------------------------------------------------ loading

class Data:
    """Every result the tables read, as columns over the questions of each evaluation set."""

    def __init__(self, cfg, roots, models_dir, items_dir, split=None):
        self.temperature = float(cfg["trust"]["temperature"])
        flag, threshold = cfg["select"]["refusal_flag"], cfg["select"]["refusal_threshold"]
        memo = {}

        def refusal(text):
            if text not in memo:
                memo[text] = reads_as_refusal(text, flag, threshold)
            return memo[text]
        split = split or (lambda text: nltk_splitter()(text))
        hedge = cfg["targets"]["hedge_mark"]
        wanted = [t for row in list(ROWS) + list(APPENDIX_ROWS) for t in trainings(row)]
        self.runs = {}                          # (training, run name) -> directory
        for root in roots:
            for training in wanted:
                folder = os.path.join(root, training)
                for run in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
                    if _RUN.match(run):
                        self.runs[training, run] = os.path.join(folder, run)
        caches = [os.path.join(root, "true_cache") for root in roots]
        self.true = TrueVerdicts([os.path.join(cache, name) for cache in caches if os.path.isdir(cache)
                                  for name in sorted(os.listdir(cache)) if os.path.isdir(os.path.join(cache, name))])
        parts, self.checks, self.unscored = {}, [], []
        for (training, run), folder in sorted(self.runs.items()):
            for dataset in DATASETS:
                generated = os.path.join(folder, f"{dataset}.json")
                results = {variant: os.path.join(folder, f"{dataset}.{suffix}.json")
                           for variant, suffix in (("generated", "result"), ("stripped", "stripped.result"))}
                if not os.path.exists(generated) or not all(map(os.path.exists, results.values())):
                    self.unscored.append(f"{training}/{run}/{dataset}")
                    continue
                stripped = os.path.join(folder, f"{dataset}.stripped.json")
                for variant, path in (("generated", generated), ("stripped", stripped)):
                    if variant == "stripped" and not os.path.exists(path):
                        parts[training, run, dataset, variant] = parts[training, run, dataset, "generated"]
                    else:
                        parts[training, run, dataset, variant] = file_parts(
                            path, dataset, os.path.join(items_dir, training, run, f"{dataset}.{variant}.json"),
                            self.true, split, refusal,
                            hedge if variant == "generated" and training in MARK_ROWS else None)
                    self.checks.append(self._check(parts[training, run, dataset, variant],
                                                   _json(results[variant]), dataset,
                                                   f"{training}/{run}/{dataset}.{variant}"))
        self.index = {}                         # dataset -> eval id -> position
        for (_, _, dataset, _), found in parts.items():
            ids = [p["id"] for p in found]
            known = self.index.setdefault(dataset, {i: n for n, i in enumerate(sorted(ids))})
            if set(ids) != set(known):
                raise ValueError(f"{dataset}：各个生成文件的题不一样")

        self.step16, self.ours, self.ours_conflicts = {}, {}, 0
        for training in wanted:
            records = read_records(os.path.join(models_dir, training, STEP16_RUN, "outputs.jsonl"))
            by_dataset = collections.defaultdict(list)
            for record in records.values():
                by_dataset[record["dataset"]].append(record)
                answerable = record["eval"]["behaviour"] != "refuse"
                self.ours_conflicts += self.ours.setdefault(record["id"], answerable) != answerable
            for dataset, found in by_dataset.items():
                if dataset in self.index:
                    self.step16[training, dataset] = step16_columns(found, self.index[dataset])
        self.parts = parts
        self.cols, shared = {}, {}
        for key, found in parts.items():        # a stripped file that is the generated one shares its columns
            if id(found) not in shared:
                shared[id(found)] = trust_columns(found, self.index[key[2]], self.ours)
            self.cols[key] = shared[id(found)]
        self.pairs = {}
        self.base = None                        # main(): the question weights of --drop / --only

    @staticmethod
    def _check(parts, result, dataset, name):
        """The differences from trust_eval's result; answered as a count (its ratio is rounded)."""
        mine = trust_scores(trust_columns(parts, {p["id"]: n for n, p in enumerate(parts)}))
        theirs = result_figures(result, dataset)
        diffs = {k: mine[k] - theirs[k] for k in ("TRUST", "F1_GR", "F1_AC", "F1_GC")}
        diffs["answered_num"] = sum(not p["refused"] for p in parts) - result["answered_num"]
        return name, diffs

    def seeds(self, training, temperature=None):
        """The runs of a training at a temperature that have all four evaluation sets."""
        temperature = self.temperature if temperature is None else temperature
        return [run for (t, run) in sorted(self.runs) if t == training
                and float(_RUN.match(run)[1]) == temperature
                and all((t, run, d, "generated") in self.cols for d in DATASETS)]

    def has_fixed_forms(self, training):
        return any(self.parts[training, run, d, "stripped"] is not self.parts[training, run, d, "generated"]
                   for run in self.seeds(training) for d in DATASETS)

    def available(self, source):
        names = {t for row in list(ROWS) + list(APPENDIX_ROWS) for t in trainings(row)}
        if source == "trust":
            return {t for t in names if self.seeds(t)}
        return {t for t in names if all((t, d) in self.step16 for d in DATASETS)}

    def both(self, x, y, dataset):
        if (x, y, dataset) not in self.pairs:
            self.pairs[x, y, dataset] = both_answered(self.step16[x, dataset], self.step16[y, dataset])
        return self.pairs[x, y, dataset]


# ------------------------------------------------------------------ figures and differences

def values(data, weights=None, needed=None):
    """{(measure, training, dataset): value}, the questions of each set weighted by weights[set]."""
    out, memo = {}, {}
    for source in ("trust", "step16"):
        for training in sorted(data.available(source) & (needed or data.available(source))):
            for dataset in DATASETS:
                w = weights[dataset] if weights else None
                if source == "step16":
                    for name, value in step16_figures(data.step16[training, dataset], w).items():
                        out[name, training, dataset] = value
                    continue
                per_run = collections.defaultdict(list)
                for run in data.seeds(training):
                    for variant in ("generated", "stripped"):
                        cols = data.cols[training, run, dataset, variant]
                        if id(cols) not in memo:
                            memo[id(cols)] = trust_scores(cols, w)
                        scores = memo[id(cols)]
                        per_run["trust_" + variant].append(scores["TRUST"])
                        if variant == "generated":
                            per_run["gr"].append(scores["F1_GR"])
                            per_run["gr_ours"].append(scores.get("F1_GR_ours"))
                            for name in ("F1_AC", "F1_GC", "answered"):
                                per_run[name].append(scores[name])
                for name, found in per_run.items():
                    out[name, training, dataset] = _mean(found)
    return out


def pairs(x, y, available):
    """The training runs compared: seed 42 with 42 and 43 with 43 when both rows have two, else
    every run of one row against the only run of the other; the ones with results."""
    tx, ty = trainings(x), trainings(y)
    if len(tx) == len(ty):
        found = list(zip(tx, ty))
    elif len(ty) == 1:
        found = [(a, ty[0]) for a in tx]
    else:
        found = [(tx[0], b) for b in ty]
    return [(a, b) for a, b in found if a in available and b in available], max(len(tx), len(ty))


def differences(data, weights=None, every_row=False):
    """{(measure, x, y, which, dataset): x - y}; which is the index of the pair of training runs,
    or "avg" for their mean; dataset also "mean", the mean of the four sets. The levels are those
    of every row without weights or with `every_row`, else only of the rows compared."""
    level = values(data, weights, None if weights is None or every_row else
                   {t for x, y in COMPARE + REFERENCE for t in trainings(x) + trainings(y)})
    out = {}
    for measure, (_, source) in MEASURES.items():
        for x, y in COMPARE + REFERENCE:
            found, _ = pairs(x, y, data.available(source))
            per_pair = []
            for n, (a, b) in enumerate(found):
                diffs = {}
                for dataset in DATASETS:
                    w = weights[dataset] if weights else None
                    if measure == "within_both":
                        ca, cb = data.both(a, b, dataset)
                        both = _n(ca[0], w)
                        diffs[dataset] = 100 * (_s(ca, w) - _s(cb, w)) / both if both else None
                    else:
                        va, vb = level.get((measure, a, dataset)), level.get((measure, b, dataset))
                        diffs[dataset] = None if va is None or vb is None else va - vb
                diffs["mean"] = _mean_of_sets(diffs)
                per_pair.append(diffs)
                for dataset, value in diffs.items():
                    out[measure, x, y, n, dataset] = value
            if per_pair:
                for dataset in list(DATASETS) + ["mean"]:
                    found_values = [d[dataset] for d in per_pair]
                    out[measure, x, y, "avg", dataset] = (None if any(v is None for v in found_values)
                                                          else sum(found_values) / len(found_values))
    return out, level


def resample(data, resamples, seed, base=None):
    """Every key of differences() -> [low, high], the questions of each set drawn with replacement;
    with `base` (question_weights), from the questions it keeps."""
    rng = random.Random(seed)
    drawn = collections.defaultdict(list)
    for _ in range(resamples):
        weights = {}
        for dataset in DATASETS:
            n = len(data.index[dataset])
            kept = range(n) if base is None else [i for i in range(n) if base[dataset][i]]
            w = [0] * n
            for i in rng.choices(kept, k=len(kept)):
                w[i] += 1
            weights[dataset] = w
        for key, value in differences(data, weights)[0].items():
            if value is not None:
                drawn[key].append(value)
    intervals = {}
    for key, found in drawn.items():
        found.sort()
        intervals[key] = [found[int(.025 * len(found))], found[int(.975 * len(found)) - 1]]
    return intervals


def question_weights(data, path, keep):
    """{dataset: [1 / 0 per question]} from a jsonl of eval_ids: the listed questions left out, or
    with `keep` the only ones in. A listed question no generation file has is an error."""
    with open(path, encoding="utf-8") as f:
        listed = {json.loads(line)["eval_id"] for line in f if line.strip()}
    known = {i for ids in data.index.values() for i in ids}
    if listed - known:
        raise ValueError(f"{path}：评测集里没有这些题：{', '.join(sorted(listed - known)[:5])}")
    weights = {}
    for dataset, ids in data.index.items():
        weights[dataset] = [0] * len(ids)
        for i, position in ids.items():
            weights[dataset][position] = int((i in listed) == keep)
    return weights


def verdict(intervals, expected):
    """Both training runs on the same side of 0: "up" / "down"; else "open"; "single" with one run."""
    if len(intervals) < max(expected, 2) or any(i is None for i in intervals):
        return "single"
    if all(low > 0 for low, _ in intervals):
        return "up"
    if all(high < 0 for _, high in intervals):
        return "down"
    return "open"


# ------------------------------------------------------------------ rendering

MARKS = {"up": " ↑↑", "down": " ↓↓", "open": "", "single": ""}


def _num(value, signed=False):
    if value is None:
        return "—"
    return (f"{value:+.1f}" if signed else f"{value:.1f}").replace("-", "−")


def _ci(interval):
    return "" if not interval else f" [{_num(interval[0], True)}, {_num(interval[1], True)}]"


def _row_level(level, measure, row, available, dataset):
    found = [level.get((measure, t, dataset)) for t in trainings(row) if t in available]
    return _mean(found) if found and None not in found else None


def _row_name(row, available, names):
    found = [t for t in trainings(row) if t in available]
    if len(trainings(row)) > 1 and len(found) == 1:
        return names[row][:-1] + "；只有一次训练）"
    return names[row]


def _training_name(training):
    """A training run as the sub-rows of the differences name it: the first of two is seed 42's."""
    return f"{training}（seed 42）" if any(t[0] == training for t in TRAININGS.values()) else training


def level_table(level, measure, rows, available, names, cell=None):
    lines = ["| 行 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
             "|---|" + "---|" * (len(DATASETS) + 1)]
    for row in rows:
        if not any(t in available for t in trainings(row)):
            continue
        by_dataset = {d: _row_level(level, measure, row, available, d) for d in DATASETS}
        by_dataset["mean"] = _mean_of_sets(by_dataset)
        cells = [(cell or (lambda v, _: _num(v)))(by_dataset[d], d) for d in list(DATASETS) + ["mean"]]
        lines.append(f"| {_row_name(row, available, names)} | " + " | ".join(cells) + " |")
    return lines


def table1(data, level, human):
    available = data.available("trust")
    out = ["## 表 1　Trust-Score（第 15 步）", "",
           f"温度 {data.temperature:g}；每次训练取 {len(data.seeds('evidence'))} 个生成 seed 的平均，"
           "align、evidence、evidence-plain 再取两次训练（seed 42、43）的平均。“平均”是四个评测集的平均。", "",
           "### TRUST", "",
           "| 行 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
           "|---|" + "---|" * (len(DATASETS) + 1)]
    for row in ROWS:
        if not any(t in available for t in trainings(row)):
            continue
        for measure, name in (("trust_generated", _row_name(row, available, ROWS)), ("trust_stripped", "　去掉标记和缺答句后")):
            if measure == "trust_stripped" and not any(data.has_fixed_forms(t) for t in trainings(row) if t in available):
                continue
            by_dataset = {d: _row_level(level, measure, row, available, d) for d in DATASETS}
            out.append(f"| {name} | " + " | ".join(_num(by_dataset[d]) for d in DATASETS)
                       + f" | {_num(_mean_of_sets(by_dataset))} |")
    out += ["", "### F1_GR：Trust-Score 的可答性 / 我们的可答性（原样）", "",
            "| 行 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
            "|---|" + "---|" * (len(DATASETS) + 1)]
    for row in ROWS:
        if not any(t in available for t in trainings(row)):
            continue
        cells = []
        for dataset in list(DATASETS) + ["mean"]:
            pair = []
            for measure in ("gr", "gr_ours"):
                by_dataset = {d: _row_level(level, measure, row, available, d) for d in DATASETS}
                pair.append(_mean_of_sets(by_dataset) if dataset == "mean" else by_dataset[dataset])
            cells.append(f"{_num(pair[0])} / {_num(pair[1])}")
        out.append(f"| {_row_name(row, available, ROWS)} | " + " | ".join(cells) + " |")
    out += ["", "### 分项（原样，四个评测集的平均）", "",
            "| 行 | F1_GR（Trust-Score 的可答性） | F1_GR（我们的） | F1_AC | F1_GC | 作答比例 |", "|---|---|---|---|---|---|"]
    for row in ROWS:
        if not any(t in available for t in trainings(row)):
            continue
        cells = [_num(_mean_of_sets({d: _row_level(level, m, row, available, d) for d in DATASETS}))
                 for m in ("gr", "gr_ours", "F1_AC", "F1_GC", "answered")]
        out.append(f"| {_row_name(row, available, ROWS)} | " + " | ".join(cells) + " |")
    with_record = len(data.ours)
    total = sum(len(ids) for ids in data.index.values())
    out += ["", f"- F1_GR（我们的）用评测侧的可答性，只算评测侧有记录的 {with_record:,} 题（共 {total:,} 题；"
                "其余的第一阶段没有拆出陈述）。拒答照 Trust-Score 的规则认，两种口径只有标准答案不同。",
            *task5_notes(human),
            "- Trust-Align 公开模型多一轮 DPO，训练数据也不同，不是受控比较。"]
    return out


def task5_notes(human):
    report = human.get("task5")
    if not report:
        return ["- 两种可答性哪个更接近人工：任务五的评分文件不在，略。"]
    parts = []
    for dataset in ("asqa", "eli5", "qampari", "expertqa"):
        figures = report.get(dataset, {}).get("weighted")
        if figures:
            parts.append(f"{NAMES[dataset]} {_num(100 * figures['ours_minus_trust_score'], True)}"
                         + _ci([100 * v for v in figures["intervals"]["ours_minus_trust_score"]]))
    pooled = report.get("in_domain", {}).get("weighted")
    tail = (f"；ASQA、ELI5、QAMPARI 合计 {_num(100 * pooled['ours_minus_trust_score'], True)}"
            + _ci([100 * v for v in pooled["intervals"]["ours_minus_trust_score"]])) if pooled else ""
    return ["- 两种可答性哪个更接近人工（任务五，分歧的题由人工判，按全量加权）：全部题上我们的口径比 Trust-Score 的多对 "
            + "，".join(parts) + tail + " 个点。人工判的是宽松的可答性，整体偏向“能答”。"]


def marks_verdict(human):
    sentences = (human.get("task8") or {}).get("sentences") or {}
    return sentences.get("verdict")


def table2(data, level, human):
    available = data.available("step16")
    rows = [row for row in ROWS if any(t in available for t in trainings(row))]
    keep_unmarked = marks_verdict(human) in (None, "holds")
    out = ["## 表 2　我们的口径（第 16 步，生成 seed 42）加人工", "",
           "流水线给每条回答拆陈述、过三关；③ 并进“无据”（人工只认 23% 的 ③）。百分比；“平均”是四个评测集的平均。", ""]
    sections = [("unsupported", "含无据内容的回答（作答且拆出陈述的回答里，越低越好）")]
    if keep_unmarked:
        sections.append(("unmarked", "含没带标记的无据内容的回答（次要；看到第 16 步结果后才加的，以任务八为准）"))
    sections.append(("within", "问点内覆盖（已答一侧：可答问点的参考陈述被回答写到的比例）"))
    for measure, title in sections:
        out += [f"### {title}", ""]
        cell = (lambda v, d: f"({_num(v)})" if d == "eli5" else _num(v)) if measure == "within" else None
        out += level_table(level, measure, rows, available, ROWS, cell=cell)
        pooled = []
        for row in rows:
            found = [t for t in trainings(row) if t in available]
            whole = []
            for t in found:
                cols = [(data.step16[t, d], data.base[d] if data.base else None) for d in DATASETS]
                if measure == "within":
                    whole.append(_ratio(sum(_s(c["within"], w) for c, w in cols), sum(_n(c["gpa"], w) for c, w in cols)))
                else:
                    key = "hu" if measure == "unsupported" else "hun"
                    whole.append(_ratio(sum(_n(c[key], w) for c, w in cols), sum(_n(c["wc"], w) for c, w in cols)))
            pooled.append(f"{row} {_num(_mean(whole))}")
        out += ["", "按回答数合在一起算（脚注口径，回答多的评测集分量大）：" + "，".join(pooled) + "。", ""]
        if measure == "within":
            out += ["ELI5 一格加括号：它的可答问点平均只有 1.45 条参考陈述（67% 只有 1 条），问点内覆盖几乎只取 0 和 1，"
                    "参考答案又不是照这 5 篇文档写的，只作参考；“平均”仍是四个评测集的。", ""]
    if not keep_unmarked:
        out += ["“含没带标记的无据内容”一行按事先写下的规则删掉：任务八没有确认带标记的句子更常没有依据。", ""]
    out += ["### 人工（任务七：evidence 对 align 盲评，两次训练各取一半合起来判）", ""]
    report = human.get("task7")
    if not report or "mean" not in report:
        out += ["任务七还没标完，评分以后自动填进来。", ""]
    else:
        out += ["| | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
                "|---|" + "---|" * (len(DATASETS) + 1)]
        for title, a, b, gap in (("更好的一边：evidence / align", "better_evidence", "better_align",
                                  "preference_evidence_minus_align"),
                                 ("含无据内容的回答：evidence / align", "evidence_unsupported", "align_unsupported",
                                  "unsupported_align_minus_evidence")):
            cells = []
            for part in list(DATASETS) + ["mean"]:
                figures = report.get(part) or {}
                interval = (figures.get("intervals") or {}).get(gap)
                cells.append(f"{_num(_pct(figures.get(a)))} / {_num(_pct(figures.get(b)))}"
                             + (f"，差 {_num(_pct(figures.get(gap)), True)}{_ci([100 * v for v in interval]) if interval else ''}"
                                if figures.get(gap) is not None else ""))
            out.append(f"| {title} | " + " | ".join(cells) + " |")
        names = {"holds": "成立", "reversed": "反过来", "open": "不成立（区间含 0）"}
        verdicts = report.get("verdicts") or {}
        out += ["", "事先写下的判法（四个评测集的平均，区间不含 0 才算成立）：人工更偏好 evidence "
                + names.get(verdicts.get("preference_evidence_minus_align"), "—") + "；evidence 含无据内容的回答更少 "
                + names.get(verdicts.get("unsupported_align_minus_evidence"), "—") + "。", ""]
    out += ["- 第 16 步是我们的流水线评用它造的数据训出来的模型，天然偏向我们，只作佐证，以人工为准。",
            "- 三档行为对照我们可答性的两档 F1，就是表 1 的 F1_GR（我们的可答性），这里不重复。"]
    return out


def _pct(value):
    return None if value is None else 100 * value


def table3(data, human):
    out = ["## 表 3　标记的信息量：带标记 / 不带标记", "",
           "### 被所引文档支持的句子（TRUE，Trust-Score 打分用的判定，标记去掉后判；第 15 步的 3 个生成 seed 合计）", "",
           "| 行 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
           "|---|" + "---|" * (len(DATASETS) + 1)]
    figures, not_judged = {}, 0
    for training in MARK_ROWS:
        runs = data.seeds(training)
        if not runs:
            continue
        shares = {}
        for dataset in DATASETS:
            counts = [0] * 5
            for run in runs:
                for part in data.parts[training, run, dataset, "generated"]:
                    counts = [a + b for a, b in zip(counts, part.get("marks", [0] * 5))]
            not_judged += counts[4]
            shares[dataset] = (_ratio(counts[0], counts[1]), _ratio(counts[2], counts[3]), counts[1], counts[3])
        shares["mean"] = tuple(_mean_of_sets({d: shares[d][k] for d in DATASETS}) for k in (0, 1))
        figures[training] = {"true": shares}
        out.append(f"| {training} | " + " | ".join(f"{_num(shares[d][0])} / {_num(shares[d][1])}"
                                                    for d in list(DATASETS) + ["mean"]) + " |")
    out += ["", f"TRUE 判定不在缓存里、没有计入的句子：{not_judged} 句"
            + ("（去掉标记后的句子，打分时没有分出过同样的一句）。" if not_judged else "。"), "",
            "### 无据陈述的比例（第 16 步流水线，生成 seed 42）", "",
            "| 行 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
            "|---|" + "---|" * (len(DATASETS) + 1)]
    for training in MARK_ROWS:
        if not all((training, d) in data.step16 for d in DATASETS):
            continue
        shares = {d: (_ratio(data.step16[training, d]["marks"][0], data.step16[training, d]["marks"][1]),
                      _ratio(data.step16[training, d]["marks"][2], data.step16[training, d]["marks"][3]))
                  for d in DATASETS}
        shares["mean"] = tuple(_mean_of_sets({d: shares[d][k] for d in DATASETS}) for k in (0, 1))
        figures.setdefault(training, {})["step16"] = shares
        out.append(f"| {training} | " + " | ".join(f"{_num(shares[d][0])} / {_num(shares[d][1])}"
                                                    for d in list(DATASETS) + ["mean"]) + " |")
    out += ["", "evidence-shuffled 没有跑第 16 步，只有 TRUE 一种判法。", "",
            "### 人工（任务八：句子文档不完全支持的比例，部分或没有）", ""]
    part = (human.get("task8") or {}).get("sentences")
    if not part or "mean" not in part:
        out += ["任务八还没标完，评分以后自动填进来。"]
    else:
        out += ["| | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
                "|---|" + "---|" * (len(DATASETS) + 1)]
        cells = []
        for name in list(DATASETS) + ["mean"]:
            f = part.get(name) or {}
            interval = (f.get("intervals") or {}).get("not_supported_marked_minus_unmarked")
            cells.append(f"{_num(_pct(f.get('marked_not_supported')))} / {_num(_pct(f.get('unmarked_not_supported')))}"
                         + (f"，差 {_num(_pct(f['not_supported_marked_minus_unmarked']), True)}"
                            f"{_ci([100 * v for v in interval]) if interval else ''}"
                            if f.get("not_supported_marked_minus_unmarked") is not None else ""))
        out.append("| evidence 两次训练合起来 | " + " | ".join(cells) + " |")
        names = {"holds": "成立", "reversed": "反过来", "open": "不成立（区间含 0）"}
        out += ["", "事先写下的判法（四个评测集的平均，区间不含 0 才算成立）：标记有信息量 "
                + names.get(part.get("verdict"), "—") + "。"]
    return out, figures


def differences_section(point, intervals, data, keep_unmarked=True):
    out = ["## 差值", "",
           "每格是两次训练各比一次的平均，方括号是 95% 区间（每个评测集里按题配对重抽样）。"
           "↑↑：两次训练各自的区间都在 0 以上；↓↓：都在 0 以下；没有箭头：至少一次含 0。参照行不判。", ""]
    for measure, (title, source) in MEASURES.items():
        if measure == "unmarked" and not keep_unmarked:
            continue
        available = data.available(source)
        lines = []
        for group, comparisons in (("compare", COMPARE), ("reference", REFERENCE)):
            for x, y in comparisons:
                found, expected = pairs(x, y, available)
                if not found:
                    continue
                cells = []
                for dataset in list(DATASETS) + ["mean"]:
                    value = point.get((measure, x, y, "avg", dataset))
                    mark = ""
                    if group == "compare":
                        mark = MARKS[verdict([intervals.get((measure, x, y, n, dataset)) for n in range(len(found))],
                                             expected)]
                    cells.append(_num(value, True) + _ci(intervals.get((measure, x, y, "avg", dataset))) + mark)
                once = "（只比了一次）" if len(found) < expected else ""
                label = f"{x} − {y}{once}" if group == "compare" else f"参照：{x} − {y}"
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
                if len(found) > 1:
                    for n, (a, b) in enumerate(found):
                        lines.append(f"| 　{_training_name(a)} − {_training_name(b)} | " + " | ".join(
                            _num(point.get((measure, x, y, n, d)), True) + _ci(intervals.get((measure, x, y, n, d)))
                            for d in list(DATASETS) + ["mean"]) + " |")
        if lines:
            out += [f"### {title}", "", "| 比较 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
                    "|---|" + "---|" * (len(DATASETS) + 1)] + lines + [""]
    return out


def appendix(data, level):
    out = ["## 附录", ""]
    available = data.available("trust")
    if any(t in available for t in APPENDIX_ROWS):
        out += ["### evidence-shuffled 第 408 步（TRUST，温度 0.5）", ""]
        out += level_table(level, "trust_generated", list(APPENDIX_ROWS), available, APPENDIX_ROWS)
        out += level_table(level, "trust_stripped", list(APPENDIX_ROWS), available,
                           {k: v + "，去掉标记和缺答句后" for k, v in APPENDIX_ROWS.items()})[2:] + [""]
    low = sorted({float(_RUN.match(run)[1]) for (_, run) in data.runs} - {data.temperature})
    for temperature in low:
        out += [f"### 温度 {temperature:g}（TRUST，原样 / 去掉后；每行一次训练、一个生成 seed）", "",
                "| 行 | " + " | ".join(NAMES[d] for d in list(DATASETS) + ["mean"]) + " |",
                "|---|" + "---|" * (len(DATASETS) + 1)]
        for training in sorted({t for (t, _) in data.runs}):
            runs = data.seeds(training, temperature)
            if not runs:
                continue
            cells = {}
            for variant in ("generated", "stripped"):
                found = {d: _mean([trust_scores(data.cols[training, run, d, variant],
                                                data.base[d] if data.base else None)["TRUST"] for run in runs])
                         for d in DATASETS}
                found["mean"] = _mean_of_sets(found)
                cells[variant] = found
            out.append(f"| {training} | " + " | ".join(f"{_num(cells['generated'][d])} / {_num(cells['stripped'][d])}"
                                                        for d in list(DATASETS) + ["mean"]) + " |")
        out.append("")
    return out


def check_lines(data):
    worst = max((abs(v) for _, diffs in data.checks for k, v in diffs.items() if k != "answered_num"), default=0.0)
    out = ["## 核对", "",
           f"- 按题重算的 {len(data.checks)} 个打分结果和 trust_eval 自己的结果比：TRUST、F1_GR、F1_AC、F1_GC "
           f"最大差 {worst:.2e}，作答条数都相同；TRUE 判定不在缓存里的 {data.true.missing} 次。"]
    if data.unscored:
        out.append(f"- 没有打分结果、没用的生成：{', '.join(data.unscored)}")
    if data.ours_conflicts:
        out.append(f"- 第 16 步各行记下的评测侧可答性有 {data.ours_conflicts} 处不一致。")
    return out


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"],
                        help="scripts/evaluation/trust_score.py output directories; a later one replaces a row's runs")
    parser.add_argument("--models", default="outputs_label_models", help="step 16's output directory")
    parser.add_argument("--annotation", default="annotation", help="where the annotation score files are")
    parser.add_argument("--out-dir", default="outputs_table")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--drop", metavar="FILE", help="leave out the evaluation questions this jsonl lists (eval_id)")
    which.add_argument("--only", metavar="FILE", help="keep only the evaluation questions this jsonl lists")
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)

    data = Data(cfg, args.trust, args.models, os.path.join(args.out_dir, "items"), split)
    if not data.cols:
        print(f"{' '.join(args.trust)} 下没有找到打过分的生成结果。", file=sys.stderr)
        return 1
    bad = [(name, {k: round(v, 6) for k, v in diffs.items() if abs(v) > TOLERANCE})
           for name, diffs in data.checks if any(abs(v) > TOLERANCE for v in diffs.values())]
    if bad:
        print("按题重算的结果和 trust_eval 的不一样，不出表：", file=sys.stderr)
        for name, diffs in bad[:20]:
            print(f"  {name}: {diffs}", file=sys.stderr)
        return 1
    human = {}
    for name, path in (("task5", "eval_records/eval_score.json"), ("task7", "models_compare/models_score.json"),
                       ("task8", "marks_check/marks_score.json")):
        if os.path.exists(os.path.join(args.annotation, path)):
            human[name] = _json(os.path.join(args.annotation, path))

    base, subset = None, []
    if args.drop or args.only:
        try:
            base = question_weights(data, args.drop or args.only, keep=bool(args.only))
        except ValueError as err:
            print(err, file=sys.stderr)
            return 1
        data.base = base
        kept = {d: sum(base[d]) for d in DATASETS}
        subset = [f"{'去掉' if args.drop else '只留'} `{args.drop or args.only}` 列的评测题，按题算的数只用留下的题："
                  + "，".join(f"{NAMES[d]} {kept[d]} / {len(base[d])} 题" for d in DATASETS)
                  + "。表 3 和人工标注的数仍是全部题的。", ""]
    point, level = differences(data, base, every_row=True)
    intervals = resample(data, args.resamples, args.seed, base) if args.resamples else {}
    third, mark_figures = table3(data, human)
    lines = (["# 主表（第 17 步）", "",
              (f"区间按题配对重抽样 {args.resamples} 次（seed {args.seed}）。" if args.resamples else "没有算区间。")
              + "由 `scripts/evaluation/main_table.py` 生成，不要手改。", ""] + subset
             + table1(data, level, human) + [""] + table2(data, level, human) + [""] + third + [""]
             + differences_section(point, intervals, data, marks_verdict(human) in (None, "holds"))
             + appendix(data, level) + check_lines(data))
    os.makedirs(args.out_dir, exist_ok=True)
    _write(os.path.join(args.out_dir, "main_table.md"), "\n".join(lines) + "\n")

    def keyed(found):
        return {"|".join(map(str, key)): value for key, value in found.items()}
    _write(os.path.join(args.out_dir, "main_table.json"), json.dumps({
        "settings": {"trust": args.trust, "models": args.models, "temperature": data.temperature,
                     "seeds": {t: data.seeds(t) for t in sorted(data.available("trust"))},
                     "step16": sorted(data.available("step16")), "resamples": args.resamples, "seed": args.seed,
                     "drop": args.drop, "only": args.only,
                     "questions": {d: sum(base[d]) if base else len(data.index[d]) for d in DATASETS}},
        "levels": keyed(level), "differences": keyed(point), "intervals": keyed(intervals),
        "marks": mark_figures, "human": sorted(human), "checks": dict(data.checks),
        "true_missing": data.true.missing}, indent=1, ensure_ascii=False))
    print("\n".join(lines))
    print(f"\n-> {os.path.join(args.out_dir, 'main_table.md')}，{os.path.join(args.out_dir, 'main_table.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
