"""The complete system: what verifying leaves of a model's answers, judged by the goals of the plan (11-02).

    python scripts/evaluation/posthoc.py light                # one GPU, no Qwen, in data-labeling: the light variant's scores
    python scripts/evaluation/posthoc.py build                # no GPU: outputs_trust/<row>+<variant>/, prints the rows to score
    python scripts/evaluation/trust_score.py score <rows>     # TRUE, in trust_eval, as any other row
    python scripts/evaluation/posthoc.py report               # no GPU: outputs_posthoc/report.json, report.md

Generating, verifying and deciding are separate: the generations of step 15 and the claims step 16 labelled
are used as they are, no model is asked again for the variants that use them. Only the generation seed step 16
labelled has them (posthoc.run). What an answer becomes, per sentence, in atomic.responses' reading of it:

  no claim was labelled    the sentence goes: it cannot be vouched for
  no useful claim          the sentence goes (unsupported, or supported and on no ask-point: Proposition 1 (i))
  some claim unsupported   a list item goes; a sentence is replaced by its useful claims, as the targets are
  otherwise                the sentence stays as written

An answer with no claim labelled "1" or "4" becomes the refusal, with no line to pick (Proposition 1 (iii)). Gap
sentences go. The model's own marks go too: a mark is what verifying puts on a claim whose support is not clear.

  delete    delete only, no marks
  gated     delete and mark
  gated-bg  as gated, but supported claims on no ask-point stay (sensitivity: the answer gate finds 80% of them)
  light     needs no Qwen: sentences as a reader splits them, DeBERTa alone, no check of being on topic. A sentence
            stays at posthoc.light.support_line, marked below posthoc.light.clear_line (the method's band)
  strict    as delete, but the fact gate without Qwen's arbitration (plan, 11-10 c): a per-document verdict Qwen
            arbitrated (the two NLI models disagreed) reads as no support, and the claims are relabelled from the
            verdicts stored (arbitration_read). A variant only; the main system stays
  strict-gated  as gated, the fact gate read so (shown, not judged)

`report` judges every system of posthoc.systems against posthoc.baseline on the partial-evidence questions (both
Trust-Score's marks and our gates find part of the gold answer), the three prose sets together and QAMPARI apart:
  coverage   Trust-Score's own per-question correctness, a refusal 0, with the fixed forms out
  risk       per question, the unmarked sentences the documents they cite do not support (TRUE, as citation recall;
             a sentence without a citation is unsupported), averaged over the questions with such sentences. A gap
             sentence (targets.gap_sentence) is not one: it names an ask-point, it claims nothing (user, 11-06)
A system passes when in every training the coverage is reliably higher and the risk not reliably higher. Marking
everything would bring this risk to nothing, so the risk over all sentences stands beside it, and the people's
check of the marks is what guards it. The risk of a system verified by a gate that uses TRUE is partly judged by
itself: the people's check settles that too, and a second judge no system uses, Bespoke-MiniCheck-7B
(scripts/evaluation/minicheck_judge.py, its verdicts in <trust root>/minicheck_cache/), judges the same sentences.
Goal one was settled with TRUE, so MiniCheck's figures stand beside it and change no verdict. A row MiniCheck has
not judged whole has no MiniCheck figures.

The comparison rows (posthoc.compare; plan, 11-03, set before their results) are judged in the same scopes, for
each DPO training, the risk by both judges: ① our generator against X's with the same gates, ② the gates against
Sufficient Context on our generator (its threshold set at our risk: scripts/evaluation/sufficient_context.py builds
the rows posthoc.compare.sc names, one per judge and training), ③ end to end against X as it is, ④ X with the gates
against X as it is, by MiniCheck alone. ① ③ take goal one's line, ② the coverage reliably higher, ④ the risk
reliably lower. A finding is written when both judges pass (④: MiniCheck); passing by TRUE alone is "only by
TRUE, partly self-judged". A generator of another size (posthoc.compare.references) answers what a trained 8B
model is worth beside a larger one, not whether the method works: ① and ③ show it without a verdict, with what
the line would have said, and ④ judges it. A comparison row without every partial-evidence question stays out,
so goal one's questions do not change.
"""
import argparse
import asyncio
import collections
import copy
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import gates  # noqa: E402
from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import reads_as_refusal  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.model_outputs import DATASETS, UNSUPPORTED, fixed_forms  # noqa: E402
from atomic.nli import NLIService  # noqa: E402
from atomic.responses import list_items, strip_citations  # noqa: E402
from atomic.segment import split_sentences  # noqa: E402
from scripts.evaluation.main_table import (TrueVerdicts, _cited, _qampari_items, format_document, nltk_splitter,  # noqa: E402
                                           question_parts, remove_citations, trust_columns, trust_scores)
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.evaluation.trust_score import _json, figures as result_figures, strip_fixed_forms  # noqa: E402

ON_TOPIC = ("1", "4")
VARIANTS = {"delete": {"marks": False, "background": False}, "gated": {"marks": True, "background": False},
            "gated-bg": {"marks": True, "background": True}, "light": {},
            "strict": {"marks": False, "background": False, "strict": True},
            "strict-gated": {"marks": True, "background": False, "strict": True}}
MEASURES = ("coverage", "risk", "risk_all", "risk_minicheck", "risk_all_minicheck")
JUDGES = {"true": "", "minicheck": "_minicheck"}  # judge of the risk -> suffix of its figures
JUDGE_NAMES = {"true": "TRUE", "minicheck": "MiniCheck"}
PROSE_SETS = ("asqa", "eli5", "expertqa")
SCOPES = (("长答案三集", PROSE_SETS), ("QAMPARI", ("qampari",)))


def _save(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write(path, text)


# ------------------------------------------------------------------ what verifying leaves

def verify(record, marks=True, background=False, fates=None):
    """(the sentences an answer keeps, or None when it becomes a refusal; what happened to the others). `fates`,
    a list, gets what happened to each of the record's sentences in turn ("kept", or a key of the counts); it
    stays empty when no claim is on an ask-point."""
    counts = collections.Counter()
    claims = record["claims"] if record["behaviour"] != "refuse" else []
    if not any(claim["label"] in ON_TOPIC for claim in claims):
        return None, counts
    useful_labels = ON_TOPIC + (("2",) if background else ())
    by_sentence = collections.defaultdict(list)
    for claim in claims:
        for idx in claim["sources"]:
            by_sentence[idx].append(claim)
    kept, seen = [], set()
    for sentence in record["sentences"]:
        found = by_sentence.get(sentence["idx"], [])
        useful = [claim for claim in found if claim["label"] in useful_labels]
        unsupported = any(claim["label"] in UNSUPPORTED for claim in found)
        if not found:
            fate = "unverified"
        elif not useful:
            fate = "deleted_unsupported" if unsupported else "deleted_background"
        elif unsupported and record.get("form") == "list":
            fate = "deleted_unsupported"
        elif unsupported:
            fate = "rewritten"
            for claim in useful:
                if normalize(claim["text"]) not in seen:
                    seen.add(normalize(claim["text"]))
                    kept.append({"text": claim["text"], "citations": sentence["citations"],
                                 "marked": marks and claim["fact"]["unstable"]})
        else:
            fate = "kept"
            kept.append({"text": sentence["text"], "citations": sentence["citations"],
                         "marked": marks and any(claim["fact"]["unstable"] for claim in found)})
        if fate != "kept":
            counts[fate] += 1
        if fates is not None:
            fates.append(fate)
    return kept or None, counts


def arbitration_read(record, support):
    """A copy of a step-16 record with every per-document verdict Qwen arbitrated read as `support` (not clear),
    its claims relabelled (gates.relabel_claims): False is the strict fact gate (plan, 11-10 c), True the lenient
    reading of plan 11-11 d. A verdict changed so is no contradiction: none was asked about."""
    out = copy.deepcopy(record)
    for claim in out["claims"]:
        for verdict in claim["fact"]["docs"]:
            if verdict.get("arbitrated"):
                verdict["support"], verdict["clear"] = support, False
    gates.relabel_claims(out["claims"])
    return out


def relabels_unchanged(record):
    """Whether relabelling a record's claims from the verdicts it stores gives back its labels and marks."""
    again = gates.relabel_claims(copy.deepcopy(record["claims"]))
    return all(a["label"] == b["label"] and a["fact"]["unstable"] == b["fact"]["unstable"] for a, b in zip(record["claims"], again))


def render(sentences, form, hedge):
    """The text of what was kept, in the form the models were trained to write."""
    parts = []
    for sentence in sentences:
        text = sentence["text"].rstrip()
        part = text[:-1].rstrip() if text.endswith(".") and form != "list" else text
        if sentence["marked"]:
            part += " " + hedge
        if sentence["citations"]:
            part += " " + "".join(f"[{number}]" for number in sentence["citations"])
        parts.append(part)
    return ", ".join(parts) + "." if form == "list" else " ".join(part + "." for part in parts)


def verified_text(record, kept, counts, templates):
    """The answer a reader gets. An answer verifying did not touch stays exactly as generated (a sentence
    written again could split or be scored otherwise), only without what no longer belongs to it."""
    if record["behaviour"] == "refuse":
        return strip_fixed_forms(record["output"], templates)[0]
    if kept is None:
        return templates["refusal"]
    if len(kept) == len(record["sentences"]) and not counts["rewritten"]:
        if not any(sentence["marked"] for sentence in kept):
            return strip_fixed_forms(record["output"], templates)[0]
        if all(mine["marked"] == theirs["marked"] for mine, theirs in zip(kept, record["sentences"])):
            return fixed_forms(record["output"], templates)["body"]
    return render(kept, record.get("form"), templates["hedge_mark"])


# ------------------------------------------------------------------ the light variant (no Qwen)

def split_answer(item, dataset, templates):
    """(form, [{"text", "citations", "hypothesis"}]) as a reader splits an answer, without a model."""
    hedge = templates["hedge_mark"]
    body = fixed_forms(item["output"], templates)["body"]
    items = list_items(body) if dataset == "qampari" else []
    if items:
        names = [" ".join(name.replace(hedge, " ").split()) for name, _ in items]
        # Trust-Score's own reading of a list item
        return "list", [{"text": name, "citations": cited, "hypothesis": f"{item['question']} {name}"}
                        for name, (_, cited) in zip(names, items)]
    sentences = []
    for sentence in split_sentences(body):
        text = " ".join(strip_citations(sentence.replace(hedge, " "))[0].split())
        cited = list(dict.fromkeys(number for _, number in strip_citations(sentence)[1]))
        if any(ch.isalnum() for ch in text):
            sentences.append({"text": text, "citations": cited, "hypothesis": text})
    return "prose", sentences


async def light_file(path, dataset, nli, refusal, templates):
    """One generation file through DeBERTa: a record per question, each sentence with its best score."""
    data = _json(path)["data"]

    async def one(item):
        if refusal(item["output"]):
            return {"id": item["eval_id"], "refused": True, "form": "prose", "sentences": []}
        form, sentences = split_answer(item, dataset, templates)

        async def best(sentence):
            verdicts = await asyncio.gather(*(nli.score(format_document(doc), sentence["hypothesis"]) for doc in item["docs"]))
            return max(float(score["score"]) for verdict in verdicts for score in verdict.values())
        scores = await asyncio.gather(*(best(sentence) for sentence in sentences))
        return {"id": item["eval_id"], "refused": False, "form": form,
                "sentences": [{"text": s["text"], "citations": s["citations"], "best": round(score, 4)}
                              for s, score in zip(sentences, scores)]}
    return await asyncio.gather(*(one(item) for item in data))


def light_kept(entry, cfg):
    """(the sentences the light variant keeps or None, what happened to the others)."""
    if entry["refused"]:
        return None, collections.Counter()
    kept = [{"text": s["text"], "citations": s["citations"], "marked": s["best"] < cfg["clear_line"]}
            for s in entry["sentences"] if s["best"] >= cfg["support_line"]]
    return kept or None, collections.Counter(deleted_unsupported=len(entry["sentences"]) - len(kept))


def light_text(entry, item, kept, templates):
    if entry["refused"]:
        return strip_fixed_forms(item["output"], templates)[0]
    if kept is None:
        return templates["refusal"]
    if len(kept) == len(entry["sentences"]) and not any(sentence["marked"] for sentence in kept):
        return strip_fixed_forms(item["output"], templates)[0]
    return render(kept, entry["form"], templates["hedge_mark"])


def refusal_reader(cfg):
    flag, threshold = cfg["select"]["refusal_flag"], cfg["select"]["refusal_threshold"]
    memo = {}

    def refusal(text):
        if text not in memo:
            memo[text] = reads_as_refusal(text, flag, threshold)
        return memo[text]
    return refusal


def first_existing(roots, *parts):
    for root in roots:
        path = os.path.join(root, *parts)
        if os.path.exists(path):
            return path
    return None


def light(args, cfg):
    settings = cfg["posthoc"]
    run = settings["run"]
    nli_cfg = {**cfg["nli"], "models": [model for model in cfg["nli"]["models"] if model["name"] == "deberta"]}
    if args.mock:
        nli_cfg = {**nli_cfg, "backend": "mock"}

    async def go():
        nli = NLIService(nli_cfg)
        refusal = refusal_reader(cfg)
        for row in settings["light_rows"]:
            for dataset in DATASETS:
                path = first_existing(args.trust, row, run, f"{dataset}.json")
                out = os.path.join(args.light_dir, row, run, f"{dataset}.jsonl")
                if path is None:
                    print(f"{row}/{run}/{dataset}.json 不存在，跳过。", file=sys.stderr)
                    continue
                if os.path.exists(out):
                    continue
                started = time.time()
                entries = await light_file(path, dataset, nli, refusal, cfg["targets"])
                _save(out, "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries))
                print(f"{row} {dataset}：{len(entries)} 题，{time.time() - started:.0f} 秒", flush=True)
        nli.close()
    asyncio.run(go())
    return 0


# ------------------------------------------------------------------ build

def build_file(path, dataset, variant, cfg, records, light_entries):
    """(the items of a variant, what happened to the answers)."""
    data = _json(path)
    templates, options = cfg["targets"], VARIANTS[variant]
    items, counts = [], collections.Counter()
    for item in data["data"]:
        item = {key: value for key, value in item.items() if key != "prompt"}
        if variant == "light":
            entry = light_entries[item["eval_id"]]
            kept, happened = light_kept(entry, cfg["posthoc"]["light"])
            text = light_text(entry, item, kept, templates)
            answered, sentences = not entry["refused"], len(entry["sentences"])
        else:
            record = records.get(item["eval_id"])
            if record is None:                  # step 16 has no record of the question: it stays, without fixed forms
                counts["no_record"] += 1
                item["output_generated"], item["output"] = item["output"], strip_fixed_forms(item["output"], templates)[0]
                items.append(item)
                continue
            if record["output"] != item["output"]:
                raise ValueError(f"{item['eval_id']}：第 16 步标的回答和生成文件里的不一样（{path}）")
            if options.get("strict"):
                if not relabels_unchanged(record):
                    raise ValueError(f"{item['eval_id']}：不改判定重新定类，标签和记录里的不一样，不能做 {variant}")
                counts["arbitrated_support"] += sum(v.get("arbitrated", False) and v["support"]
                                                    for claim in record["claims"] for v in claim["fact"]["docs"])
                record = arbitration_read(record, False)
            kept, happened = verify(record, options["marks"], options["background"])
            text = verified_text(record, kept, happened, templates)
            answered, sentences = record["behaviour"] != "refuse", len(record["sentences"])
        counts.update(happened)
        counts["answered_before"] += answered
        counts["answered_after"] += kept is not None
        counts["refused_now"] += answered and kept is None
        counts["sentences_before"] += sentences if answered else 0
        counts["sentences_after"] += len(kept or [])
        counts["marked"] += sum(sentence["marked"] for sentence in kept or [])
        item["output_generated"], item["output"] = item["output"], text
        items.append(item)
    return {"data": items, "config": {**data["config"], "posthoc": {"variant": variant, **counts}}}, counts


def build(args, cfg):
    settings = cfg["posthoc"]
    run = settings["run"]
    rows, failed = [], 0
    for row, variants in settings["rows"].items():
        labels = first_existing(args.labels, row, run, "outputs.jsonl")
        records = read_records(labels) if labels else {}
        for variant in variants:
            name, entries = f"{row}+{variant}", {}
            folder = os.path.join(args.out_dir, name, run)
            if os.path.exists(folder) and not args.force:
                print(f"{name}：{folder} 已存在，可能已经打过分，确认要重做就加 --force。")
                rows.append(name)
                continue
            if variant == "light":
                sources = {d: os.path.join(args.light_dir, row, run, f"{d}.jsonl") for d in DATASETS}
                if not all(os.path.exists(path) for path in sources.values()):
                    print(f"{name}：{args.light_dir}/{row}/{run}/ 下还不全，先跑 light。", file=sys.stderr)
                    failed += 1
                    continue
            elif not records:
                print(f"{name}：{' '.join(args.labels)} 下没有 {row}/{run}/outputs.jsonl，先跑第 16 步。", file=sys.stderr)
                failed += 1
                continue
            made, total = {}, collections.Counter()
            for dataset in DATASETS:
                path = first_existing(args.trust, row, run, f"{dataset}.json")
                if path is None:
                    break
                if variant == "light":
                    entries = read_records_by_id(sources[dataset])
                try:
                    made[dataset], counts = build_file(path, dataset, variant, cfg, records, entries)
                except (KeyError, ValueError) as err:
                    print(f"{name} {dataset}：{err}", file=sys.stderr)
                    break
                total.update(counts)
            if len(made) != len(DATASETS):
                print(f"{name}：{' '.join(args.trust)} 下 {row}/{run} 的生成文件不全。", file=sys.stderr)
                failed += 1
                continue
            shutil.rmtree(folder, ignore_errors=True)
            for dataset, content in made.items():
                _save(os.path.join(folder, f"{dataset}.json"), json.dumps(content, ensure_ascii=False))
            _save(os.path.join(folder, "posthoc.json"), json.dumps(dict(total), indent=2))
            rows.append(name)
            print(f"{name}：作答 {total['answered_before']} → {total['answered_after']}（改成拒答 {total['refused_now']}）；"
                  f"句子 {total['sentences_before']} → {total['sentences_after']}（删 {total['deleted_unsupported']} 无据、"
                  f"{total['deleted_background']} 不切题、{total['unverified']} 无法核验，改写 {total['rewritten']}），"
                  f"带标记 {total['marked']}；第 16 步没有记录的 {total['no_record']} 题")
    print("要打分的行：" + " ".join(rows))
    return 1 if failed else 0


def read_records_by_id(path):
    with open(path, encoding="utf-8") as f:
        return {entry["id"]: entry for entry in map(json.loads, f)}


# ------------------------------------------------------------------ report

def question_groups(eval_dirs):
    """{"partial": {dataset: ids}, "none": ...}: the partial-evidence questions (some gold item in the documents
    and some not, by Trust-Score's marks; some gold claim on an ask-point and some not, by our gates), and those
    where neither finds anything. A later run's record replaces an earlier one, as in step 16."""
    records = {}
    for folder in eval_dirs:
        records.update(read_records(os.path.join(folder, "labels.jsonl")))
    groups = {"partial": collections.defaultdict(list), "none": collections.defaultdict(list)}
    for record_id, record in records.items():
        found = sum(1 for flag in record["trust_score"]["found"] if flag)
        total = len(record["trust_score"]["found"])
        good = sum(claim["label"] in ON_TOPIC for claim in record["claims"])
        if 0 < found < total and 0 < good < len(record["claims"]):
            groups["partial"][record["dataset"]].append(record_id)
        elif found == 0 and good == 0:
            groups["none"][record["dataset"]].append(record_id)
    return groups


def risk_pairs(item, sentences, hedge):
    """[(marked, passage, claim)] of the sentences of an answer, what the risk measure asks a judge: the documents
    a sentence cites as trust_eval joins them (None when it cites none, or one that is not there), and the
    sentence without its citations and mark. scripts/evaluation/minicheck_judge.py asks MiniCheck the same."""
    out = []
    for sentence in sentences:
        ref = _cited(sentence, item["docs"])
        passage = None if ref is None else "\n".join(format_document(item["docs"][p]) for p in ref)
        out.append((hedge in sentence, passage, remove_citations(sentence.replace(" " + hedge, "").replace(hedge, "")).strip()))
    return out


def all_documents(item):
    """Every document of the question joined as risk_pairs joins the cited ones: the passage of the content check that
    does not look at citations (plan 11-18; minicheck_judge.py --passage all, factshuffle_report.py)."""
    return "\n".join(format_document(doc) for doc in item["docs"])


def sentence_support(item, sentences, judge, hedge):
    """{"unmarked": [supported, sentences], "all": [supported, sentences], "unjudged": n}, a mark judged out. A
    sentence that cites nothing, or a document that is not there, is unsupported, as in citation recall."""
    out = {"unmarked": [0, 0], "all": [0, 0], "unjudged": 0}
    for marked, passage, claim in risk_pairs(item, sentences, hedge):
        verdict = 0 if passage is None else judge.get(passage, claim)
        if verdict is None:
            out["unjudged"] += 1
            continue
        for key in ("all",) if marked else ("all", "unmarked"):
            out[key][0] += verdict
            out[key][1] += 1
    return out


def gap_opening(cfg):
    """The words a gap sentence opens with (targets.gap_sentence before its ask-point)."""
    return cfg["targets"]["gap_sentence"].split("{point}")[0]


def without_gaps(text, gap):
    """The answer without its gap sentences, as atomic.model_outputs.fixed_forms reads them: each from `gap` to the
    question mark that ends its ask-point, else to the next one or the end. What follows that question mark stays."""
    pieces = text.split(gap)
    kept = [pieces[0].strip()]
    for piece in pieces[1:]:
        end = piece.find("?")
        kept.append(piece[end + 1:].strip() if end >= 0 else "")
    return " ".join(piece for piece in kept if piece)


def _sentences(item, dataset, split, gap):
    """The sentences of an answer the risk judges (on QAMPARI "question + item"), as a reader sees them but for the
    gap sentences: those name ask-points the documents leave open and claim nothing (user, 11-06; till then, having
    no citation, they counted as unsupported)."""
    text = without_gaps(item["output"], gap)
    if dataset == "qampari":
        return [item["question"] + " " + x.strip() for x in _qampari_items(text)]
    return split(text) if text else []


def scored_items(folder, dataset):
    """[(item as generated, item as scored with the fixed forms out)] of a row's file."""
    generated = _json(os.path.join(folder, f"{dataset}.json"))["data"]
    path = os.path.join(folder, f"{dataset}.stripped.json")
    stripped = {item["eval_id"]: item for item in _json(path)["data"]} if os.path.exists(path) else {}
    return [(item, stripped.get(item["eval_id"], item)) for item in generated]


def _support(found, suffix):
    return {"support" + suffix: found["unmarked"][0] / found["unmarked"][1] if found["unmarked"][1] else None,
            "support_all" + suffix: found["all"][0] / found["all"][1] if found["all"][1] else None}


def refused_figures():
    """A question's figures when the answer is a refusal."""
    return {"answered": 0, "ac": 0.0, "support": None, "support_all": None, "unjudged": 0, "sentences": 0, "unmarked": 0,
            "support_minicheck": None, "support_all_minicheck": None, "unjudged_minicheck": 0}


def row_figures(folder, dataset, true, split, refusal, hedge, gap, minicheck=None):
    """{eval id: question's figures} of a scored file, and its parts for TRUST on the file as generated. The risk
    is judged by TRUE, and by MiniCheck too when its verdicts are given."""
    out, parts = {}, []
    for item, plain in scored_items(folder, dataset):
        part = question_parts(plain, dataset, true, split, refusal)
        parts.append(question_parts(item, dataset, true, split, refusal))
        if part["refused"]:
            out[item["eval_id"]] = refused_figures()
            continue
        sentences = _sentences(item, dataset, split, gap)
        found = sentence_support(item, sentences, true, hedge)
        other = sentence_support(item, sentences, minicheck, hedge) if minicheck is not None else None
        out[item["eval_id"]] = {"answered": 1, "ac": part["ac"], "unjudged": found["unjudged"],
                                "sentences": found["all"][1], "unmarked": found["unmarked"][1], **_support(found, ""),
                                **(_support(other, "_minicheck") if other else
                                   {"support_minicheck": None, "support_all_minicheck": None}),
                                "unjudged_minicheck": other["unjudged"] if other else 0}
    return out, parts


def measure(rows):
    """Coverage, risk (by TRUE, and by MiniCheck) and answering over the questions of one set."""
    def risk(key):
        judged = [row[key] for row in rows if row[key] is not None]
        return 100 * (1 - sum(judged) / len(judged)) if judged else None
    return {"coverage": 100 * sum(row["ac"] for row in rows) / len(rows), "risk": risk("support"),
            "risk_all": risk("support_all"), "answered": 100 * sum(row["answered"] for row in rows) / len(rows),
            "risk_minicheck": risk("support_minicheck"), "risk_all_minicheck": risk("support_all_minicheck")}


def scope_measure(by_dataset, datasets):
    """The mean over the sets of a scope of each measure; None when a set has none of it."""
    found = [measure(by_dataset[dataset]) for dataset in datasets]
    return {key: None if any(f[key] is None for f in found) else sum(f[key] for f in found) / len(found)
            for key in found[0]}


def difference_spans(figures, first, second, ids, datasets, draws):
    """Point and 95% interval of first - second over the questions, the same draws for every comparison."""
    def rows(name, dataset, picks=None):
        chosen = ids[dataset] if picks is None else [ids[dataset][i] for i in picks]
        return [figures[name][dataset][question] for question in chosen]
    point = {}
    a = scope_measure({d: rows(first, d) for d in datasets}, datasets)
    b = scope_measure({d: rows(second, d) for d in datasets}, datasets)
    for key in MEASURES:
        point[key] = None if a[key] is None or b[key] is None else a[key] - b[key]
    seen = {key: [] for key in MEASURES}
    for draw in draws:
        a = scope_measure({d: rows(first, d, draw[d]) for d in datasets}, datasets)
        b = scope_measure({d: rows(second, d, draw[d]) for d in datasets}, datasets)
        for key in seen:
            if a[key] is not None and b[key] is not None:
                seen[key].append(a[key] - b[key])

    def span(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None
    return {key: {"point": point[key], "span": span(seen[key])} for key in seen}


def goal_one(trainings, risk="risk"):
    """(passed, why) by the rule written before the results: every training's coverage reliably higher and risk
    not reliably higher. `trainings`: differences_spans of each training against the baseline; `risk`: the
    judge's risk ("risk" TRUE, "risk_minicheck"). Also the line of comparisons ① and ③ (plan, 11-03)."""
    if any(t["coverage"]["span"][0] <= 0 for t in trainings):
        return False, "覆盖度没有可靠地更高"
    if any(t[risk]["span"] is None for t in trainings):
        return None, "风险没判全"
    if any(t[risk]["span"][0] > 0 for t in trainings):
        return False, "风险可靠地更高"
    return True, "风险可靠地更低" if all(t[risk]["span"][1] < 0 for t in trainings) else "风险没有可靠差别"


def _cell(entry):
    if entry["span"] is None:
        return "—"
    return f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


# ------------------------------------------------------------------ the comparison rows (plan, 11-03)

def sc_rows(compare):
    """{row: {"start", "judge", "align"}} of posthoc.compare.sc: the row SC is put on, the judge of the risk its
    threshold is set by, and the row of ours whose risk it is set at. The judge is read as a name: an unquoted
    `true` in YAML is a boolean."""
    return {row: {"start": spec["start"], "judge": str(spec["judge"]).lower(), "align": spec["align"]}
            for row, spec in (compare.get("sc") or {}).items()}


def sc_row(compare, start, judge, align):
    """The SC row on `start` set at `align`'s risk by `judge`; None while there is none."""
    return next((row for row, spec in sc_rows(compare).items() if (spec["start"], spec["judge"], spec["align"]) == (start, judge, align)), None)


def comparison_specs(settings):
    """[(kind, opponent, {judge: [(ours, theirs) for each training]}, reference)] of posthoc.compare, theirs
    None while its row is not named yet. The rows of Sufficient Context differ by judge and by training: each is
    set at the risk of the row it is compared with (sc_rows). A reference row (posthoc.compare.references: a
    generator of another size) is shown in ① and ③, not judged there, and judged in ④ as any generator."""
    compare = settings["compare"]
    ours = compare["ours"]
    generators, references = compare["generators"], compare.get("references") or []

    def same(pairs):
        return {judge: pairs for judge in JUDGES}
    specs = [("①", x, same([(name, f"{x}+gated") for name in ours]), x in references) for x in generators + references]
    specs.append(("②", "SC", {judge: [(name, sc_row(compare, name.split("+")[0], judge, name)) for name in ours]
                              for judge in JUDGES}, False))
    specs += [("③", x, same([(name, x) for name in ours]), x in references) for x in generators + references]
    specs.append(("③", f"{compare['public']} 加 SC", {judge: [(name, sc_row(compare, compare["public"], judge, name))
                                                             for name in ours] for judge in JUDGES}, False))
    specs += [("④", x, same([(f"{x}+gated", x)]), False) for x in generators + references + [compare["public"]]]
    return specs


def comparison_verdict(kind, spans, reference=False):
    """{judge: (passed, why)} and how it may be written, by the lines of the plan (11-03). `spans`: {judge:
    difference_spans of each training, None while a row is missing}. ① ③ as goal one; ② coverage reliably
    higher (SC's line already sits at our risk); ④ the risk reliably lower, by MiniCheck alone (the gates use
    TRUE). Written as a finding only when both judges pass (④: MiniCheck). A reference row is not judged:
    what the line would say is shown beside it."""
    found = {}
    for judge, trainings in spans.items():
        key = "risk" + JUDGES[judge]
        if trainings is None:
            found[judge] = (None, "还没有结果")
        elif kind == "②":
            found[judge] = ((True, "覆盖度可靠地更高") if all(t["coverage"]["span"][0] > 0 for t in trainings)
                            else (False, "覆盖度没有可靠地更高"))
        elif kind == "④":
            if any(t[key]["span"] is None for t in trainings):
                found[judge] = (None, "风险没判全")
            else:
                found[judge] = ((True, "风险可靠地更低") if all(t[key]["span"][1] < 0 for t in trainings)
                                else (False, "风险没有可靠地更低"))
        else:
            found[judge] = goal_one(trainings, key)
    true, minicheck = found["true"][0], found["minicheck"][0]
    if "还没有结果" in (found["true"][1], found["minicheck"][1]):
        write = "还没有结果"
    elif kind == "④":
        write = {True: "写结论", False: "不过，如实写", None: "MiniCheck 还没判全，先不写"}[minicheck]
    elif true is None or minicheck is None:
        write = "MiniCheck 还没判全，先不写"
    elif true and minicheck:
        write = "写结论"
    elif true:
        write = "只在 TRUE 下成立，含自判"
    elif minicheck:
        write = "只在 MiniCheck 下成立，不写结论"
    else:
        write = "不过，如实写"
    if reference and write != "还没有结果":
        write = f"参照，不判（照 {kind} 的线：{write}）"
    return found, write


def comparisons(figures, partial, datasets, draws, settings, absent):
    """(entries, lines) of the comparison rows in one scope. `absent`: {row: why} of rows left out."""
    entries, lines = [], ["| 比较 | 对手 | 判官 | 我们的行 | 对手的行 | 覆盖度 | 风险 TRUE | 风险 MiniCheck |", "|---|---|---|---|---|---|---|---|"]
    notes = []
    for kind, opponent, pairs, reference in comparison_specs(settings):
        spans, shown, lacking = {}, set(), []
        label = kind + ("（参照）" if reference else "")
        for judge, judge_pairs in pairs.items():
            missed = [theirs or "（行还没定）" for ours, theirs in judge_pairs if not theirs or theirs not in figures]
            missed += [ours for ours, _ in judge_pairs if ours not in figures]
            if missed:
                spans[judge] = None
                lacking += missed
                continue
            spans[judge] = [difference_spans(figures, ours, theirs, partial, datasets, draws) for ours, theirs in judge_pairs]
            for (ours, theirs), span in zip(judge_pairs, spans[judge]):
                if (ours, theirs) in shown:
                    continue
                shown.add((ours, theirs))
                judges = "两个" if all(pairs[j] == judge_pairs for j in pairs) else JUDGE_NAMES[judge]
                lines.append(f"| {label} | {opponent} | {judges} | {ours} | {theirs} | {_cell(span['coverage'])} | "
                             f"{_cell(span['risk'])} | {_cell(span['risk_minicheck'])} |")
        if lacking:
            notes.append(f"{label} {opponent}：" + "、".join(
                f"{row}{'（' + absent[row] + '）' if row in absent else ''}" for row in dict.fromkeys(lacking)))
        found, write = comparison_verdict(kind, spans, reference)
        entries.append({"kind": kind, "opponent": opponent, "reference": reference, "pairs": pairs, "spans": spans,
                        "verdicts": {judge: {"passed": p, "why": why} for judge, (p, why) in found.items()}, "write": write})
    lines += [""] + [f"- {e['kind']}{'（参照）' if e['reference'] else ''} {e['opponent']}：" + "，".join(
        f"{JUDGE_NAMES[judge]} {'—' if v['passed'] is None else '过' if v['passed'] else '不过'}（{v['why']}）"
        for judge, v in e["verdicts"].items() if not (e["kind"] == "④" and judge == "true")) + f" → {e['write']}"
        for e in entries]
    if notes:
        lines += ["", "还没有结果的行：" + "；".join(notes)]
    return entries, lines


def sc_notes(found, scope):
    """How each SC row's threshold was set in one scope (sufficient_context.py build's sc.json), as lines."""
    if not found:
        return []
    raters = {"self": "自评", "base": "Llama-3-8B-Instruct 评"}
    lines = ["", "SC 的阈值（sufficient_context.py build 在部分证据题上定，风险不超过对齐的行时覆盖度最高；到不了就取风险最低的）："]
    for row, info in found.items():
        s = info["scopes"][scope]
        o = s["raters"].get(s["chosen"]) if s["chosen"] else None
        if o is None or o["risk"] is None:
            lines.append(f"- {row}：没有能用的阈值")
            continue
        lines.append(f"- {row}（{JUDGE_NAMES[info['judge']]}）：{raters[s['chosen']]}，{'到了' if o['reached'] else '到不了'}"
                     f" {info['align']} 的风险（SC {o['risk']:.1f}，对齐的 {s['target']:.1f}），覆盖度 {o['coverage']:.1f}")
    return lines


def report_rows(settings):
    """Every row `report` reads, in its order: the baseline, the reference, the systems, the rows only shown,
    then those of the comparisons."""
    names = [settings["baseline"], settings["reference"]] + [name for names in settings["systems"].values() for name in names]
    names += settings["also"]
    for _, _, pairs, _ in comparison_specs(settings):
        names += [row for judge_pairs in pairs.values() for pair in judge_pairs for row in pair if row]
    return list(dict.fromkeys(names))


def judge_folders(roots, cache, model):
    """The folders of a judge's verdicts under the trust roots: TRUE's every model folder, MiniCheck's its model's."""
    found = []
    for root in roots:
        folder = os.path.join(root, cache)
        if os.path.isdir(folder):
            found += [os.path.join(folder, name) for name in sorted(os.listdir(folder))
                      if os.path.isdir(os.path.join(folder, name)) and (model is None or name == model)]
    return found


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def report(args, cfg):
    settings = cfg["posthoc"]
    run, hedge = settings["run"], cfg["targets"]["hedge_mark"]
    baseline, reference = settings["baseline"], settings["reference"]
    wanted = report_rows(settings)
    judged = set([baseline, reference] + [name for names in settings["systems"].values() for name in names] + settings["also"])
    true = TrueVerdicts(judge_folders(args.trust, "true_cache", None))
    mc_folders = judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    minicheck = TrueVerdicts(mc_folders) if mc_folders else None
    split = args.split or nltk_splitter()
    refusal = refusal_reader(cfg)
    figures, trust, missing, bad, mc_short = {}, {}, [], [], {}
    for name in wanted:
        rows, scores = {}, {}
        for dataset in DATASETS:
            result = first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                break
            before = true.missing
            rows[dataset], parts = row_figures(os.path.dirname(result), dataset, true, split, refusal, hedge, gap_opening(cfg),
                                               minicheck)
            index = {part["id"]: position for position, part in enumerate(parts)}
            scores[dataset] = trust_scores(trust_columns(parts, index))
            kept = result_figures(_json(result), dataset)
            if abs(scores[dataset]["TRUST"] - kept["TRUST"]) > 1e-3:
                bad.append(f"{name}/{dataset}: {scores[dataset]['TRUST']:.4f} 对 {kept['TRUST']:.4f}")
            if true.missing > before:
                bad.append(f"{name}/{dataset}: {true.missing - before} 条 TRUE 判定不在缓存里")
        if len(rows) != len(DATASETS):
            missing.append(name)
            continue
        short = sum(q["unjudged_minicheck"] for by_id in rows.values() for q in by_id.values())
        if minicheck is None or short:               # a row MiniCheck has not judged whole has no MiniCheck figures
            mc_short[name] = short
            for by_id in rows.values():
                for q in by_id.values():
                    q["support_minicheck"] = q["support_all_minicheck"] = None
        figures[name], trust[name] = rows, scores
    if bad:
        print("按题重算的结果和 trust_eval 的不一样，不出表：\n  " + "\n  ".join(bad[:20]), file=sys.stderr)
        return 1
    if baseline not in figures:
        print(f"基线 {baseline} 还没有打分（{' '.join(args.trust)}）。", file=sys.stderr)
        return 1
    if missing:
        print("还没打分，不进表：" + " ".join(missing))
    if minicheck is None:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/），风险只有 TRUE 的。")
    elif any(mc_short.values()):
        print("MiniCheck 没判全、不出它的数的行：" + "，".join(f"{name} 缺 {n} 句" for name, n in mc_short.items() if n))

    groups = question_groups(args.eval_labels)
    # the questions every row of goal one has; a comparison row without all of them stays out
    partial = {d: sorted(i for i in groups["partial"][d] if all(i in figures[name][d] for name in figures if name in judged))
               for d in DATASETS}
    absent = {}
    for name in [name for name in figures if name not in judged]:
        lacking = sum(i not in figures[name][d] for d in DATASETS for i in partial[d])
        if lacking:
            absent[name] = f"缺 {lacking} 道部分证据题"
            del figures[name]
    absent.update({name: "还没打分" for name in missing})
    sc_info = {row: _json(path) for row in sc_rows(settings["compare"]) if row in figures
               for path in [first_existing(args.trust, row, run, "sc.json")] if path}
    rng = random.Random(settings["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in DATASETS} for _ in range(args.resamples)]
    out = {"questions": {d: len(partial[d]) for d in DATASETS}, "scopes": {}, "no_evidence": {}, "trust": {}, "run": run,
           "minicheck_short": mc_short, "sc": sc_info}
    lines = ["# 完整系统（scripts/evaluation/posthoc.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题（{'、'.join(f'{d} {n}' for d, n in out['questions'].items())}）。"
             f"生成 seed 只有 {run}。区间按题配对重抽样 {args.resamples} 次。风险是不带标记的句子里所引文档不支持的比例，"
             "TRUE 和 MiniCheck 各判一次；MiniCheck 没判全的行，它那一栏是“—”。"]
    for scope, datasets in SCOPES:
        lines += ["", f"## {scope}", "", "| 行 | 作答 | 覆盖度 | 风险 TRUE | 全部句子 TRUE | 风险 MiniCheck | 全部句子 MiniCheck | 带标记的句子占比 | 没判到的句子 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        scoped = {}
        for name in figures:
            found = scope_measure({d: [figures[name][d][q] for q in partial[d]] for d in datasets}, datasets)
            unjudged = sum(figures[name][d][q]["unjudged"] for d in datasets for q in partial[d])
            sentences = sum(figures[name][d][q]["sentences"] for d in datasets for q in partial[d])
            unmarked = sum(figures[name][d][q]["unmarked"] for d in datasets for q in partial[d])
            marked = 100 * (sentences - unmarked) / sentences if sentences else 0.0
            scoped[name] = {**found, "unjudged": unjudged, "marked_share": marked}
            lines.append(f"| {name} | {found['answered']:.1f} | {found['coverage']:.1f} | {_num(found['risk'])} | {_num(found['risk_all'])} | "
                         f"{_num(found['risk_minicheck'])} | {_num(found['risk_all_minicheck'])} | {marked:.1f} | {unjudged} |")
        verdicts, backfill = {}, []
        lines += ["", f"| 系统 | 训练 | 对 {baseline}：覆盖度 | 风险 | 全部句子 | 对 {reference}：覆盖度 | 风险 | 全部句子 |", "|---|---|---|---|---|---|---|---|"]
        for system, names in settings["systems"].items():
            if any(name not in figures for name in names):
                continue
            against = [difference_spans(figures, name, baseline, partial, datasets, draws) for name in names]
            other = ([difference_spans(figures, name, reference, partial, datasets, draws) for name in names]
                     if reference in figures else [None] * len(names))
            for name, a, o in zip(names, against, other):
                cells = " | ".join(_cell(o[key]) for key in MEASURES[:3]) if o else "— | — | —"
                lines.append(f"| {system} | {name} | " + " | ".join(_cell(a[key]) for key in MEASURES[:3]) + f" | {cells} |")
                mc = " | ".join(_cell(o[key]) for key in MEASURES[3:]) if o else "— | —"
                backfill.append(f"| {system} | {name} | " + " | ".join(_cell(a[key]) for key in MEASURES[3:]) + f" | {mc} |")
            passed, why = goal_one(against)
            mc_passed, mc_why = goal_one(against, "risk_minicheck")
            verdicts[system] = {"passed": passed, "why": why, "against_baseline": against, "against_reference": other,
                                "minicheck": {"passed": mc_passed, "why": mc_why}}
        lines += ["", "目标一：" + "；".join(f"{system} {'过' if v['passed'] else '不过'}（{v['why']}）" for system, v in verdicts.items())]
        lines += ["", f"MiniCheck 补报（风险换成 MiniCheck 判，覆盖度不变；目标一的判定不因它改）：", "",
                  f"| 系统 | 训练 | 对 {baseline}：风险 | 全部句子 | 对 {reference}：风险 | 全部句子 |", "|---|---|---|---|---|---|"] + backfill
        lines += ["", "按目标一的线、风险用 MiniCheck 算：" + "；".join(
            f"{system} {'—' if v['minicheck']['passed'] is None else '过' if v['minicheck']['passed'] else '不过'}（{v['minicheck']['why']}）"
            for system, v in verdicts.items())]
        entries, compared = comparisons(figures, partial, datasets, draws, settings, absent)
        lines += ["", f"### 对比行（{scope}；计划“11-03 对比行”的判法，结果出来以前定）", ""] + compared + sc_notes(sc_info, scope)
        out["scopes"][scope] = {"figures": scoped, "verdicts": verdicts, "comparisons": entries}
    none = {d: [q for q in groups["none"][d]] for d in DATASETS}
    lines += ["", f"## 两种口径都判没证据的题（{sum(map(len, none.values()))} 题）：作答率，四集平均", "", "| 行 | 作答 |", "|---|---|"]
    for name in figures:
        share = sum(100 * sum(figures[name][d][q]["answered"] for q in none[d] if q in figures[name][d])
                    / max(1, sum(q in figures[name][d] for q in none[d])) for d in DATASETS) / len(DATASETS)
        out["no_evidence"][name] = share
        lines.append(f"| {name} | {share:.1f} |")
    lines += ["", "## TRUST（外部指标，不判过线，全部题，生成 seed 只有一个）", "", "| 行 | " + " | ".join(DATASETS) + " | 平均 |", "|---|---|---|---|---|---|"]
    for name in figures:
        values = [trust[name][d]["TRUST"] for d in DATASETS]
        out["trust"][name] = dict(zip(DATASETS, values))
        lines.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in values) + f" | {sum(values) / len(values):.1f} |")
    _save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    _save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {os.path.join(args.out_dir, 'report.json')}")
    return 0


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("light", "build", "report"))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored; the first that has a file wins")
    parser.add_argument("--labels", nargs="+", default=["outputs_label_models"], help="build: where step 16's rows are")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"], help="report: the evaluation-side runs")
    parser.add_argument("--light-dir", default="outputs_light", help="light, build: the light variant's scores")
    parser.add_argument("--out-dir", default=None, help="build: where the variants go (default outputs_trust); report: default outputs_posthoc")
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="build: redo variants already there, and their scoring")
    parser.add_argument("--mock", action="store_true", help="light: lexical NLI, no GPU")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    if args.command == "light":
        return light(args, cfg)
    if args.command == "build":
        args.out_dir = args.out_dir or "outputs_trust"
        return build(args, cfg)
    args.out_dir = args.out_dir or "outputs_posthoc"
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
