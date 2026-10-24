"""Entry point of stage 2: python -m atomic.label --per-dataset 200 --output-dir outputs_pilot

Takes questions from a training-side set that ships the retrieved documents
(paths.evidence.<source>), attaches the atomic claims stage 1 produced for the
same questions (--match, default outputs_full), and labels every claim with the
three gates of atomic/gates.py.

    python -m atomic.label --per-dataset 0 --all-records --output-dir outputs_label_full
labels the whole split: every question, and every record of it (the same question
comes with different documents).

Outputs under <output-dir>/:
  selection.jsonl     the records chosen and how many claims each brings
  missing_gold.jsonl  questions of the split stage 1 has no claims for (not labelled)
  labels.jsonl        one line per record: ask-points, labelled claims, coverage
                      (append-only: a rerun continues where the last one stopped)
  errors.jsonl        records that failed in this run, with the reason
  stats.json          label distribution, coverage and consistency figures

    python -m atomic.label --source sft --all-records --any-split --match outputs_full outputs_extra \
        --only outputs_dpo/sft_pilot_draw.jsonl --output-dir outputs_label_sft_pilot
labels only the records an id list names (here a draw of scripts/dpo/dpo_sources.py), every one of
them whatever --per-dataset says.

    python -m atomic.label --relabel --output-dir outputs_pilot_v3
applies the current label rule to a finished run without calling any model.

    python -m atomic.label --responses --output-dir outputs_pilot_v3
labels the claims of the positive and negative responses of the same records
(atomic/responses.py).

    python -m atomic.label --targets --output-dir outputs_pilot_v3
writes the target answer of every record from the claims labelled on both sides
(atomic/targets.py).

    python -m atomic.label --second-look --from outputs_label_full --output-dir outputs_label_full_v2
asks the answer gate a second time wherever it found no hit for a claim the documents
support, and writes the run with the result to a new directory (atomic/second_look.py).

    python -m atomic.label --eval --per-dataset 0 --match outputs_full outputs_eval \
        --output-dir outputs_label_eval
labels the questions of the evaluation sets (paths.evidence.trust_score) with the first
labeling.eval_docs documents, the ones a model sees there. ELI5 and ExpertQA take their
claims from the decomposition of the Trust-Score files themselves (stage-1 samples with
source "trust_score"), not from another release of the same question.

    python -m atomic.label --top-up --eval --from outputs_label_eval --match outputs_full outputs_eval \
        --output-dir outputs_label_eval_full61
labels the claims labeling.max_claims cut off in the records of a finished run (the same
--eval / --source and --match as that run), with the ask-points and reworded questions the
run stored, and writes those records whole to --output-dir; the run itself is not touched.

    python -m atomic.label --outputs outputs_trust --rows evidence align --from outputs_label_eval \
        outputs_label_eval_full61 --output-dir outputs_label_models
labels the claims of the answers models generated on the evaluation sets (step 16, see
atomic/model_outputs.py).
"""
import argparse
import asyncio
import collections
import hashlib
import json
import os
import sys
import time

from .checks import contains_term, normalize
from .config import load_config
from .data import DATASETS as STAGE1_DATASETS, _read_file, iter_samples
from .evidence import Doc, eval_files, is_refusal, iter_eval_samples, iter_prompt_samples
from .gates import LABELS, Gates, coverage, relabel
from .llm import LLMClient
from .nli import NLIService

DATASETS = ("asqa", "qampari", "eli5", "expertqa")   # also the priority when a question is in several
assert set(DATASETS) == set(STAGE1_DATASETS)
EVAL_SOURCE = "trust_score"     # stage-1 samples decomposed from the evaluation files carry it


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="align", help="key under paths.evidence (default align)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--match", nargs="+", default=["outputs_full"], metavar="DIR",
                        help="roots of the stage-1 outputs (several: a later run that decomposed "
                             "questions the first one left out)")
    parser.add_argument("--any-split", action="store_true",
                        help="also use stage-1 claims of questions that the original dataset has "
                             "in its validation / test split (default: training split only)")
    parser.add_argument("--per-dataset", type=int, default=200,
                        help="questions per dataset; 0 = all of them")
    parser.add_argument("--all-records", action="store_true",
                        help="label every record of a chosen question (the same question comes "
                             "with different documents), not only its first one")
    parser.add_argument("--output-dir", default="outputs_pilot")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--keep-eval-overlap", action="store_true",
                        help="do not drop questions that also occur in the evaluation sets")
    parser.add_argument("--eval", action="store_true",
                        help="label the evaluation sets (paths.evidence.trust_score, first "
                             "labeling.eval_docs documents) instead of a training set; every split "
                             "of stage 1 counts, and claims decomposed from the evaluation files "
                             "themselves come first")
    parser.add_argument("--mock", action="store_true",
                        help="local debugging: fake LLM server + lexical NLI, no GPU needed")
    parser.add_argument("--responses", action="store_true",
                        help="label the positive and negative responses of the questions of a "
                             "finished run in --output-dir (see atomic/responses.py)")
    parser.add_argument("--targets", action="store_true",
                        help="write the target answer of every record of --output-dir from its "
                             "labelled claims (needs both sides labelled; see atomic/targets.py)")
    parser.add_argument("--render", action="store_true",
                        help="with --targets: apply the current templates to a finished "
                             "targets.jsonl (no models needed); the old file is kept as .bak")
    parser.add_argument("--forget-readings", action="store_true",
                        help="take the records whose ask-points were built from readings out of "
                             "labels.jsonl / responses.jsonl / targets.jsonl of --output-dir (no "
                             "models needed), so that the next runs label them again")
    parser.add_argument("--relabel", action="store_true",
                        help="apply the current label rule to the labels.jsonl in --output-dir "
                             "(no models, no datasets needed); the old file is kept as .bak")
    parser.add_argument("--second-look", action="store_true",
                        help="ask the answer gate again wherever it found no hit for a supported claim "
                             "of the run in --from, and write the result to --output-dir (LLM only; "
                             "see atomic/second_look.py)")
    parser.add_argument("--from", dest="from_dir", nargs="+", metavar="DIR",
                        help="with --second-look / --top-up: the finished run to start from; with "
                             "--outputs: the evaluation-side runs, a later one replacing the records "
                             "of an earlier one")
    parser.add_argument("--top-up", action="store_true",
                        help="label the claims labeling.max_claims left out of the records of the run "
                             "in --from, with the ask-points it stored; the records go whole to "
                             "--output-dir")
    parser.add_argument("--outputs", metavar="DIR",
                        help="step 16: label the answers models generated on the evaluation sets, "
                             "DIR/<row>/<run>/<dataset>.json (scripts/evaluation/trust_score.py), against the "
                             "evaluation-side runs in --from (see atomic/model_outputs.py)")
    parser.add_argument("--rows", nargs="+", metavar="ROW", help="with --outputs: the rows (models) to label")
    parser.add_argument("--run", default="t0.5-s42", help="with --outputs: the generation run (default t0.5-s42)")
    parser.add_argument("--limit", type=int, default=0,
                        help="with --outputs: only the first N answers of each evaluation set (a test run)")
    parser.add_argument("--report", action="store_true",
                        help="with --outputs: the figures of every labelled row in --output-dir, side "
                             "by side (no models needed)")
    parser.add_argument("--only", nargs="+", metavar="PATH",
                        help="with --second-look, or when labelling a split: only the records named by "
                             "these annotation sheet directories (key files), jsonl files or id lists")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def _order(question):
    return hashlib.md5(normalize(question).encode("utf-8")).hexdigest()


def eval_questions(path):
    found = set()
    for file in eval_files(path):
        found |= {normalize(record.get("question") or "") for record in _read_file(file, None)}
    return found


def evidence_key(question, docs):
    """Names what a model gets to see: the question and its documents, in their order.
    Records with the same key get the same labels, so they are labelled once."""
    parts = [normalize(question)]
    for doc in docs:
        title, text = (doc["title"], doc["text"]) if isinstance(doc, dict) else (doc.title, doc.text)
        parts.append(f"{title}\x00{text}")
    return hashlib.md5("\x01".join(parts).encode("utf-8")).hexdigest()


def stage1_claims(roots, wanted, factual_only, any_split=False, prefer_source=None):
    """(normalised question -> {dataset: {"ids": [...], "claims": [...]}}, questions that
    stage 1 only has in another split -> those splits), from the stage-1 outputs under
    `roots`, for the questions in `wanted`. Only training-split samples lend their claims,
    unless `any_split`. With `prefer_source`, a question that a sample of that source covers
    (the claims of an evaluation file) takes its claims from those samples only."""
    found = collections.defaultdict(dict)
    elsewhere = collections.defaultdict(set)
    paths = [(dataset, os.path.join(root, dataset, "claims.jsonl"))
             for dataset in DATASETS for root in ([roots] if isinstance(roots, str) else roots)]
    taken = []                                  # (dataset, question, sample) in file order
    for dataset, path in paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)
                key = normalize(sample["question"])
                if key not in wanted:
                    continue
                if sample.get("split") not in ("train", None) and not any_split:
                    elsewhere[key].add(sample["split"])
                    continue
                taken.append((dataset, key, sample))
    preferred = {key for _, key, sample in taken if prefer_source and sample.get("source") == prefer_source}
    for dataset, key, sample in taken:
        if key in preferred and sample.get("source") != prefer_source:
            continue
        entry = found[key].setdefault(dataset, {"ids": [], "claims": [], "seen": set()})
        if sample["id"] in entry["ids"]:            # decomposed again under a later root
            continue
        entry["ids"].append(sample["id"])
        # QAMPARI: a claim is about one item of the answer list (the unit it came from)
        items = ({unit["idx"]: unit["text"] for unit in sample.get("units") or []}
                 if dataset == "qampari" else {})
        for claim in sample["claims"]:
            text = normalize(claim["text"])
            if text in entry["seen"] or (factual_only and claim.get("type") == "opinion"):
                continue
            entry["seen"].add(text)
            kept = {"text": claim["text"], "flags": claim.get("flags", [])}
            item = items.get((claim.get("sources") or [None])[0])
            if item:
                kept["answer"] = item
            entry["claims"].append(kept)
    return found, elsewhere


def asqa_references(cfg, ids):
    """sample id -> the dataset's own disambiguated sub-questions with their short answers,
    when the dataset is readable."""
    path = cfg["paths"]["datasets"].get("asqa")
    if not ids or not path or not os.path.exists(path):
        return {}
    try:
        return {sample.id: [pair for pair in sample.qa_pairs if pair["question"]]
                for sample in iter_samples("asqa", path, {**cfg["datasets"]["asqa"], "split": None})
                if sample.id in ids}
    except Exception as err:
        print(f"（读不到 ASQA 原始数据集，跳过问点对照：{err!r}）", file=sys.stderr)
        return {}


def eval_samples(path, top_k):
    """EvidenceSamples of every evaluation file under `path`, with the first `top_k` documents
    and what Trust-Score itself makes of them: a gold answer counts as found when one of
    these documents contains it, and the question as answerable when one is found."""
    for file in eval_files(path):
        for sample in iter_eval_samples(file, EVAL_SOURCE, top_k=top_k):
            flags = sample.meta.pop("answers_found")
            found = [int(any(len(doc) > n and doc[n] for doc in flags)) for n in range(len(sample.answers))]
            sample.meta["trust_score"] = {"found": found, "answerable": any(found)}
            yield sample


def select_items(cfg, args, only=None):
    """(items, missing): a deterministic choice of `per_dataset` questions per dataset (0 =
    all), each record of them with its evidence and claims, and the questions of the split
    that cannot be labelled because stage 1 has no claims for them. With args.eval the
    questions are those of the evaluation sets, reported per evaluation set. `only`: the ids
    of the records to take, whatever per_dataset says."""
    labeling = cfg["labeling"]
    evidence = cfg["paths"]["evidence"]
    by_question = {}
    parsed = failed = 0
    if args.eval:
        samples = eval_samples(evidence["trust_score"], labeling["eval_docs"])
        origin = f"{EVAL_SOURCE}（每题前 {labeling['eval_docs']} 篇文档）"
    else:
        samples = iter_prompt_samples(evidence[args.source], args.source, splits=(args.split,))
        origin = f"{args.source}/{args.split}"
    for sample in samples:
        if sample.meta.get("parse_error"):
            failed += 1
            continue
        parsed += 1
        if only is not None and sample.id not in only:
            continue
        by_question.setdefault(normalize(sample.question), []).append(sample)
    print(f"{origin}: {parsed} 条记录解析成功，{failed} 条失败，{len(by_question)} 个不同的问题")
    if not args.keep_eval_overlap and not args.eval:
        overlap = set(by_question) & eval_questions(evidence.get("trust_score"))
        for key in overlap:
            del by_question[key]
        print(f"去掉同时出现在评测集里的问题：{len(overlap)} 个")

    claims, elsewhere = stage1_claims(args.match, set(by_question), labeling["factual_only"],
                                      args.any_split or args.eval,
                                      prefer_source=EVAL_SOURCE if args.eval else None)
    pools = collections.defaultdict(list)
    missing = []
    for key, samples in by_question.items():
        found = claims.get(key, {})
        # an evaluation question is reported under its evaluation set, whatever stage 1 called it
        own = (samples[0].split,) if args.eval else ()
        dataset = next((d for d in own + DATASETS if found.get(d, {}).get("claims")), None)
        if dataset:
            pools[own[0] if own else dataset].append((key, samples, dataset))
        else:
            missing.append({"question": samples[0].question, "records": [s.id for s in samples],
                            # "none": stage 1 never saw the question; otherwise the splits it
                            # was in (training-split claims only, unless --any-split)
                            "stage1": "/".join(sorted(elsewhere[key])) if key in elsewhere else "none"})
    if missing:
        print(f"第一阶段没有可用陈述的问题：{len(missing)} 个"
              f"（{sum(len(m['records']) for m in missing)} 条记录），不标注，见 missing_gold.jsonl")
    items = []
    every_record = args.all_records or args.eval or only is not None
    for name in [d for d in DATASETS if d in pools] + sorted(set(pools) - set(DATASETS)):
        pool = sorted(pools[name], key=lambda entry: _order(entry[1][0].question))
        taken = pool[:args.per_dataset] if args.per_dataset > 0 and only is None else pool
        records = sum(len(samples) if every_record else 1 for _, samples, _ in taken)
        print(f"  {name}: 可用 {len(pool)} 题，取 {len(taken)} 题、{records} 条记录")
        for key, samples, dataset in taken:
            entry = claims[key][dataset]
            kept = entry["claims"][:labeling["max_claims"]]
            for sample in samples if every_record else samples[:1]:
                items.append({
                    "id": sample.id, "dataset": name, "question": sample.question,
                    "docs": sample.docs, "chosen": sample.chosen, "rejected": sample.rejected,
                    "evidence_key": evidence_key(sample.question, sample.docs),
                    "gold_ids": entry["ids"],
                    "truncated_claims": len(entry["claims"]) - len(kept),
                    "claims": [{"cid": f"g{n}", **claim} for n, claim in enumerate(kept)],
                    "trust_score": sample.meta.get("trust_score"),
                })
    references = asqa_references(cfg, {i for item in items if item["dataset"] == "asqa"
                                       for i in item["gold_ids"]})
    for item in items:
        answers = {}                              # sub-question -> its short answers
        for sample_id in item["gold_ids"]:
            for pair in references.get(sample_id, []):
                answers.setdefault(pair["question"], []).extend(pair["short_answers"])
        evidence_text = " ".join(f"{doc.title} {doc.text}" for doc in item["docs"])
        item["reference_points"] = list(answers)
        item["reference_in_docs"] = [any(contains_term(evidence_text, alias) for alias in aliases)
                                     for aliases in answers.values()]
    return items, missing


def _share(flags):
    return round(sum(flags) / len(flags), 4) if flags else None


def summarize(records):
    """Figures per dataset: label distribution, ask-points, coverage, agreement with the
    positive response that ships with the training data."""
    summary = {}
    for dataset in sorted({r["dataset"] for r in records}) + ["all"]:
        rows = [r for r in records if dataset in ("all", r["dataset"])]
        claims = [c for r in rows for c in r["claims"]]
        if not rows or not claims:
            continue
        labels = collections.Counter(c["label"] for c in claims)
        supported = [c for c in claims if c["fact"]["status"] == "supported"]
        verdicts = [v for c in claims for v in c["fact"]["docs"]]
        figures = {
            "questions": len(rows),          # records: a question can come with several document sets
            "distinct_questions": len({normalize(r["question"]) for r in rows}),
            "claims": len(claims),
            "claims_per_question": round(len(claims) / len(rows), 2),
            "labels": {label: labels[label] for label in LABELS},
            "label_share": {label: round(labels[label] / len(claims), 4) for label in LABELS},
            "ask_points_per_question": round(sum(len(r["ask_points"]) for r in rows) / len(rows), 2),
            "ask_points_histogram": dict(sorted(collections.Counter(
                len(r["ask_points"]) for r in rows).items())),
            "ask_point_states": dict(collections.Counter(
                state for r in rows for state in r["coverage"]["points"])),
            "coverage_strict": round(sum(r["coverage"]["strict"] for r in rows) / len(rows), 4),
            "coverage_loose": round(sum(r["coverage"]["loose"] for r in rows) / len(rows), 4),
            "behaviour": dict(collections.Counter(r["coverage"]["behaviour"] for r in rows)),
            "question_kinds": dict(collections.Counter(r.get("kind") or "none" for r in rows)),
            "questions_with_readings": sum(1 for r in rows if r.get("readings")),
            "questions_with_rejected_readings": sum(1 for r in rows if r.get("rejected_readings")),
            # stability gate
            "answer_gate_flip_rate": round(sum(c["flipped"] for c in claims) / len(claims), 4),
            "answer_gate_flip_rate_same_ask_point_count": _share(
                [c["flipped"] for r in rows for c in r["claims"]
                 if all(len(v["ask_points"]) == len(r["ask_points"]) for v in r["variants"])]),
            "supported_but_unstable": round(
                sum(c["fact"]["unstable"] for c in supported) / len(supported), 4) if supported else None,
            # fact gate
            "doc_pairs": len(verdicts),
            "doc_pairs_arbitrated": round(
                sum(1 for v in verdicts if v.get("arbitrated")) / len(verdicts), 4),
            "conflict_types": dict(collections.Counter(
                v["conflict_type"] for v in verdicts if v.get("contradicts"))),
        }
        # Does "the evidence supports an answering claim" agree with the dataset's own
        # decision to answer or to refuse?
        with_chosen = [r for r in rows if r.get("chosen")]
        if with_chosen:
            table = collections.Counter(
                ("refuses" if is_refusal(r["chosen"]) else "answers",
                 "refuse" if r["coverage"]["behaviour"] == "refuse" else "answer")
                for r in with_chosen)
            agree = table[("refuses", "refuse")] + table[("answers", "answer")]
            figures["vs_positive_response"] = {
                "agreement": round(agree / len(with_chosen), 4),
                **{f"dataset_{theirs}__ours_{ours}": n for (theirs, ours), n in sorted(table.items())}}
        # Evaluation sets: does it agree with Trust-Score's own answerability (a gold answer
        # occurs in one of the documents the model sees)?
        with_trust_score = [r for r in rows if r.get("trust_score")]
        if with_trust_score:
            table = collections.Counter(
                ("answerable" if r["trust_score"]["answerable"] else "unanswerable", r["coverage"]["behaviour"])
                for r in with_trust_score)
            agree = sum(n for (theirs, ours), n in table.items()
                        if (theirs == "answerable") == (ours != "refuse"))
            figures["vs_trust_score"] = {
                "agreement": round(agree / len(with_trust_score), 4),
                **{f"trust_score_{theirs}__ours_{ours}": n for (theirs, ours), n in sorted(table.items())}}
        with_reference = [r["reference"] for r in rows if r.get("reference")]
        if with_reference:
            figures["reference_recall"] = round(
                sum(ref["recall"] for ref in with_reference) / len(with_reference), 4)
            figures["reference_sub_questions"] = round(
                sum(len(ref["points"]) for ref in with_reference) / len(with_reference), 2)
            # the same, counting only sub-questions whose short answer occurs in the evidence
            visible = [ref for ref in with_reference if ref.get("recall_in_docs") is not None]
            if visible:
                figures["reference_recall_in_docs"] = round(
                    sum(ref["recall_in_docs"] for ref in visible) / len(visible), 4)
                figures["reference_sub_questions_in_docs"] = round(
                    sum(sum(ref["in_docs"]) for ref in visible) / len(visible), 2)
                figures["questions_with_reference_in_docs"] = len(visible)
        summary[dataset] = figures
    return summary


def read_records(path):
    records = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:    # a line cut short by an interrupted run
                    continue
                records[record["id"]] = record
    return records


def _claims_of(record):
    """Every labelled claim of a gold-side record or of a response-side one."""
    parts = [record] + [record[side] for side in ("chosen", "rejected") if isinstance(record.get(side), dict)]
    return [claim for part in parts for claim in part.get("claims") or []]


def _relabel_file(path, stats_path, summarize_records):
    """Rewrite one jsonl of labelled records, and the figures of its stats file."""
    records = list(read_records(path).values())
    before = collections.Counter(c["label"] for r in records for c in _claims_of(r))
    for record in records:
        relabel(record)
    after = collections.Counter(c["label"] for r in records for c in _claims_of(r))
    backup = path + ".bak"
    if not os.path.exists(backup):              # keep the labels the run itself wrote
        os.replace(path, backup)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize_records(records)
    if os.path.exists(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            summary["run"] = json.load(f).get("run", {})
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"{os.path.basename(path)}：{len(records)} 题按当前规则重新贴标签（运行时写下的文件保留为 {backup}）")
    for label in LABELS:
        print(f"  {label:13} {before[label]:6} -> {after[label]:6}")


def relabel_run(output_dir):
    """Apply the current label rule to labels.jsonl and, when it is there, responses.jsonl."""
    from .responses import summarize as summarize_responses
    labels_path = os.path.join(output_dir, "labels.jsonl")
    responses_path = os.path.join(output_dir, "responses.jsonl")
    if not read_records(labels_path):
        print(f"{labels_path} 不存在或是空的。", file=sys.stderr)
        return 1
    try:
        _relabel_file(labels_path, os.path.join(output_dir, "stats.json"), summarize)
        if os.path.exists(responses_path):
            _relabel_file(responses_path, os.path.join(output_dir, "responses_stats.json"),
                          summarize_responses)
    except OSError as err:
        print(f"写不了 {output_dir}（{err}）：检查目录的属主和权限。", file=sys.stderr)
        return 1
    return 0


def forget_readings(output_dir):
    """Take the records whose ask-points were built from readings - of the question or of one
    of its reworded variants - out of labels.jsonl, and the same records out of
    responses.jsonl and targets.jsonl. The next runs then label them again under the current
    config. Not while a run is writing to these files."""
    labels = read_records(os.path.join(output_dir, "labels.jsonl"))
    if not labels:
        print(f"{output_dir}/labels.jsonl 不存在或是空的。", file=sys.stderr)
        return 1
    stale = {key for key, record in labels.items()
             if record.get("readings") or any(v.get("readings") for v in record.get("variants") or [])}
    print(f"labels.jsonl：{len(labels)} 条记录，其中 {len(stale)} 条的问点用到了按同名对象的拆分"
          f"（问题本身 {sum(1 for key in stale if labels[key].get('readings'))} 条，其余只在换问法时出现）")
    if not stale:
        return 0
    try:
        for name in ("labels.jsonl", "responses.jsonl", "targets.jsonl"):
            path = os.path.join(output_dir, name)
            if not os.path.exists(path):
                continue
            records = read_records(path)
            kept = [record for key, record in records.items() if key not in stale]
            backup = path + ".with_readings"
            if not os.path.exists(backup):          # the first copy has every record
                os.replace(path, backup)
            with open(path, "w", encoding="utf-8") as f:
                for record in kept:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"  {name}：去掉 {len(records) - len(kept)} 条，保留 {len(kept)} 条（原文件保留为 {backup}）")
    except OSError as err:
        print(f"写不了 {output_dir}（{err}）：检查目录的属主和权限。", file=sys.stderr)
        return 1
    print("用原来的命令重跑，只会处理去掉的这些记录。")
    return 0


async def run(args):
    if args.relabel:
        return relabel_run(args.output_dir)
    if args.forget_readings:
        return forget_readings(args.output_dir)
    cfg = load_config(args.config, args.set)
    if args.render:
        from .targets import rerender
        return rerender(cfg, args.output_dir)
    if args.outputs and args.report:
        from .model_outputs import report
        return report(args.output_dir, args.rows, args.run)
    mock_server = None
    if args.mock:
        from .mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")

    try:
        if args.outputs:
            from .model_outputs import run as run_outputs
            return await run_outputs(cfg, args)
        if args.second_look or args.top_up:
            if len(args.from_dir or []) != 1:
                print("--second-look / --top-up 要用 --from 指定一个已经跑完的目录。", file=sys.stderr)
                return 1
        if args.second_look:
            from .second_look import run as run_second_look
            return await run_second_look(cfg, args.from_dir[0], args.output_dir, args.only)
        if args.top_up:
            return await top_up(cfg, args)
        if args.responses:
            from .responses import run as run_responses
            return await run_responses(cfg, args.output_dir)
        if args.targets:
            from .targets import run as run_targets
            return await run_targets(cfg, args.output_dir)
        return await run_gold(cfg, args)
    finally:
        if mock_server:
            mock_server.shutdown()
            mock_server.server_close()


def _shared(record, item):
    """The record of another item with the same question and documents: same labels, its
    own id and responses."""
    copy = {key: value for key, value in record.items() if key not in ("chosen", "rejected")}
    copy.update(id=item["id"], same_evidence_as=record.get("same_evidence_as") or record["id"])
    for side in ("chosen", "rejected"):
        if item.get(side):
            copy[side] = item[side]
    return copy


def stage1_files(roots):
    """{root: the stage-1 claims files under it}."""
    return {root: [path for path in (os.path.join(root, dataset, "claims.jsonl") for dataset in DATASETS)
                   if os.path.exists(path)]
            for root in ([roots] if isinstance(roots, str) else roots)}


async def run_gold(cfg, args):
    # A root without claims would quietly turn all its questions into "never decomposed".
    files = stage1_files(args.match)
    empty = [root for root, found in files.items() if not found]
    if empty:
        print(f"--match 的目录里没有第一阶段的 claims.jsonl：{'、'.join(empty)}（相对于 {os.getcwd()}）。"
              f"检查目录名，或者从 --match 里去掉它。", file=sys.stderr)
        return 1
    print("第一阶段的陈述：" + "，".join(path for found in files.values() for path in found))
    only = None
    if args.only:
        from .second_look import selected_ids
        only = selected_ids(args.only)
        if only is None:
            return 1
        print(f"--only：{len(only)} 条记录")
    os.makedirs(args.output_dir, exist_ok=True)
    labels_path = os.path.join(args.output_dir, "labels.jsonl")
    items, missing = select_items(cfg, args, only=only)
    with open(os.path.join(args.output_dir, "selection.jsonl"), "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps({"id": item["id"], "dataset": item["dataset"],
                                "question": item["question"], "claims": len(item["claims"]),
                                "gold_ids": item["gold_ids"],
                                "evidence_key": item["evidence_key"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.output_dir, "missing_gold.jsonl"), "w", encoding="utf-8") as f:
        for entry in missing:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if not items:
        print("没有选出任何题目：检查 --match 目录和 paths.evidence 配置。", file=sys.stderr)
        return 1

    done = read_records(labels_path)
    todo = [item for item in items if item["id"] not in done]
    # Records that show the same question with the same documents are labelled once.
    labelled = {}
    for record in done.values():
        labelled.setdefault(record.get("evidence_key") or evidence_key(record["question"], record["docs"]),
                            record)
    groups = collections.defaultdict(list)
    for item in todo:
        groups[item["evidence_key"]].append(item)
    print(f"选中 {len(items)} 题，共 {sum(len(i['claims']) for i in items)} 条陈述；"
          f"已完成 {len(items) - len(todo)} 题，待处理 {len(todo)} 题"
          + (f"（其中 {len(todo) - len(groups)} 题与别的记录问题和文档都相同，共用标注）"
             if len(groups) < len(todo) else ""))

    stats = {}
    nli = NLIService(cfg["nli"], stats)
    llm = LLMClient(cfg["llm"], stats)
    gates = Gates(cfg, llm, nli, stats)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    started = time.time()
    finished = failed = 0

    errors_path = os.path.join(args.output_dir, "errors.jsonl")
    with open(labels_path, "a", encoding="utf-8") as out, \
            open(errors_path, "w", encoding="utf-8") as errors:
        async def one(key, members):
            nonlocal finished, failed
            record = labelled.get(key)
            first = None if record else members[0]
            if first:
                async with slots:
                    try:
                        record = await gates.label_item(first)
                    except Exception as err:    # the records are retried on the next run
                        failed += len(members)
                        print(f"[error] {first['id']}: {err!r}", file=sys.stderr)
                        for item in members:
                            errors.write(json.dumps({"id": item["id"], "dataset": item["dataset"],
                                                     "question": item["question"], "error": repr(err)},
                                                    ensure_ascii=False) + "\n")
                        errors.flush()
                        return
            for item in members:
                done[item["id"]] = record if item is first else _shared(record, item)
                out.write(json.dumps(done[item["id"]], ensure_ascii=False) + "\n")
                finished += 1
                if finished % 25 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 题 "
                          f"({finished / (time.time() - started):.2f}/s)", flush=True)
            out.flush()

        await asyncio.gather(*(one(key, members) for key, members in groups.items()))

    records = [done[item["id"]] for item in items if item["id"] in done]
    elapsed = time.time() - started
    summary = summarize(records)
    summary["run"] = {
        "seconds": round(elapsed, 1), "items_done_now": finished, "items_failed": failed,
        "items_sharing_labels": sum(1 for r in records if r.get("same_evidence_as")),
        "questions_without_stage1_claims": len(missing),
        "records_without_stage1_claims": sum(len(entry["records"]) for entry in missing),
        **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}
    with open(os.path.join(args.output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=2, ensure_ascii=False))
    print(f"labels -> {labels_path}")

    llm.close()
    nli.close()
    return 1 if failed else 0


async def top_up(cfg, args):
    """Label the claims labeling.max_claims cut off in the records of the run in --from (the
    ones with truncated_claims), with the ask-points and reworded questions the run stored,
    and write those records whole, with every claim, to --output-dir/labels.jsonl. The claims
    of a record are taken again from stage 1 without a limit; the first ones must be the
    claims the run labelled, in the same order."""
    source = read_records(os.path.join(args.from_dir[0], "labels.jsonl"))
    cut = {key: record for key, record in source.items() if record.get("truncated_claims")}
    print(f"{args.from_dir[0]}：{len(source)} 条记录，{len(cut)} 条的陈述被截断"
          f"（共 {sum(r['truncated_claims'] for r in cut.values())} 条没标）")
    if not cut:
        return 0
    files = stage1_files(args.match)
    empty = [root for root, found in files.items() if not found]
    if empty:
        print(f"--match 的目录里没有第一阶段的 claims.jsonl：{'、'.join(empty)}。", file=sys.stderr)
        return 1
    unlimited = {**cfg, "labeling": {**cfg["labeling"], "max_claims": 10 ** 9}}
    items = {item["id"]: item for item in select_items(unlimited, args, only=set(cut))[0]}
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "labels.jsonl")
    done = read_records(out_path)
    todo = [key for key in cut if key not in done]
    print(f"已完成 {len(cut) - len(todo)} 条，待补标 {len(todo)} 条")

    stats = {}
    nli = NLIService(cfg["nli"], stats)
    llm = LLMClient(cfg["llm"], stats)
    gates = Gates(cfg, llm, nli, stats)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    started = time.time()
    finished = failed = 0
    with open(out_path, "a", encoding="utf-8") as out, \
            open(os.path.join(args.output_dir, "errors.jsonl"), "w", encoding="utf-8") as errors:
        async def one(key):
            nonlocal finished, failed
            record, item = cut[key], items.get(key)
            labelled = record["claims"]
            try:
                if item is None:
                    raise ValueError("第一阶段里找不到这条记录的陈述（--eval / --source、--match 要和原来的运行一样）")
                if [c["text"] for c in item["claims"][:len(labelled)]] != [c["text"] for c in labelled]:
                    raise ValueError("重新取出的前几条陈述和已经标过的不一样")
                docs = [Doc(doc["idx"], doc["title"], doc["text"]) for doc in record["docs"]]
                async with slots:
                    new = await gates.label_claims(record["question"], docs, record["ask_points"],
                                                   record["variants"], item["claims"][len(labelled):])
            except Exception as err:            # retried on the next run
                failed += 1
                print(f"[error] {key}: {err!r}", file=sys.stderr)
                errors.write(json.dumps({"id": key, "error": repr(err)}, ensure_ascii=False) + "\n")
                errors.flush()
                return
            claims = labelled + new
            done[key] = {**record, "claims": claims, "coverage": coverage(record["ask_points"], claims),
                         "truncated_claims": 0, "topped_up_claims": len(new)}
            out.write(json.dumps(done[key], ensure_ascii=False) + "\n")
            out.flush()
            finished += 1

        await asyncio.gather(*(one(key) for key in todo))

    records = [done[key] for key in cut if key in done]
    summary = summarize(records)
    summary["run"] = {"from": args.from_dir[0], "seconds": round(time.time() - started, 1),
                      "items_done_now": finished, "items_failed": failed,
                      "claims_topped_up": sum(r["topped_up_claims"] for r in records),
                      "behaviour_changed": sum(1 for r in records
                                               if r["coverage"]["behaviour"] != cut[r["id"]]["coverage"]["behaviour"]),
                      **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}
    with open(os.path.join(args.output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    changed = collections.Counter((cut[r["id"]]["coverage"]["behaviour"], r["coverage"]["behaviour"])
                                  for r in records)
    print(f"补标 {summary['run']['claims_topped_up']} 条陈述；记录的行为（原来 -> 补标后）："
          + "，".join(f"{a} -> {b} {n} 条" for (a, b), n in sorted(changed.items())))
    print(f"labels -> {out_path}")
    llm.close()
    nli.close()
    return 1 if failed else 0


def main(argv=None):
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
