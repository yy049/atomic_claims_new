"""Entry point of stage 2: python -m atomic.label --per-dataset 200 --output-dir outputs_pilot

Takes questions from a training-side set that ships the retrieved documents
(paths.evidence.<source>), attaches the atomic claims stage 1 produced for the
same questions (--match, default outputs_full), and labels every claim with the
three gates of atomic/gates.py.

Outputs under <output-dir>/:
  selection.jsonl   the questions chosen and how many claims each brings
  labels.jsonl      one line per question: ask-points, labelled claims, coverage
                    (append-only: a rerun continues where the last one stopped)
  errors.jsonl      questions that failed in this run, with the reason

    python -m atomic.label --relabel --output-dir outputs_pilot_v3
applies the current label rule to a finished run without calling any model.

    python -m atomic.label --responses --output-dir outputs_pilot_v3
labels the claims of the positive and negative responses of the same questions
(atomic/responses.py).
  stats.json        label distribution, coverage and consistency figures
"""
import argparse
import asyncio
import collections
import glob
import hashlib
import json
import os
import sys
import time

from .checks import contains_term, normalize
from .config import load_config
from .data import _read_file, iter_samples
from .evidence import is_refusal, iter_prompt_samples
from .gates import LABELS, Gates, relabel
from .llm import LLMClient
from .nli import NLIService

DATASETS = ("asqa", "qampari", "eli5")      # also the priority when a question is in several


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="align", help="key under paths.evidence (default align)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--match", default="outputs_full", help="root of the stage-1 outputs")
    parser.add_argument("--per-dataset", type=int, default=200, help="questions per dataset")
    parser.add_argument("--output-dir", default="outputs_pilot")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--keep-eval-overlap", action="store_true",
                        help="do not drop questions that also occur in the evaluation sets")
    parser.add_argument("--mock", action="store_true",
                        help="local debugging: fake LLM server + lexical NLI, no GPU needed")
    parser.add_argument("--responses", action="store_true",
                        help="label the positive and negative responses of the questions of a "
                             "finished run in --output-dir (see atomic/responses.py)")
    parser.add_argument("--relabel", action="store_true",
                        help="apply the current label rule to the labels.jsonl in --output-dir "
                             "(no models, no datasets needed); the old file is kept as .bak")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def _order(question):
    return hashlib.md5(normalize(question).encode("utf-8")).hexdigest()


def eval_questions(path):
    found = set()
    for file in sorted(glob.glob(os.path.join(path or "", "*_eval_*.json"))):
        found |= {normalize(record.get("question") or "") for record in _read_file(file, None)}
    return found


def stage1_claims(root, wanted, factual_only):
    """normalised question -> {dataset: {"ids": [...], "claims": [...]}} from the stage-1
    outputs, for training-split samples whose question is in `wanted`."""
    found = collections.defaultdict(dict)
    for dataset in DATASETS:
        path = os.path.join(root, dataset, "claims.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)
                key = normalize(sample["question"])
                if key not in wanted or sample.get("split") not in ("train", None):
                    continue
                entry = found[key].setdefault(dataset, {"ids": [], "claims": [], "seen": set()})
                entry["ids"].append(sample["id"])
                for claim in sample["claims"]:
                    text = normalize(claim["text"])
                    if text in entry["seen"] or (factual_only and claim.get("type") == "opinion"):
                        continue
                    entry["seen"].add(text)
                    entry["claims"].append({"text": claim["text"], "flags": claim.get("flags", [])})
    return found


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


def select_items(cfg, args):
    """Deterministic choice of `per_dataset` questions per dataset, with evidence and claims."""
    labeling = cfg["labeling"]
    evidence = cfg["paths"]["evidence"]
    by_question = {}
    parsed = failed = 0
    for sample in iter_prompt_samples(evidence[args.source], args.source, splits=(args.split,)):
        if sample.meta.get("parse_error"):
            failed += 1
            continue
        parsed += 1
        by_question.setdefault(normalize(sample.question), sample)     # first record per question
    print(f"{args.source}/{args.split}: {parsed} 条记录解析成功，{failed} 条失败，"
          f"{len(by_question)} 个不同的问题")
    if not args.keep_eval_overlap:
        overlap = set(by_question) & eval_questions(evidence.get("trust_score"))
        for key in overlap:
            del by_question[key]
        print(f"去掉同时出现在评测集里的问题：{len(overlap)} 个")

    claims = stage1_claims(args.match, set(by_question), labeling["factual_only"])
    pools = collections.defaultdict(list)
    for key, sample in by_question.items():
        dataset = next((d for d in DATASETS if claims.get(key, {}).get(d, {}).get("claims")), None)
        if dataset:
            pools[dataset].append((key, sample))
    items = []
    for dataset in DATASETS:
        pool = sorted(pools[dataset], key=lambda pair: _order(pair[1].question))
        print(f"  {dataset}: 可用 {len(pool)} 题，取 {min(len(pool), args.per_dataset)} 题")
        for key, sample in pool[:args.per_dataset]:
            entry = claims[key][dataset]
            kept = entry["claims"][:labeling["max_claims"]]
            items.append({
                "id": sample.id, "dataset": dataset, "question": sample.question,
                "docs": sample.docs, "chosen": sample.chosen, "rejected": sample.rejected,
                "gold_ids": entry["ids"],
                "truncated_claims": len(entry["claims"]) - len(kept),
                "claims": [{"cid": f"g{n}", **claim} for n, claim in enumerate(kept)],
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
    return items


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
            "questions": len(rows),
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


async def run(args):
    if args.relabel:
        return relabel_run(args.output_dir)
    cfg = load_config(args.config, args.set)
    mock_server = None
    if args.mock:
        from .mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")

    try:
        if args.responses:
            from .responses import run as run_responses
            return await run_responses(cfg, args.output_dir)
        return await run_gold(cfg, args)
    finally:
        if mock_server:
            mock_server.shutdown()
            mock_server.server_close()


async def run_gold(cfg, args):
    os.makedirs(args.output_dir, exist_ok=True)
    labels_path = os.path.join(args.output_dir, "labels.jsonl")
    items = select_items(cfg, args)
    with open(os.path.join(args.output_dir, "selection.jsonl"), "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps({"id": item["id"], "dataset": item["dataset"],
                                "question": item["question"], "claims": len(item["claims"]),
                                "gold_ids": item["gold_ids"]}, ensure_ascii=False) + "\n")
    if not items:
        print("没有选出任何题目：检查 --match 目录和 paths.evidence 配置。", file=sys.stderr)
        return 1

    done = read_records(labels_path)
    todo = [item for item in items if item["id"] not in done]
    print(f"选中 {len(items)} 题，共 {sum(len(i['claims']) for i in items)} 条陈述；"
          f"已完成 {len(items) - len(todo)} 题，待处理 {len(todo)} 题")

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
        async def one(item):
            nonlocal finished, failed
            async with slots:
                try:
                    record = await gates.label_item(item)
                except Exception as err:        # the item is retried on the next run
                    failed += 1
                    print(f"[error] {item['id']}: {err!r}", file=sys.stderr)
                    errors.write(json.dumps({"id": item["id"], "dataset": item["dataset"],
                                             "question": item["question"], "error": repr(err)},
                                            ensure_ascii=False) + "\n")
                    errors.flush()
                    return
            done[item["id"]] = record
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 25 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 题 "
                      f"({finished / (time.time() - started):.2f}/s)", flush=True)

        await asyncio.gather(*(one(item) for item in todo))

    records = [done[item["id"]] for item in items if item["id"] in done]
    elapsed = time.time() - started
    summary = summarize(records)
    summary["run"] = {
        "seconds": round(elapsed, 1), "items_done_now": finished, "items_failed": failed,
        **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}
    with open(os.path.join(args.output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=2, ensure_ascii=False))
    print(f"labels -> {labels_path}")

    llm.close()
    nli.close()
    return 1 if failed else 0


def main(argv=None):
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
