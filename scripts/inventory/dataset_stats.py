"""Composition of a dataset on disk, by split and (for ELI5) by subreddit.

    python scripts/inventory/dataset_stats.py eli5                           # path from configs/default.yaml
    python scripts/inventory/dataset_stats.py eli5 --outputs outputs/eli5    # + quality of a finished run

Read-only, CPU only. For every split x group it reports raw records, usable
samples, sentence units (= the minimum number of LLM decomposition calls) and,
for ELI5, how many gold answers look like non-answers (moderator notices, links
to older threads, follow-up questions; a keyword heuristic, so an estimate).
It also reports ids that occur in more than one split. With --outputs it breaks
the unit statuses of a finished run down by group.
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.data import DATASETS, iter_records, samples_from_record  # noqa: E402
from atomic.segment import split_sentences  # noqa: E402

# Looked for in the first 300 characters only: a long real answer may mention an
# older thread in passing, a non-answer opens with it.
_NON_ANSWER = re.compile(
    r"thank you for submitting|has been removed|\bi am a bot\b|message the mod|a quick reminder"
    r"|previous (?:thread|answer|post|response)|older (?:thread|post)|earlier (?:thread|answer)"
    r"|while you wait|not to discourage|follow[- ]?(?:up|on) question|search_bot",
    re.IGNORECASE,
)
_STATUSES = ("passed", "warning", "non_content", "failed", "error")


def scan(dataset, path, dataset_cfg, by):
    """One pass over the raw records -> (per (split, group) stats, id -> group, duplicate ids)."""
    terminators = dataset_cfg.get("sentence_terminators") or ".!?"
    stats = collections.defaultdict(lambda: {
        "records": 0, "samples": 0, "units": 0, "short": 0, "non_answer": 0,
        "unit_counts": [], "examples": []})
    first_split, group_of = {}, {}
    duplicates = collections.Counter()   # (split of first occurrence, split of repeat) -> ids
    for rec in iter_records(path, dataset_cfg.get("files") or "*", None):
        split = rec.get("_split") or "-"
        group = str(rec.get(by) or "-") if by else "-"
        row = stats[(split, group)]
        row["records"] += 1
        for sample in samples_from_record(dataset, rec, dataset_cfg):
            if sample.id in first_split:
                duplicates[(first_split[sample.id], split)] += 1
                continue
            first_split[sample.id] = split
            group_of[sample.id] = group
            n_units = (len(sample.answers) if dataset == "qampari"
                       else len(split_sentences(sample.answer, terminators)))
            row["samples"] += 1
            row["units"] += n_units
            row["unit_counts"].append(n_units)
            row["short"] += n_units <= 1
            if dataset == "eli5" and _NON_ANSWER.search(sample.answer[:300]):
                row["non_answer"] += 1
                if len(row["examples"]) < 2:
                    row["examples"].append(" ".join(sample.answer.split())[:110])
    return stats, group_of, duplicates


def run_quality(outputs, group_of):
    """Unit statuses of a finished run (units*.jsonl in `outputs`), per group."""
    latest = {}
    for file in sorted(glob.glob(os.path.join(outputs, "units*.jsonl"))):
        with open(file, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                latest[record["key"]] = record
    quality = collections.defaultdict(lambda: {
        "samples": set(), "units": 0, "claims": 0, "opinion": 0, **{s: 0 for s in _STATUSES}})
    for record in latest.values():
        row = quality[group_of.get(record["sample_id"], "?")]
        row["samples"].add(record["sample_id"])
        row["units"] += 1
        row[record["status"]] += 1
        if record["status"] in ("passed", "warning"):
            row["claims"] += len(record["claims"])
            row["opinion"] += sum(c.get("type") == "opinion" for c in record["claims"])
    return quality


def _table(header, rows):
    widths = [max(len(str(row[i])) for row in [header] + rows) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(str(cell).ljust(width) if i < 2 else str(cell).rjust(width)
                        for i, (cell, width) in enumerate(zip(row, widths))))


def _pct(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "-"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=list(DATASETS))
    parser.add_argument("path", nargs="?", help="default: paths.datasets.<dataset> in the config")
    parser.add_argument("--by", help="raw record field to group by (default: subreddit for eli5)")
    parser.add_argument("--outputs", help="output directory of a finished run, e.g. outputs/eli5")
    args = parser.parse_args(argv)

    cfg = load_config()
    path = args.path or cfg["paths"]["datasets"][args.dataset]
    by = args.by or ("subreddit" if args.dataset == "eli5" else None)
    # count everything: no split / subreddit filter
    dataset_cfg = {**cfg["datasets"][args.dataset], "split": None, "subreddits": None}
    stats, group_of, duplicates = scan(args.dataset, path, dataset_cfg, by)

    total_samples = sum(row["samples"] for row in stats.values())
    total_units = sum(row["units"] for row in stats.values())
    print(f"== {args.dataset}: {path} ==")
    print(f"samples: {total_samples:,}   units: {total_units:,}   (grouped by: {by or 'split only'})\n")
    header = ["split", by or "group", "records", "samples", "units", "units/sample",
              "median", "<=1 unit", "non-answer?"]
    rows = []
    for (split, group), row in sorted(stats.items()):
        counts = row["unit_counts"]
        rows.append([split, group, f"{row['records']:,}", f"{row['samples']:,}", f"{row['units']:,}",
                     f"{row['units'] / row['samples']:.1f}" if counts else "-",
                     f"{statistics.median(counts):.0f}" if counts else "-",
                     _pct(row["short"], row["samples"]),
                     _pct(row["non_answer"], row["samples"]) if args.dataset == "eli5" else "-"])
    _table(header, rows)

    if by:
        print(f"\n== totals by {by} (all splits) ==")
        totals = collections.defaultdict(lambda: collections.Counter())
        for (_, group), row in stats.items():
            for key in ("samples", "units", "short", "non_answer"):
                totals[group][key] += row[key]
        _table([by, "", "samples", "share", "units", "share", "<=1 unit", "non-answer?"], [
            [group, "", f"{t['samples']:,}", _pct(t["samples"], total_samples), f"{t['units']:,}",
             _pct(t["units"], total_units), _pct(t["short"], t["samples"]),
             _pct(t["non_answer"], t["samples"])]
            for group, t in sorted(totals.items(), key=lambda item: -item[1]["samples"])])

    print("\n== ids that occur in more than one place (the loader keeps the first occurrence) ==")
    if duplicates:
        for (first, repeat), n in sorted(duplicates.items()):
            print(f"  first seen in '{first}', repeated in '{repeat}': {n:,}")
    else:
        print("  none")

    if args.dataset == "eli5":
        print("\n== examples of suspected non-answers ==")
        for (split, group), row in sorted(stats.items()):
            for example in row["examples"]:
                print(f"  [{split}/{group}] {example}")

    quality = None
    if args.outputs:
        quality = run_quality(args.outputs, group_of)
        print(f"\n== unit statuses of the run in {args.outputs}, by {by or 'group'} ==")
        _table([by or "group", "", "samples", "units", *_STATUSES, "claims/unit", "opinion"], [
            [group, "", len(q["samples"]), q["units"], *[_pct(q[s], q["units"]) for s in _STATUSES],
             f"{q['claims'] / (q['passed'] + q['warning']):.2f}" if q["passed"] + q["warning"] else "-",
             _pct(q["opinion"], q["claims"])]
            for group, q in sorted(quality.items(), key=lambda item: -item[1]["units"])])
    return stats, duplicates, quality


if __name__ == "__main__":
    main()
