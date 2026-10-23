"""Step 18: how many records of Trust-Align's SFT set our SFT models have not seen, for DPO pairs.

    python scripts/dpo_sources.py --match outputs_full outputs_extra --out outputs_dpo/sources.json

Read-only, CPU only, a few minutes (stage 1's claims are read once per split). Our SFT models were
trained on the Align records, and on those they mostly repeat their targets (plan, section 32).
Trust-Align trained its SFT on the other set it published, SFT_Cited_Text (paths.evidence.sft), and
its DPO on Align. This takes the SFT_Cited_Text records the way stage 2 would take them
(`atomic.label.select_items`: every record, questions of the evaluation sets left out, a question
only when stage 1 has claims for it) and sorts each question by whether our models have seen it:

  trained     in our SFT training split (<data-root>/<version>/sft/train.jsonl)
  validation  in our validation split (.../test.jsonl), where step 14b picks checkpoints
  new         in neither

Per split of SFT_Cited_Text and dataset it reports the questions and records of each kind and how
many of those records have a refusal as the positive response (Trust-Align's own); the questions
stage 1 has no claims for are counted apart.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.data import DATASETS  # noqa: E402
from atomic.evidence import is_refusal  # noqa: E402
from atomic.label import select_items  # noqa: E402
from select_checkpoint import _jsonl, _write  # noqa: E402

KINDS = ("trained", "validation", "new")
KIND_NAMES = {"trained": "训练过的题", "validation": "验证集的题", "new": "没见过的题"}


def split_questions(path):
    """The normalised questions of one split of our SFT export."""
    return {normalize(line["question"]) for line in _jsonl(path)}


def tally(items, missing, trained, validation):
    """Per dataset and all: for each kind of question, its questions, records, and records whose
    positive response is a refusal; and the questions stage 1 has no claims for."""
    found = collections.defaultdict(lambda: {kind: {"questions": set(), "records": 0, "positive_refuses": 0}
                                             for kind in KINDS})
    for item in items:
        key = normalize(item["question"])
        kind = "trained" if key in trained else "validation" if key in validation else "new"
        for dataset in (item["dataset"], "all"):
            entry = found[dataset][kind]
            entry["questions"].add(key)
            entry["records"] += 1
            entry["positive_refuses"] += is_refusal(item["chosen"])
    figures = {dataset: {kind: {**entry, "questions": len(entry["questions"])} for kind, entry in kinds.items()}
               for dataset, kinds in found.items()}
    figures["no_stage1_claims"] = {"questions": len(missing),
                                   "records": sum(len(entry["records"]) for entry in missing)}
    return figures


def report(name, figures):
    print(f"\n===== {name} =====")
    print("  每格是 题 / 记录 / 正例是拒答的记录；三列依次是" + "、".join(KIND_NAMES[kind] for kind in KINDS))
    for dataset in [d for d in DATASETS if d in figures] + ["all"]:
        if dataset not in figures:
            continue
        cells = []
        for kind in KINDS:
            entry = figures[dataset][kind]
            refuses = entry["positive_refuses"]
            share = f"{refuses / entry['records']:.0%}" if entry["records"] else "—"
            cells.append(f"{entry['questions']:5} / {entry['records']:5} / {refuses:5}（{share}）")
        print(f"  {dataset:8} " + "  |  ".join(cells))
    missing = figures["no_stage1_claims"]
    print(f"  第一阶段没有可用陈述（不能标）：{missing['questions']} 题、{missing['records']} 条记录")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", nargs="+", default=["outputs_full", "outputs_extra"], metavar="DIR",
                        help="stage 1's output roots, as the full labelling run used them")
    parser.add_argument("--data-root", default="outputs_train", help="where <version>/sft/{train,test}.jsonl are")
    parser.add_argument("--version", default="evidence", help="whose split (every version shares it)")
    parser.add_argument("--splits", nargs="+", default=["train", "test"], help="splits of SFT_Cited_Text")
    parser.add_argument("--out", help="also write the figures here as JSON")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.set)
    export = os.path.join(args.data_root, args.version, "sft")
    trained = split_questions(os.path.join(export, "train.jsonl"))
    validation = split_questions(os.path.join(export, "test.jsonl"))
    print(f"我们的划分（{export}）：训练 {len(trained)} 题，验证 {len(validation)} 题")
    found = {}
    for split in args.splits:
        selection = argparse.Namespace(eval=False, source="sft", split=split, keep_eval_overlap=False,
                                       match=args.match, any_split=False, per_dataset=0, all_records=True)
        items, missing = select_items(cfg, selection)
        found[f"sft/{split}"] = tally(items, missing, trained, validation)
    for name, figures in found.items():
        report(name, figures)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        _write(args.out, json.dumps({"match": args.match, "split_of": export, "sources": found},
                                    indent=2, ensure_ascii=False))
        print(f"\n详细结果 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
