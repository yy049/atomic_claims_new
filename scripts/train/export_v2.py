"""v2's SFT data: a version's export with the records of another export's datasets added (plan,
section 11-02). The first step of v2 changes which records SFT sees, not how their targets are made.

    # the environment training runs in (trust_align), so that save_to_disk is that datasets version's
    python scripts/train/export_v2.py evidence          # -> outputs_train/evidence-v2/sft
    python scripts/train/export_v2.py align             # the control group, on the same records

It reads <train-root>/<version>/sft (SFT's records so far, kept as they are) and
<extra-root>/<version>/sft (scripts/train/export_training.py on the labelled records of
SFT_Cited_Text that SFT has not seen, with export.test_fraction=0). Of the latter it adds the records
of export.v2_datasets, each to the split the same hash of its question gives every other record.

A record is left out when its question, normalised as stage 2 normalises it,
  - is already in the base export, so that the added records are new questions;
  - is a question of an evaluation set (paths.evidence.trust_score);
  - was judged "same" or "overlap" with an evaluation question (scripts/evaluation/eval_overlap.py).

Writes <train-root>/<version>-v2/sft/{train,test} as `datasets` save_to_disk directories, the same rows
as .jsonl beside them, and <train-root>/<version>-v2/export_stats.json: what each split holds per
dataset, every record left out, the inputs' sha256 and the repository commit. An earlier export is
not replaced without --force.
"""
import argparse
import collections
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.label import eval_questions  # noqa: E402
from scripts.dpo.dpo_pairs import _commit, _sha256  # noqa: E402
from scripts.train.export_training import SPLITS, hf_available, is_test  # noqa: E402

OVERLAP_VERDICTS = ("same", "overlap")


def overlapping_questions(path):
    """The normalised training questions eval_overlap.py's judgments tie to an evaluation question."""
    found = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            judgment = json.loads(line)
            if judgment["verdict"] in OVERLAP_VERDICTS:
                found.add(judgment["pair"].split("|", 1)[1])
    return found


def merge(base, extra, datasets, fraction, eval_qs, overlapping):
    """({split: rows}, left out as {reason: ids}): the base rows as they are, then the added ones."""
    rows = {split: list(base[split]) for split in SPLITS}
    known = {normalize(row["question"]) for split in SPLITS for row in base[split]}
    left_out = {"in_base": [], "evaluation": [], "overlap": []}
    for row in extra:
        if row["dataset"] not in datasets:
            continue
        question = normalize(row["question"])
        if question in known:
            left_out["in_base"].append(row["id"])
        elif question in eval_qs:
            left_out["evaluation"].append(row["id"])
        elif question in overlapping:
            left_out["overlap"].append(row["id"])
        else:
            rows["test" if is_test(row["question"], fraction) else "train"].append(row)
    return rows, left_out


def counts(rows):
    """Records, questions and behaviours per dataset."""
    out = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        mine = [row for row in rows if row["dataset"] == dataset]
        out[dataset] = {"records": len(mine), "questions": len({normalize(row["question"]) for row in mine}),
                        "behaviour": dict(sorted(collections.Counter(row["behaviour"] for row in mine).items()))}
    return out


def refuse_share(figure):
    return figure["behaviour"].get("refuse", 0) / figure["records"] if figure["records"] else 0.0


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="evidence, align or an ablation exported to both roots")
    parser.add_argument("--train-root", default="outputs_train")
    parser.add_argument("--extra-root", default="outputs_train_sft_full")
    parser.add_argument("--overlap", default="outputs_overlap/judgments.jsonl", help="eval_overlap.py's judgments")
    parser.add_argument("--jsonl-only", action="store_true", help="do not write save_to_disk directories")
    parser.add_argument("--force", action="store_true", help="replace an earlier export")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)

    base_dir = os.path.join(args.train_root, args.version)
    extra_dir = os.path.join(args.extra_root, args.version)
    out_dir = os.path.join(args.train_root, f"{args.version}-v2")
    inputs = [os.path.join(base_dir, "sft", f"{split}.jsonl") for split in SPLITS] + [
        os.path.join(extra_dir, "sft", f"{split}.jsonl") for split in SPLITS] + [args.overlap]
    missing = [name for name in inputs if not os.path.exists(name)]
    if missing:
        print(f"找不到 {'、'.join(missing)}：先跑 export_training.py 和 eval_overlap.py。", file=sys.stderr)
        return 1
    if os.path.exists(out_dir) and not args.force:
        print(f"{out_dir} 已存在：可能已经拿去训练过，确认要替换就加 --force。", file=sys.stderr)
        return 1
    with open(os.path.join(base_dir, "export_stats.json"), encoding="utf-8") as f:
        base_stats = json.load(f)
    with open(os.path.join(extra_dir, "export_stats.json"), encoding="utf-8") as f:
        extra_stats = json.load(f)
    if base_stats["targets"] != extra_stats["targets"]:
        print(f"{base_dir} 和 {extra_dir} 的目标配置不同，合起来就不是同一种写法了：\n"
              f"  {base_stats['targets']}\n  {extra_stats['targets']}", file=sys.stderr)
        return 1
    eval_qs = eval_questions(cfg["paths"]["evidence"].get("trust_score"))
    if not eval_qs:
        print(f"paths.evidence.trust_score（{cfg['paths']['evidence'].get('trust_score')}）下找不到评测集的题，"
              "没法去掉评测题。", file=sys.stderr)
        return 1
    use_hf = not args.jsonl_only and hf_available()
    if not args.jsonl_only and not use_hf:
        print("（没有 datasets 包，只写 .jsonl；TA 的训练脚本要的 save_to_disk 目录请在 trust_align 环境里导出）")

    base = {split: read_rows(os.path.join(base_dir, "sft", f"{split}.jsonl")) for split in SPLITS}
    extra = [row for split in SPLITS for row in read_rows(os.path.join(extra_dir, "sft", f"{split}.jsonl"))]
    datasets = cfg["export"]["v2_datasets"]
    rows, left_out = merge(base, extra, datasets, base_stats["test_fraction"], eval_qs,
                           overlapping_questions(args.overlap))

    temp = f"{out_dir}.tmp"
    shutil.rmtree(temp, ignore_errors=True)
    os.makedirs(os.path.join(temp, "sft"))
    figures = {split: counts(rows[split]) for split in SPLITS}
    before = {split: counts(base[split]) for split in SPLITS}
    for split in SPLITS:
        with open(os.path.join(temp, "sft", f"{split}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[split])
        if use_hf:
            from datasets import Dataset
            Dataset.from_list(rows[split]).save_to_disk(os.path.join(temp, "sft", split))
    with open(os.path.join(temp, "export_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"run": base_stats.get("run"), "rule": f"{args.version}-v2", "base": base_dir, "extra": extra_dir,
                   "datasets": datasets, "test_fraction": base_stats["test_fraction"],
                   "targets": base_stats["targets"], "left_out": left_out, "splits": figures,
                   "commit": _commit(), "written": time.strftime("%Y-%m-%d %H:%M:%S"), "save_to_disk": use_hf,
                   "inputs": {name: _sha256(name) for name in inputs}}, f, indent=2, ensure_ascii=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(temp, out_dir)

    print(f"{args.version} -> {out_dir}/sft" + ("" if use_hf else "（只有 .jsonl）"))
    print(f"  没加的：已在原来的导出里 {len(left_out['in_base'])} 条，评测题 {len(left_out['evaluation'])} 条，"
          f"和评测题重合 {len(left_out['overlap'])} 条")
    for split in SPLITS:
        print(f"  {split}：{len(rows[split]):,} 条（原来 {len(base[split]):,} 条）")
        for dataset in datasets:
            old, new = before[split].get(dataset), figures[split].get(dataset)
            if new:
                print(f"    {dataset}：{old['records'] if old else 0:,} → {new['records']:,} 条，目标拒答 "
                      f"{refuse_share(old) if old else 0:.1%} → {refuse_share(new):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
