"""Step 18: the data of the Trust-Align reproduction, TA's two published training sets as they are
with the questions of the evaluation sets left out (plan, section 32, 10-28).

    # the environment training runs in (trust_align), so that save_to_disk is that datasets version's
    python scripts/train/export_ta_repro.py

SFT_Cited_Text (paths.evidence.sft) goes to <sft-out>/sft/{train,test}, the layout
`scripts/train/train_sft.sh ta-repro` reads. Align_Cited_Text_B (paths.evidence.align) goes to
<dpo-out>/{train,test}, which `scripts/train/train_dpo.sh ta-repro` trains on from TA's SFT checkpoint
120 of that run (configs/default.yaml dpo.starts.ta-repro), once scripts/train/check_dpo_data.py has
looked at it as is.

A record is left out only when the question of its prompt, normalised as stage 2 normalises it, is a
question of an evaluation set (paths.evidence.trust_score). That holds in both splits: the test split
gives the validation loss TA picks its checkpoints by. Every other record is copied in its order with
every column, as TA trained on it: the pairs whose chosen and rejected are the same text stay, and so
do the prompts saved with the chat template, which TA's dpo.py wraps in it a second time. A prompt
that does not parse cannot be checked and is kept (counted).

Each directory gets train.jsonl / test.jsonl with the same rows (the DPO token check hashes them) and
a json of where it came from: the source files' sha256, the records in and out per split, every
record left out (id and question), the repository commit. It is export_stats.json beside sft/ and
manifest.json in the DPO directory, the names train_sft.sh / train_dpo.sh copy next to the model.
An earlier export is not replaced without --force.
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import _split_files, is_refusal, iter_prompt_records, parse_prompt, record_texts  # noqa: E402
from atomic.label import eval_questions  # noqa: E402
from scripts.dpo.dpo_pairs import _commit, _sha256  # noqa: E402
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.train.export_training import hf_available  # noqa: E402

SPLITS = ("train", "test")
RULE = ("plan section 32 (10-28): TA's records as they are, in their order with every column; only those whose "
        "question (normalised as stage 2 does) is a question of the evaluation sets are left out, in both splits")


def question_of(record):
    """The question of a raw record's prompt; None when the prompt does not parse."""
    try:
        return parse_prompt(record_texts(record)[0])[1]
    except ValueError:
        return None


def split_records(records, eval_qs):
    """(kept raw records, left out as {"id", "question"}, ids whose prompt did not parse) of one split,
    from its (id, raw record) pairs in order."""
    kept, left_out, unparsed = [], [], []
    for record_id, record in records:
        question = question_of(record)
        if question is None:
            unparsed.append(record_id)
        elif normalize(question) in eval_qs:
            left_out.append({"id": record_id, "question": question})
            continue
        kept.append(record)
    return kept, left_out, unparsed


def figures_of(records, kept, left_out, unparsed, pairs):
    """What one split holds before and after, for the json and the console."""
    texts = [record_texts(record) for record in kept]
    found = {"records": len(records), "kept": len(kept), "left_out": left_out,
             "left_out_questions": len({normalize(item["question"]) for item in left_out}),
             "unparsed": unparsed, "positive_refuses": sum(is_refusal(chosen) for _, chosen, _ in texts)}
    if pairs:
        found["same_sides"] = sum(chosen == rejected for _, chosen, rejected in texts)
        found["templated_prompts"] = sum("<|start_header_id|>" in prompt for prompt, _, _ in texts)
    return found


def export_set(path, source, out, eval_qs, use_hf, pairs):
    """Write one set's kept records to <out>/{train,test}(.jsonl); (figures per split, inputs' sha256)."""
    figures, inputs = {}, {}
    for split in SPLITS:
        files = _split_files(path, split)
        if not files:
            raise FileNotFoundError(f"{path}/{split} 下没有数据文件")
        records = list(iter_prompt_records(path, source, split))
        kept, left_out, unparsed = split_records(records, eval_qs)
        os.makedirs(out, exist_ok=True)
        _write(os.path.join(out, f"{split}.jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        if use_hf:
            from datasets import Dataset
            shutil.rmtree(os.path.join(out, split), ignore_errors=True)
            Dataset.from_list(kept).save_to_disk(os.path.join(out, split))
        figures[split] = figures_of(records, kept, left_out, unparsed, pairs)
        inputs.update((name, _sha256(name)) for name in files)
    return figures, inputs


def report(source, out, figures, pairs):
    print(f"{source} -> {out}")
    for split, f in figures.items():
        line = (f"  {split}：{f['records']:,} 条，去掉评测题 {f['left_out_questions']} 题、{len(f['left_out'])} 条，"
                f"剩 {f['kept']:,} 条；正例是拒答 {f['positive_refuses'] / max(f['kept'], 1):.1%}")
        if pairs:
            line += f"；正负例一字不差 {f['same_sides']:,} 对，提示词带对话模板 {f['templated_prompts']:,} 对"
        print(line)
        if f["unparsed"]:
            print(f"    提示词解析不出问题的 {len(f['unparsed'])} 条照原样留着（查不了是不是评测题，如 {f['unparsed'][0]}）")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sft-out", default="outputs_train/ta-repro", help="train_sft.sh's <DATA_ROOT>/ta-repro")
    parser.add_argument("--dpo-out", default="outputs_dpo/data/ta-repro", help="train_dpo.sh's <DATA_ROOT>/ta-repro")
    parser.add_argument("--jsonl-only", action="store_true", help="do not write save_to_disk directories")
    parser.add_argument("--force", action="store_true", help="replace an earlier export")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    evidence = cfg["paths"]["evidence"]

    existing = [out for out in (args.sft_out, args.dpo_out) if os.path.exists(out)]
    if existing and not args.force:
        print(f"{'、'.join(existing)} 已存在：可能已经拿去训练过，确认要替换就加 --force。", file=sys.stderr)
        return 1
    eval_qs = eval_questions(evidence.get("trust_score"))
    if not eval_qs:
        print(f"paths.evidence.trust_score（{evidence.get('trust_score')}）下找不到评测集的题，没法去掉评测题。",
              file=sys.stderr)
        return 1
    use_hf = not args.jsonl_only and hf_available()
    if not args.jsonl_only and not use_hf:
        print("（没有 datasets 包，只写 .jsonl；TA 的训练脚本要的 save_to_disk 目录请在 trust_align 环境里导出）")

    sets = (("sft", args.sft_out, os.path.join(args.sft_out, "sft"), "export_stats.json", False),
            ("align", args.dpo_out, args.dpo_out, "manifest.json", True))
    for source, out, data, info, pairs in sets:
        path = evidence.get(source)
        try:
            figures, inputs = export_set(path, source, data, eval_qs, use_hf, pairs)
        except FileNotFoundError as err:
            print(f"paths.evidence.{source}：{err}", file=sys.stderr)
            return 1
        _write(os.path.join(out, info), json.dumps(
            {"row": "ta-repro", "source": path, "rule": RULE, "evaluation_questions": len(eval_qs),
             "commit": _commit(), "written": time.strftime("%Y-%m-%d %H:%M:%S"), "save_to_disk": use_hf,
             "splits": figures, "inputs": inputs}, indent=2, ensure_ascii=False))
        report(source, data + ("" if use_hf else "（只有 .jsonl）"), figures, pairs)
        print(f"  来历和输入文件的 sha256 -> {os.path.join(out, info)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
