"""Fine-tuning data from a labelled run: every record with its target answer, in the two
layouts the Trust-Align training scripts read.

    python scripts/export_training.py outputs_label_full --out-dir outputs_train

For every rule in export.rules it writes
  <out-dir>/<rule>/sft/{train,test}   messages: user = the prompt without its chat template,
                                      assistant = the positive response (SFT_Cited_Text's layout)
  <out-dir>/<rule>/dpo/{train,test}   prompt as the dataset keeps it, chosen = the positive
                                      response, rejected = the dataset's negative one
                                      (Align_Cited_Text_B's layout)
as `datasets` save_to_disk directories - Trust-Align loads <dir>/<split> with load_from_disk,
so its `dataset_mixer` points at <out-dir>/<rule>/sft or <out-dir>/<rule>/dpo - and the
same rows as <split>.jsonl beside them. The rule decides the positive response:
  evidence / certain / follow   the target answer written by --targets, settled and rendered
                                with targets.when_dataset_refuses set to the rule (no model)
  align                         the dataset's own positive response: the control group
Everything else is the same in every version: the records (those with a target and a
non-empty positive response), the prompts, the negative responses and the split. The test
split holds export.test_fraction of the questions, chosen by a hash of the question, with
every record of a question on the same side.

<out-dir>/<rule>/export_stats.json counts, per split and dataset, what the positive
responses do (answer / partial / refuse, the mark on uncertain facts, the sentence about an
unanswered ask-point) against the dataset's own decision, and how many DPO pairs have the
same text on both sides: Align itself has such pairs (the refusal on both sides), and they
teach DPO nothing.

Needs the run's targets.jsonl and the training set the record ids name (paths.evidence.<source>
for "<source>/<split>/<row>"). Without the `datasets` package, or with --jsonl-only, only the
.jsonl files are written.
"""
import argparse
import collections
import copy
import json
import os
import shutil
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import is_refusal, iter_prompt_records, plain_prompt, record_texts  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.targets import render, settle_behaviour  # noqa: E402

TARGET_RULES = ("evidence", "certain", "follow")
CONTROL = "align"
SPLITS = ("train", "test")
FORMATS = ("sft", "dpo")


def is_test(question, fraction):
    """The split of a question, the same for every rule and every record of the question."""
    return zlib.crc32(normalize(question).encode("utf-8")) % 1000 < round(fraction * 1000)


def _row_order(record_id):
    prefix, row = record_id.rsplit("/", 1)
    return prefix, int(row) if row.isdigit() else row


def raw_records(evidence_paths, ids):
    """id -> the raw training record, for the ids, read from the training sets they name."""
    wanted = collections.defaultdict(set)
    for record_id in ids:
        source, split, _ = record_id.split("/", 2)
        wanted[(source, split)].add(record_id)
    found = {}
    for (source, split), keys in sorted(wanted.items()):
        path = evidence_paths.get(source)
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"paths.evidence.{source} 不存在：{path}")
        for record_id, record in iter_prompt_records(path, source, split):
            if record_id in keys:
                found[record_id] = record
    return found


def positive(target, rule, cfg_targets):
    """(text, behaviour) of the target answer when the dataset's refusals are handled by `rule`."""
    settled = settle_behaviour(copy.deepcopy(target), {**cfg_targets, "when_dataset_refuses": rule})
    return render(settled, cfg_targets), settled["behaviour"]


def build(targets, raw, rules, fraction, cfg_targets):
    """({rule: {split: [{"sft": row, "dpo": row}]}}, records left out by reason)."""
    rows = {rule: {split: [] for split in SPLITS} for rule in rules}
    left_out = {"no_positive_response": [], "not_in_dataset": []}
    for record_id in sorted(targets, key=_row_order):
        target = targets[record_id]
        if record_id not in raw:
            left_out["not_in_dataset"].append(record_id)
            continue
        prompt, chosen, rejected = record_texts(raw[record_id])
        if not chosen.strip():
            left_out["no_positive_response"].append(record_id)
            continue
        target.setdefault("readings", [])
        split = "test" if is_test(target["question"], fraction) else "train"
        for rule in rules:
            if rule == CONTROL:
                text, behaviour = chosen, "refuse" if is_refusal(chosen) else "answer"
            else:
                text, behaviour = positive(target, rule, cfg_targets)
            meta = {"id": record_id, "dataset": target["dataset"], "question": target["question"],
                    "dataset_refuses": bool(target["chosen_refuses"]), "behaviour": behaviour}
            rows[rule][split].append({
                "sft": {"messages": [{"role": "user", "content": plain_prompt(prompt)},
                                     {"role": "assistant", "content": text}], **meta},
                "dpo": {"prompt": prompt, "chosen": text, "rejected": rejected, **meta}})
    return rows, left_out


def figures(pairs, cfg_targets):
    """What the positive responses of some rows do."""
    gap = cfg_targets["gap_sentence"].split("{point}")[0].strip()
    texts = [pair["dpo"]["chosen"] for pair in pairs]
    answers = [text for pair, text in zip(pairs, texts) if pair["dpo"]["behaviour"] != "refuse"]
    return {
        "records": len(pairs),
        "questions": len({normalize(pair["dpo"]["question"]) for pair in pairs}),
        "behaviour": dict(sorted(collections.Counter(pair["dpo"]["behaviour"] for pair in pairs).items())),
        "vs_dataset": dict(sorted(collections.Counter(
            ("dataset_refuses" if pair["dpo"]["dataset_refuses"] else "dataset_answers")
            + "__" + pair["dpo"]["behaviour"] for pair in pairs).items())),
        "with_uncertain_mark": sum(cfg_targets["hedge_mark"] in text for text in texts),
        "with_unanswered_sentence": sum(gap in text for text in texts),
        "same_text_as_rejected": sum(pair["dpo"]["chosen"].strip() == pair["dpo"]["rejected"].strip()
                                     for pair in pairs),
        "answer_words_mean": round(sum(len(text.split()) for text in answers) / len(answers), 1) if answers else None,
    }


def stats_of(rule_rows, cfg_targets):
    out = {}
    for split in SPLITS:
        pairs = rule_rows[split]
        out[split] = {"all": figures(pairs, cfg_targets)}
        for dataset in sorted({pair["dpo"]["dataset"] for pair in pairs}):
            out[split][dataset] = figures([p for p in pairs if p["dpo"]["dataset"] == dataset], cfg_targets)
    return out


def write_rule(rule_rows, path, use_hf):
    """The jsonl files, and the save_to_disk directories when `use_hf`."""
    for fmt in FORMATS:
        os.makedirs(os.path.join(path, fmt), exist_ok=True)
        for split in SPLITS:
            data = [pair[fmt] for pair in rule_rows[split]]
            with open(os.path.join(path, fmt, f"{split}.jsonl"), "w", encoding="utf-8") as f:
                for row in data:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if use_hf:
                from datasets import Dataset
                Dataset.from_list(data).save_to_disk(os.path.join(path, fmt, split))


def hf_available():
    try:
        import datasets  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="a run with targets.jsonl, e.g. outputs_label_full")
    parser.add_argument("--out-dir", default="outputs_train")
    parser.add_argument("--rules", nargs="+", metavar="RULE",
                        help=f"default export.rules; any of {', '.join(TARGET_RULES + (CONTROL,))}")
    parser.add_argument("--jsonl-only", action="store_true", help="do not write save_to_disk directories")
    parser.add_argument("--force", action="store_true", help="replace the directory of a rule that exists")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.set)
    rules = args.rules or cfg["export"]["rules"]
    unknown = [rule for rule in rules if rule not in TARGET_RULES + (CONTROL,)]
    if unknown:
        print(f"不认识的规则：{'、'.join(unknown)}（可选 {'、'.join(TARGET_RULES + (CONTROL,))}）", file=sys.stderr)
        return 1
    fraction = cfg["export"]["test_fraction"]
    targets = read_records(os.path.join(args.run_dir, "targets.jsonl"))
    if not targets:
        print(f"{args.run_dir}/targets.jsonl 不存在或是空的：先跑 --targets。", file=sys.stderr)
        return 1
    if not cfg["targets"].get("mark_answer_flips", True):
        older = sum(1 for target in targets.values() if any("support_clear" not in fact for fact in target["pool"]))
        if older:
            print(f"{older} 条目标回答没有记下各事实的支持是否明确（写于这项记录之前），不确定标记会照旧加在"
                  f"只因回答关变化的 ④ 上。先补记：python -m atomic.label --targets --render --output-dir "
                  f"{args.run_dir}", file=sys.stderr)
            return 1
    existing = [rule for rule in rules if os.path.exists(os.path.join(args.out_dir, rule))]
    if existing and not args.force:
        print(f"{args.out_dir} 里已有 {'、'.join(existing)}：可能已经拿去训练过，确认要替换就加 --force。",
              file=sys.stderr)
        return 1
    use_hf = not args.jsonl_only and hf_available()
    if not args.jsonl_only and not use_hf:
        print("（没有 datasets 包，只写 .jsonl；Trust-Align 的训练脚本要的 save_to_disk 目录请在超算上导出）")

    try:
        raw = raw_records(cfg["paths"]["evidence"], targets)
    except FileNotFoundError as err:
        print(err, file=sys.stderr)
        return 1
    rows, left_out = build(targets, raw, rules, fraction, cfg["targets"])
    print(f"{args.run_dir}：{len(targets)} 条目标回答；正例为空的 {len(left_out['no_positive_response'])} 条、"
          f"训练集里找不到的 {len(left_out['not_in_dataset'])} 条不导出")
    sample = rows[rules[0]]
    print(f"验证集：{len({normalize(p['dpo']['question']) for p in sample['test']})} 题、{len(sample['test'])} 条；"
          f"训练集：{len({normalize(p['dpo']['question']) for p in sample['train']})} 题、{len(sample['train'])} 条"
          f"（按问题划分，各版本相同）")
    print(f"{'规则':8}{'划分':6}{'记录':>7}{'回答':>7}{'部分':>6}{'拒答':>7}{'带不确定标记':>10}{'有缺答句':>8}{'正负例相同':>9}")
    os.makedirs(args.out_dir, exist_ok=True)
    for rule in rules:
        stats = stats_of(rows[rule], cfg["targets"])
        for split in SPLITS:
            f = stats[split]["all"]
            b = f["behaviour"]
            print(f"{rule:10}{split:7}{f['records']:7}{b.get('answer', 0):8}{b.get('partial', 0):7}"
                  f"{b.get('refuse', 0):8}{f['with_uncertain_mark']:14}{f['with_unanswered_sentence']:11}"
                  f"{f['same_text_as_rejected']:12}")
        final = os.path.join(args.out_dir, rule)
        temp = os.path.join(args.out_dir, f".{rule}.tmp")
        if os.path.exists(temp):
            shutil.rmtree(temp)
        write_rule(rows[rule], temp, use_hf)
        with open(os.path.join(temp, "export_stats.json"), "w", encoding="utf-8") as f:
            json.dump({"run": args.run_dir, "rule": rule, "test_fraction": fraction,
                       "targets": {key: cfg["targets"][key] for key in
                                   ("when_check_fails", "mark_answer_flips", "hedge_mark", "gap_sentence", "refusal")},
                       "left_out": left_out, **stats}, f, indent=2, ensure_ascii=False)
        if os.path.exists(final):
            shutil.rmtree(final)
        os.replace(temp, final)
    print(f"写到 {args.out_dir}/<规则>/{{sft,dpo}}/{{train,test}}"
          + ("" if use_hf else "（只有 .jsonl）")
          + "；Trust-Align 的 dataset_mixer 指向 <规则>/sft 或 <规则>/dpo 这一层目录")
    return 0


if __name__ == "__main__":
    sys.exit(main())
