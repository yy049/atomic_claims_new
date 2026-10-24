"""Step 18: DPO preference pairs from the SFT models' own samples on their training records.

    # GPU node, an environment with vLLM (trust_eval): N answers per record at temperature 1.0
    python scripts/select_checkpoint.py one outputs_models/sft-evidence/checkpoint-408 \\
        outputs_diag/evidence-train800-input.jsonl outputs_dpo/samples/evidence-train800 \\
        --samples 4 --set select.temperature=1.0
    # anywhere: step 16's generation files, the target answer as one more row
    python scripts/dpo_pairs.py prepare outputs_dpo/samples/evidence-train800.jsonl \\
        outputs_diag/evidence-train800-input.jsonl --row evidence --run train800 --out-dir outputs_dpo/outputs
    # labelled as step 16 labels model outputs, against the training-side records
    python -m atomic.label --outputs outputs_dpo/outputs --run train800 --from outputs_label_full \\
        --rows evidence-target evidence-k1 evidence-k2 evidence-k3 evidence-k4 --output-dir outputs_dpo/labels
    # anywhere: what the samples do worse than the target answer (FILE: gold_in_docs of every record)
    python scripts/dpo_pairs.py report --labels outputs_dpo/labels --rows evidence align --run train800 \\
        --records FILE

`prepare` reads the lines of `select_checkpoint.py one --samples N` and the records it generated
from (the SFT export's lines: the prompt as the user message, the row's target answer as the
assistant's), and writes per dataset <out-dir>/<row>-target/<run>/<dataset>.json (the target
answers) and <out-dir>/<row>-k<k>/<run>/<dataset>.json (the k-th samples), in the layout step 16
reads: `eval_id` (the record id), the documents parsed from the prompt, `output`. A record whose
prompt did not fit is left out. It refuses to replace files it wrote before without --force: step
16 keeps the labels of an id it has done, and would not see that the text changed.

`report` reads step 16's outputs.jsonl of those rows and puts every sample against the target
answer of its record, both labelled the same way (`error`). A sample is wrong only where it does
worse than the target (plan, section 32; the kinds and filters as settled on 10-24), in this order
of weight:

  refuses / answers   it refuses where the target answers (a partial answer counts as answering),
                      or answers where the target refuses; an answer with a 1 / 4 claim is not
                      worse than the target's refusal (F4)
  points              both answer, and it states fewer of the ask-points the documents answer

A record yields a pair when one of its first n samples is wrong; the rejected answer is the worst
of them, the first drawn on a tie. Two kinds of record yield none whatever the samples do
(`held_back`): the target refuses although a gold short answer is in the documents (F2), and the
target answers without a 1 / 4 claim (F3). F2 reads `gold_in_docs` from `--records FILE` (a draw
of scripts/dpo_sources.py, or any jsonl with an id and `gold_in_docs` per record), which must name
every record; where there is nothing to look for (ELI5, `gold_in_docs` null) F2 does not apply.

Per row and dataset, the report gives the share of records with a pair for n = 1 .. N, the kind
of error that makes it, the records F2 and F3 hold back from a pair, and how many samples equal
the target; <labels>/pairs.<run>.json keeps the figures. It also counts the pairs that push the
model towards answering (the sample refuses where the target answers) on records whose documents
hold no gold short answer: the direction Trust-Score would count as wrong (plan, section 32: above
10% of a row's pairs, stop and discuss). Only records with something to look for count (ASQA,
QAMPARI); the pairs are those at n = N.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.evidence import parse_prompt  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.model_outputs import ANSWERABLE  # noqa: E402
from atomic.targets import WRITABLE  # noqa: E402
from select_checkpoint import _jsonl, _write  # noqa: E402

WEIGHT = {"refuses": 0, "answers": 0, "points": 1}
KIND_NAMES = {"refuses": "该答却拒", "answers": "该拒却答", "points": "问点少"}
HELD_BACK = {"gold_in_docs": "目标拒答、文档里有标准答案（F2）", "ungrounded": "目标作答、没有 ①/④ 陈述（F3）"}
TARGET = "target"


def sample_rows(row, count):
    return [f"{row}-k{k}" for k in range(1, count + 1)]


# ------------------------------------------------------------------ prepare

def prepare(args):
    lines = _jsonl(args.generations)
    records = {record["id"]: record for record in _jsonl(args.records)}
    count = max(len(line.get("samples") or [line]) for line in lines)
    files = {}                                  # (row, dataset) -> items
    skipped = collections.Counter()
    for line in lines:
        drawn = line.get("samples") or [line]
        if line["finish_reason"] == "prompt_too_long":
            skipped["prompt_too_long"] += 1
            continue
        record = records.get(line["id"])
        if record is None:
            skipped["not_in_records"] += 1
            continue
        _, _, docs = parse_prompt(record["messages"][0]["content"])
        base = {"eval_id": line["id"], "question": line["question"],
                "docs": [{"title": doc.title, "text": doc.text} for doc in docs]}
        texts = [(TARGET, record["messages"][-1]["content"], "target")] + [
            (name, sample["output"], sample["finish_reason"]) for name, sample in
            zip([f"k{k}" for k in range(1, count + 1)], drawn)]
        for name, text, finish in texts:
            files.setdefault((f"{args.row}-{name}", line["dataset"]), []).append(
                {**base, "output": text, "finish_reason": finish})
    paths = {key: os.path.join(args.out_dir, key[0], args.run, f"{key[1]}.json") for key in files}
    existing = [path for path in paths.values() if os.path.exists(path)]
    if existing and not args.force:
        print(f"{existing[0]} 等 {len(existing)} 个文件已存在；第 16 步按编号接着做，换了文字也不会重标。"
              "确实要替换，先删掉对应的标注目录，再加 --force。", file=sys.stderr)
        return 1
    for key, items in sorted(files.items()):
        os.makedirs(os.path.dirname(paths[key]), exist_ok=True)
        _write(paths[key], json.dumps({"data": items}, ensure_ascii=False))
    kept = len(lines) - sum(skipped.values())
    print(f"{args.row}：{kept} 条记录，每条正例 1 条、采样 {count} 条 -> {args.out_dir}/{args.row}-*/{args.run}/"
          + ("；跳过 " + "，".join(f"{name} {n} 条" for name, n in skipped.items()) if skipped else ""))
    print("第 16 步的 --rows：" + " ".join([f"{args.row}-{TARGET}"] + sample_rows(args.row, count)))
    return 0


# ------------------------------------------------------------------ report

def _refuses(result):
    return result["behaviour"] == "refuse"


def _grounded(result):
    """Whether the answer states a claim labelled 1 / 4 (supported, answers an ask-point)."""
    return any(claim["label"] in WRITABLE for claim in result["claims"])


def _points(result):
    """The ask-points the documents answer that the answer states."""
    return sum(result["coverage"]["points"][p["point"] - 1] in ANSWERABLE for p in result["gold_points"])


def error(target, sample):
    """What a sample does worse than the target answer, by step 16's labels of both; None if nothing."""
    if _refuses(sample) != _refuses(target):
        if not _refuses(sample) and _grounded(sample):
            return None                                     # F4
        return "refuses" if _refuses(sample) else "answers"
    if not _refuses(sample) and _points(sample) < _points(target):
        return "points"
    return None


def held_back(target, gold_in_docs):
    """Why a record yields no pair whatever its samples do (a key of HELD_BACK), or None."""
    if _refuses(target):
        return "gold_in_docs" if gold_in_docs else None     # F2
    return None if _grounded(target) else "ungrounded"      # F3


def worst(kinds):
    """(index, kind) of the worst error among the samples, the first drawn on a tie; None without one."""
    found = [(WEIGHT[kind], index, kind) for index, kind in enumerate(kinds) if kind]
    return min(found)[1:] if found else None


def _share(part, whole):
    return round(part / whole, 4) if whole else None


def row_figures(target, samples, count, gold):
    """Figures of one row: per dataset and all, records, pairs at n = 1..count, the kind that makes
    the pair at n = count, the records F2 / F3 hold back from a pair, and among the pairs of records
    with something to look for (`gold`: record id -> gold_in_docs), those towards answering where
    the documents hold no gold answer."""
    per = {}
    for record_id, aim in target.items():
        drawn = [found.get(record_id) for found in samples]
        kinds = [error(aim, result) if result else None for result in drawn]
        reason = held_back(aim, gold[record_id]) if worst(kinds) else None
        per[record_id] = {"dataset": aim["dataset"], "kinds": [None] * len(kinds) if reason else kinds,
                          "held_back": reason, "gold": gold[record_id],
                          "identical": [result["output"].strip() == aim["output"].strip()
                                        for result in drawn if result],
                          "missing": sum(result is None for result in drawn)}
    report = {}
    for dataset in sorted({entry["dataset"] for entry in per.values()}) + ["all"]:
        mine = [entry for entry in per.values() if dataset in ("all", entry["dataset"])]
        picked = collections.Counter((worst(e["kinds"]) or (None, None))[1] for e in mine)
        figures = {"records": len(mine),
                   "pairs": [_share(sum(worst(e["kinds"][:n]) is not None for e in mine), len(mine))
                             for n in range(1, count + 1)],
                   "worst": {kind: _share(picked[kind], len(mine)) for kind in WEIGHT},
                   "held_back": {reason: _share(sum(e["held_back"] == reason for e in mine), len(mine))
                                 for reason in HELD_BACK},
                   "samples_identical_to_target": _share(sum(sum(e["identical"]) for e in mine),
                                                         sum(len(e["identical"]) for e in mine)),
                   "samples_not_labelled": sum(e["missing"] for e in mine)}
        paired = [e for e in mine if e["gold"] is not None and worst(e["kinds"])]
        wrong_way = sum(worst(e["kinds"])[1] == "refuses" and not e["gold"] for e in paired)
        figures["towards_answer_without_gold"] = {"pairs": len(paired), "count": wrong_way,
                                                  "share": _share(wrong_way, len(paired))}
        report[dataset] = figures
    return report


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def report(args):
    def labelled(name):
        return os.path.join(args.labels, name, args.run, "outputs.jsonl")

    gold = {line["id"]: line.get("gold_in_docs") for line in _jsonl(args.records)}
    found = {}
    for row in args.rows:
        target = read_records(labelled(f"{row}-{TARGET}"))
        count = 0
        while os.path.exists(labelled(f"{row}-k{count + 1}")):
            count += 1
        if not target or not count:
            print(f"{row}：{args.labels} 下没有 {row}-{TARGET} 或 {row}-k1 的 {args.run} 标注。", file=sys.stderr)
            return 1
        unknown = sorted(set(target) - set(gold))
        if unknown:
            print(f"{row}：{len(unknown)} 条记录不在 {args.records} 里（如 {unknown[0]}），定不了 F2。", file=sys.stderr)
            return 1
        samples = [read_records(labelled(name)) for name in sample_rows(row, count)]
        found[row] = {"samples": count,
                      "targets_not_labelled": len(set().union(*samples) - set(target)),
                      **row_figures(target, samples, count, gold)}
    out = os.path.join(args.labels, f"pairs.{args.run}.json")
    _write(out, json.dumps({"run": args.run, "records": args.records, "rows": found}, indent=2, ensure_ascii=False))

    for row, figures in found.items():
        count, every = figures["samples"], figures["all"]
        print(f"\n===== {row}：{every['records']} 条记录，每条采 {count} 次 =====")
        print(f"  采样和正例逐字相同：{_pct(every['samples_identical_to_target'])}"
              + (f"；没标上的采样 {every['samples_not_labelled']} 条" if every["samples_not_labelled"] else "")
              + (f"；正例没标上、不计的记录 {figures['targets_not_labelled']} 条" if figures["targets_not_labelled"] else ""))
        datasets = [d for d in figures if d not in ("samples", "targets_not_labelled", "all")] + ["all"]
        print("  能出偏好对的记录（采 1 / … / N 次）：")
        for dataset in datasets:
            f = figures[dataset]
            print(f"    {dataset:8}{f['records']:5} 条  " + " / ".join(_pct(v) for v in f["pairs"]))
        print(f"  采 {count} 次时，出偏好对的那条采样错在哪（占全部记录）：")
        for dataset in datasets:
            f = figures[dataset]
            print(f"    {dataset:8}" + "，".join(f"{KIND_NAMES[k]} {_pct(v)}" for k, v in f["worst"].items()))
        print("  本来能出对、被拦下的记录（占全部记录）：")
        for dataset in datasets:
            f = figures[dataset]
            print(f"    {dataset:8}" + "，".join(f"{HELD_BACK[r]} {_pct(v)}" for r, v in f["held_back"].items()))
        print(f"  把模型推向作答、文档里却没有标准答案的偏好对（采 {count} 次；只算查得到的记录，ELI5 不计）：")
        for dataset in datasets:
            towards = figures[dataset]["towards_answer_without_gold"]
            if towards["pairs"]:
                print(f"    {dataset:8}{towards['count']} / {towards['pairs']}（{_pct(towards['share'])}）")
    print(f"\n详细结果 -> {out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("prepare", help="step 16's generation files from the samples and the target answers")
    one.add_argument("generations", help="the .jsonl of select_checkpoint.py one --samples N")
    one.add_argument("records", help="the records it generated from (an SFT export's lines)")
    one.add_argument("--row", required=True, help="evidence, align, ...: rows <row>-target, <row>-k1 .. are written")
    one.add_argument("--run", required=True, help="the run directory under each row, e.g. train800")
    one.add_argument("--out-dir", default="outputs_dpo/outputs")
    one.add_argument("--force", action="store_true", help="replace the files of an earlier prepare")
    two = sub.add_parser("report", help="what the samples do worse than the target answers")
    two.add_argument("--labels", default="outputs_dpo/labels", help="step 16's --output-dir")
    two.add_argument("--rows", nargs="+", required=True)
    two.add_argument("--run", required=True)
    two.add_argument("--records", metavar="FILE", required=True,
                     help="gold_in_docs of every record (a draw of dpo_sources.py): F2, and the pairs "
                          "towards answering where the documents hold no gold answer")
    args = parser.parse_args(argv)
    return prepare(args) if args.command == "prepare" else report(args)


if __name__ == "__main__":
    sys.exit(main())
