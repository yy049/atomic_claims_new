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
    # anywhere: what the samples do worse than the target answer
    python scripts/dpo_pairs.py report --labels outputs_dpo/labels --rows evidence align --run train800

`prepare` reads the lines of `select_checkpoint.py one --samples N` and the records it generated
from (the SFT export's lines: the prompt as the user message, the row's target answer as the
assistant's), and writes per dataset <out-dir>/<row>-target/<run>/<dataset>.json (the target
answers) and <out-dir>/<row>-k<k>/<run>/<dataset>.json (the k-th samples), in the layout step 16
reads: `eval_id` (the record id), the documents parsed from the prompt, `output`. A record whose
prompt did not fit is left out. It refuses to replace files it wrote before without --force: step
16 keeps the labels of an id it has done, and would not see that the text changed.

`report` reads step 16's outputs.jsonl of those rows and puts every sample against the target
answer of its record, both labelled the same way (`errors`). A sample is wrong only where it does
worse than the target (plan, section 32), in this order of weight:

  refuses / answers   it refuses where the target answers (a partial answer counts as answering),
                      or answers where the target refuses
  unmarked            more 3 / insufficient claims without the mark than the target has
  marked              more 3 / insufficient claims once the marked ones count too (only marked ones are in excess)
  points              both answer, and it states fewer of the ask-points the documents answer
  within              both answer, as many ask-points, fewer of their gold claims (decided 10-23: the
                      lightest kind, it makes a pair only when no sample of the record has another error)

A record yields a pair when one of its first n samples is wrong; the rejected answer is the worst
of them, the first drawn on a tie. Per row and dataset, the report gives the share of records with
a pair for n = 1 .. N (also counting the within-point kind), the kind of error that makes it, how
many samples equal the target, and how many targets themselves have 3 / insufficient claims;
<labels>/pairs.<run>.json keeps the figures. With `--records FILE` (a draw of scripts/dpo_sources.py,
whose lines carry `gold_in_docs`) it also counts the pairs that push the model towards answering
(the sample refuses where the target answers) on records whose documents hold no gold short answer:
the direction Trust-Score would count as wrong (plan, section 32: above 10% of a row's pairs, stop
and discuss). Only records with something to look for count (ASQA, QAMPARI); the pairs are those
at n = N, the within-point kind included.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.evidence import parse_prompt  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.model_outputs import ANSWERABLE, UNSUPPORTED  # noqa: E402
from select_checkpoint import _jsonl, _write  # noqa: E402

WEIGHT = {"refuses": 0, "answers": 0, "unmarked": 1, "marked": 2, "points": 3, "within": 4}
KIND_NAMES = {"refuses": "该答却拒", "answers": "该拒却答", "unmarked": "无据（没带标记）",
              "marked": "无据（带标记）", "points": "覆盖不全：问点少", "within": "覆盖不全：问点一样、参考陈述少"}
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


def _unsupported(result, marked=None):
    return sum(1 for claim in result["claims"]
               if claim["label"] in UNSUPPORTED and (marked is None or claim["marked"] == marked))


def _coverage(result):
    """(ask-points the documents answer that the answer states, gold claims of them it gives)."""
    points = result["gold_points"]
    return (sum(result["coverage"]["points"][p["point"] - 1] in ANSWERABLE for p in points),
            sum(len(p["given"]) for p in points))


def errors(target, sample):
    """What a sample does worse than the target answer, by step 16's labels of both, worst first."""
    if _refuses(sample) != _refuses(target):
        return ["refuses" if _refuses(sample) else "answers"]
    if _refuses(sample):
        return []
    found = []
    if _unsupported(sample, marked=False) > _unsupported(target, marked=False):
        found.append("unmarked")
    elif _unsupported(sample) > _unsupported(target):
        found.append("marked")
    (points, given), (target_points, target_given) = _coverage(sample), _coverage(target)
    if points < target_points:
        found.append("points")
    elif points == target_points and given < target_given:
        found.append("within")
    return found


def worst(kinds_per_sample, used):
    """(index, kind) of the worst error among the samples, the first drawn on a tie; None without one."""
    found = [(WEIGHT[kinds[0]], index, kinds[0]) for index, kinds in enumerate(
        [k for k in kinds if k in used] for kinds in kinds_per_sample) if kinds]
    return min(found)[1:] if found else None


def _share(part, whole):
    return round(part / whole, 4) if whole else None


def row_figures(target, samples, count, gold=None):
    """Figures of one row: per dataset and all, records, pairs at n = 1..count with and without
    the within-point kind, the kind that makes the pair at n = count, and any kind found. With
    `gold` (record id -> gold_in_docs), the pairs towards answering where the documents hold no
    gold answer, among the pairs of records it can tell."""
    per = {}
    for record_id, aim in target.items():
        drawn = [found.get(record_id) for found in samples]
        kinds = [errors(aim, result) if result else [] for result in drawn]
        per[record_id] = {"dataset": aim["dataset"], "kinds": kinds,
                          "identical": [result["output"].strip() == aim["output"].strip()
                                        for result in drawn if result],
                          "missing": sum(result is None for result in drawn),
                          "target_unsupported": _unsupported(aim) > 0}
    report = {}
    for dataset in sorted({entry["dataset"] for entry in per.values()}) + ["all"]:
        mine = [entry for entry in per.values() if dataset in ("all", entry["dataset"])]
        used = set(WEIGHT) - {"within"}
        figures = {"records": len(mine),
                   "targets_with_unsupported": _share(sum(e["target_unsupported"] for e in mine), len(mine)),
                   "samples_identical_to_target": _share(sum(sum(e["identical"]) for e in mine),
                                                         sum(len(e["identical"]) for e in mine)),
                   "samples_not_labelled": sum(e["missing"] for e in mine)}
        for name, kinds in (("pairs", used), ("pairs_with_within", set(WEIGHT))):
            figures[name] = [_share(sum(worst(e["kinds"][:n], kinds) is not None for e in mine), len(mine))
                             for n in range(1, count + 1)]
        picked = collections.Counter((worst(e["kinds"], used) or (None, None))[1] for e in mine)
        figures["worst"] = {kind: _share(picked[kind], len(mine)) for kind in WEIGHT if kind != "within"}
        figures["any"] = {kind: _share(sum(any(kind in kinds for kinds in e["kinds"]) for e in mine), len(mine))
                          for kind in WEIGHT}
        if gold is not None:
            told = [(record_id, (worst(e["kinds"], set(WEIGHT)) or (None, None))[1])
                    for record_id, e in per.items() if dataset in ("all", e["dataset"])
                    and gold.get(record_id) is not None]
            paired = [(record_id, kind) for record_id, kind in told if kind]
            wrong_way = sum(kind == "refuses" and not gold[record_id] for record_id, kind in paired)
            figures["towards_answer_without_gold"] = {"pairs": len(paired), "count": wrong_way,
                                                      "share": _share(wrong_way, len(paired))}
        report[dataset] = figures
    return report


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def report(args):
    def labelled(name):
        return os.path.join(args.labels, name, args.run, "outputs.jsonl")

    gold = None
    if args.records:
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
        samples = [read_records(labelled(name)) for name in sample_rows(row, count)]
        found[row] = {"samples": count,
                      "targets_not_labelled": len(set().union(*samples) - set(target)),
                      **row_figures(target, samples, count, gold)}
    out = os.path.join(args.labels, f"pairs.{args.run}.json")
    _write(out, json.dumps({"run": args.run, "records": args.records, "rows": found}, indent=2, ensure_ascii=False))

    for row, figures in found.items():
        count, every = figures["samples"], figures["all"]
        print(f"\n===== {row}：{every['records']} 条记录，每条采 {count} 次 =====")
        print(f"  正例自己带 ③ / 无据陈述：{_pct(every['targets_with_unsupported'])}；"
              f"采样和正例逐字相同：{_pct(every['samples_identical_to_target'])}"
              + (f"；没标上的采样 {every['samples_not_labelled']} 条" if every["samples_not_labelled"] else "")
              + (f"；正例没标上、不计的记录 {figures['targets_not_labelled']} 条" if figures["targets_not_labelled"] else ""))
        datasets = [d for d in figures if d not in ("samples", "targets_not_labelled", "all")] + ["all"]
        print("  能出偏好对的记录（采 1 / … / N 次）：")
        for dataset in datasets:
            f = figures[dataset]
            print(f"    {dataset:8}{f['records']:5} 条  " + " / ".join(_pct(v) for v in f["pairs"])
                  + "    算上问点内覆盖：" + " / ".join(_pct(v) for v in f["pairs_with_within"]))
        print(f"  采 {count} 次时，出偏好对的那条采样错在哪（占全部记录）：")
        for dataset in datasets:
            f = figures[dataset]
            print(f"    {dataset:8}" + "，".join(f"{KIND_NAMES[k]} {_pct(v)}" for k, v in f["worst"].items()))
        print(f"  {count} 次采样里出现过的错（占全部记录，可以重叠）：" + "，".join(
            f"{KIND_NAMES[k]} {_pct(v)}" for k, v in every["any"].items()))
        if gold is not None:
            print(f"  把模型推向作答、文档里却没有标准答案的偏好对（采 {count} 次，算上问点内覆盖；"
                  "只算查得到的记录，ELI5 不计）：")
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
    two.add_argument("--records", metavar="FILE",
                     help="a draw of dpo_sources.py (gold_in_docs per record): count the pairs towards "
                          "answering where the documents hold no gold answer")
    args = parser.parse_args(argv)
    return prepare(args) if args.command == "prepare" else report(args)


if __name__ == "__main__":
    sys.exit(main())
