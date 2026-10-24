"""Export a finished run as CSV tables for manual review, one row per sentence.

    python scripts/annotation/export_csv.py outputs_full/asqa                 # full table + 200-row sample
    python scripts/annotation/export_csv.py outputs_full/asqa --sample 300 --seed 1

Written next to claims.jsonl:
  <dataset>_sentences.csv     every sentence with the claims it was split into
  <dataset>_sample_<N>.csv    N rows drawn at random for annotation, stratified by status

The files are UTF-8 with a byte-order mark, so Excel and WPS show them correctly;
the claims of a sentence share one cell, one numbered line each. A cell that would
start with = + - or @ gets a leading apostrophe: spreadsheets otherwise run it as a
formula (about half of the ASQA sample ids start with "-").

The ASQA short answers come from the original dataset (paths.datasets.asqa in the
config, or --data). Without access to it the column is left empty.
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.data import iter_samples  # noqa: E402

STATUS = {"passed": "通过", "warning": "警告", "non_content": "无信息句", "failed": "失败",
          "error": "出错"}
ISSUE = {
    "incomplete": "不完整", "unsupported": "无依据", "missing_number": "数字缺失",
    "unsupported_number": "数字无依据", "missing_term": "简答未保留", "not_atomic": "原子性",
    "not_self_contained": "独立性", "wrong_non_content": "误判为无信息句", "empty": "无陈述",
    "output_truncated": "输出超长", "request_rejected": "请求被拒", "missing_answer": "未含答案",
    "not_equivalent": "与问答不等价", "error": "请求出错", "garbled_text": "字符损坏",
}
ANNOTATION = ["忠实(不编造)", "完整(不缺失)", "原子性", "独立性", "备注"]
# Share of the sample given to each status; "passed" gets whatever is left.
SAMPLE_SHARE = {"failed": 0.10, "warning": 0.20, "non_content": 0.10}


def excel_safe(value):
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def claims_cell(sample, unit):
    """The claims of one sentence as numbered lines, with what a reviewer should know."""
    lines = []
    if unit["status"] == "failed":      # kept apart from the verified claims in the output too
        for n, claim in enumerate(unit.get("unverified_claims") or [], 1):
            lines.append(f"{n}. {claim['text']} [未验证]")
        return lines
    for claim in sample["claims"]:
        if unit["idx"] not in claim["sources"]:
            continue
        notes = []
        if claim.get("type") == "opinion":
            notes.append("观点")
        if claim.get("flags"):
            notes.append("未通过: " + "、".join(ISSUE.get(f, f) for f in claim["flags"]))
        merged = [str(idx + 1) for idx in claim["sources"] if idx != unit["idx"]]
        if merged:
            notes.append(f"与第 {'、'.join(merged)} 句的陈述合并")
        lines.append(f"{len(lines) + 1}. {claim['text']}" + "".join(f" [{note}]" for note in notes))
    return lines


def short_answers_cell(qa_pairs):
    return "\n".join(f"{n}. {pair['question']} → {' / '.join(pair['short_answers'])}"
                     for n, pair in enumerate(qa_pairs, 1))


def load_qa_pairs(dataset, path):
    """sample id -> ASQA qa_pairs, or {} when the original dataset cannot be read here."""
    if dataset != "asqa":
        return {}
    cfg = {**load_config()["datasets"]["asqa"], "split": None}
    try:
        return {sample.id: sample.qa_pairs for sample in iter_samples("asqa", path, cfg)}
    except Exception as err:
        print(f"注意：读不到 ASQA 原始数据集（{path}：{err!r}），“简答”一列留空。"
              "在有数据集的机器上运行，或用 --data 指定路径。", file=sys.stderr)
        return {}


def build_rows(samples, qa_pairs):
    """(header, rows); each row also carries its status under the key None for sampling."""
    dataset = samples[0]["dataset"]
    qampari = dataset == "qampari"
    unit_name, index_name, total_name = (("答案实体", "答案序", "答案总数") if qampari
                                         else ("原句", "句序", "总句数"))
    header = ["序号", "数据划分"]
    if dataset == "eli5":
        header.append("子版块")
    header += ["样本ID", "问题"]
    if dataset == "asqa":
        header.append("简答")
    if not qampari:
        header.append("完整答案")
    header += [index_name, total_name, unit_name, "状态", "未通过的校验项", "陈述数", "拆分出的陈述"]
    header += ANNOTATION

    rows = []
    for sample in sorted(samples, key=lambda s: (s.get("split") or "", s["id"])):
        for unit in sample["units"]:
            claims = claims_cell(sample, unit)
            row = {
                "序号": len(rows) + 1, "数据划分": sample.get("split", ""),
                "子版块": sample.get("subreddit", ""), "样本ID": sample["id"],
                "问题": sample["question"],
                "简答": short_answers_cell(qa_pairs.get(sample["id"], [])),
                "完整答案": sample.get("answer", ""),
                index_name: unit["idx"] + 1, total_name: len(sample["units"]),
                unit_name: unit["text"], "状态": STATUS.get(unit["status"], unit["status"]),
                "未通过的校验项": "、".join(ISSUE.get(code, code) for code in unit.get("issues", [])),
                "陈述数": len(claims), "拆分出的陈述": "\n".join(claims),
                None: unit["status"],
            }
            rows.append(row)
    return header, rows


def pick_sample(rows, size, seed):
    rng = random.Random(seed)
    pools = collections.defaultdict(list)
    for row in rows:
        pools["failed" if row[None] == "error" else row[None]].append(row)
    chosen = []
    for status, share in SAMPLE_SHARE.items():
        chosen += rng.sample(pools[status], min(len(pools[status]), round(size * share)))
    chosen += rng.sample(pools["passed"], min(len(pools["passed"]), size - len(chosen)))
    return sorted(chosen, key=lambda row: row["序号"])


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow([excel_safe(row.get(column, "")) for column in header])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outputs", help="directory with claims.jsonl, e.g. outputs_full/asqa")
    parser.add_argument("--sample", type=int, default=200, help="rows in the sample table (0: none)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random sample")
    parser.add_argument("--data", help="original dataset, for the ASQA short answers "
                                       "(default: paths.datasets.asqa in the config)")
    parser.add_argument("--out-dir", help="where to write the CSV files (default: the outputs dir)")
    parser.add_argument("--sample-only", action="store_true",
                        help="skip the full table (for ELI5 it is several hundred MB)")
    args = parser.parse_args(argv)

    with open(os.path.join(args.outputs, "claims.jsonl"), encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]
    if not samples:
        sys.exit(f"{args.outputs}/claims.jsonl is empty")
    dataset = samples[0]["dataset"]
    qa_pairs = load_qa_pairs(dataset, args.data or load_config()["paths"]["datasets"].get(dataset))
    header, rows = build_rows(samples, qa_pairs)

    out_dir = args.out_dir or args.outputs
    os.makedirs(out_dir, exist_ok=True)
    full_path = None
    counts = collections.Counter(row["状态"] for row in rows)
    if args.sample_only:
        print(f"全量共 {len(rows)} 行，{len(samples)} 个样本，各状态行数 {dict(counts)}（未写出全量表）")
    else:
        full_path = os.path.join(out_dir, f"{dataset}_sentences.csv")
        write_csv(full_path, header, rows)
        print(f"{full_path}: {len(rows)} 行，{len(samples)} 个样本，各状态行数 {dict(counts)}")

    sample_path = None
    if args.sample:
        chosen = pick_sample(rows, args.sample, args.seed)
        sample_path = os.path.join(out_dir, f"{dataset}_sample_{len(chosen)}.csv")
        write_csv(sample_path, header, chosen)
        counts = collections.Counter(row["状态"] for row in chosen)
        print(f"{sample_path}: {len(chosen)} 行（随机种子 {args.seed}），各状态行数 {dict(counts)}")
    return full_path, sample_path


if __name__ == "__main__":
    main()
