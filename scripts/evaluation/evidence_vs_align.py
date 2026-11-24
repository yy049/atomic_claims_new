"""A0 (plan, 11-15): on the partial-evidence questions, the two trainings that differ only in their targets,
evidence against align (SFT), as generated and through the gate. Shown, not judged: these figures were looked at
(point estimates in posthoc's report) before this comparison was set, so by the adjustment rule they are reported
with their intervals and decide nothing.

    python scripts/evaluation/evidence_vs_align.py report    # anywhere (NLTK): <out dir>/report.json, report.md

Each pair of evidence_vs_align.pairs is (ours, theirs): the difference is ours - theirs, per scope of posthoc.SCOPES,
with posthoc.report's questions and draws. Besides evidence against align, the pairs hold one model through the gate
against itself as generated (plan 11-24, extra a): the SFT models' drop gets its interval, the DPO models' beside it,
on the same questions and measures; these are shown only as well. The measures are posthoc's (answer completeness, the unsupported rate
by MiniCheck and by TRUE over the unmarked sentences, MiniCheck's over all sentences) and the answer rate, beside
whole_question's four columns of each row.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter  # noqa: E402
from scripts.evaluation.whole_question import four_columns  # noqa: E402

OUT_DIR = "outputs_evidence_vs_align"
KEYS = ("answered", "coverage", "risk_minicheck", "risk_all_minicheck", "risk")


def spans(figures, first, second, partial, datasets, draws, keys=KEYS):
    """{measure: {"point", "span"}} of first - second, as posthoc.difference_spans has them, the answer rate included."""
    def measure(name, picks=None):
        rows = {d: [figures[name][d][partial[d][i]] for i in (picks[d] if picks else range(len(partial[d])))] for d in datasets}
        return posthoc.scope_measure(rows, datasets)
    a, b = measure(first), measure(second)
    seen = {k: [] for k in keys}
    for draw in draws:
        x, y = measure(first, draw), measure(second, draw)
        for k in keys:
            if x[k] is not None and y[k] is not None:
                seen[k].append(x[k] - y[k])

    def span(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None
    return {k: {"point": None if a[k] is None or b[k] is None else a[k] - b[k], "span": span(seen[k])} for k in keys}


def report(args, cfg):
    run, hedge, gap = cfg["posthoc"]["run"], cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
    pairs = [tuple(p) for p in cfg["evidence_vs_align"]["pairs"]]
    split, refusal = args.split or nltk_splitter(), posthoc.refusal_reader(cfg)
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    true, minicheck = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None)), TrueVerdicts(mc_folders)
    figures, problems = {}, []
    for name in dict.fromkeys(n for pair in pairs for n in pair):
        figures[name] = {}
        for dataset in posthoc.DATASETS:
            result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                problems.append(f"{name}/{dataset} 还没打分")
                continue
            figures[name][dataset], _ = posthoc.row_figures(os.path.dirname(result), dataset, true, split, refusal, hedge, gap, minicheck)
            short = sum(q["unjudged"] + q["unjudged_minicheck"] for q in figures[name][dataset].values())
            if short:
                problems.append(f"{name}/{dataset} 有 {short} 句没有判定")
    if true.missing:
        problems.append(f"{true.missing} 条 TRUE 判定不在缓存里")
    if problems:
        print("不能出表：" + "；".join(problems), file=sys.stderr)
        return 1
    groups = posthoc.question_groups(args.eval_labels)
    partial = {d: sorted(q for q in groups["partial"][d] if all(q in figures[n][d] for n in figures)) for d in posthoc.DATASETS}
    short = {d: len(groups["partial"][d]) - len(partial[d]) for d in posthoc.DATASETS if len(partial[d]) < len(groups["partial"][d])}
    if short:
        print("有的行缺部分证据题，停下：" + "，".join(f"{d} 缺 {n}" for d, n in short.items()), file=sys.stderr)
        return 1
    rng = random.Random(cfg["posthoc"]["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in posthoc.DATASETS} for _ in range(args.resamples)]
    out = {"questions": {d: len(partial[d]) for d in posthoc.DATASETS}, "resamples": args.resamples, "scopes": {}}
    for scope, datasets in posthoc.SCOPES:
        rows = {name: four_columns({d: {q: figures[name][d][q] for q in partial[d]} for d in datasets}, datasets) for name in figures}
        measures = {name: posthoc.scope_measure({d: [figures[name][d][q] for q in partial[d]] for d in datasets}, datasets) for name in figures}
        out["scopes"][scope] = {"rows": {n: {"four": rows[n], "measures": measures[n]} for n in figures},
                                "pairs": [{"ours": a, "theirs": b, "difference": spans(figures, a, b, partial, datasets, draws)} for a, b in pairs]}
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def _span(entry):
    return "—" if entry["span"] is None or entry["point"] is None else f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def report_lines(out):
    lines = ["# 只换训练目标的两组在部分证据题上（A0；scripts/evaluation/evidence_vs_align.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题，重抽样 {out['resamples']} 次，同 posthoc 的报告。只报不判：这组数在定这项比较以前已经"
             "在 posthoc 的报告里看过点估计（计划 11-15）；同一个模型接闸门对原样的几对是 11-24 加的（补充项 a），也只报。"
             "差是前一行减后一行。无据率只算不带标记的句子，"
             "“全部句子”一列连带标记的也算；TRUE 判的部分自判（闸门和 evidence 的目标里都有 TRUE）。", ""]
    for scope, entry in out["scopes"].items():
        lines += [f"## {scope}", "", "| 比较 | 作答率差 | 回答完整度差 | 无据率差 MiniCheck | 全部句子无据率差 MiniCheck | 无据率差 TRUE |",
                  "|---|---|---|---|---|---|"]
        for p in entry["pairs"]:
            d = p["difference"]
            lines.append(f"| {p['ours']} − {p['theirs']} | {_span(d['answered'])} | {_span(d['coverage'])} | {_span(d['risk_minicheck'])} | "
                         f"{_span(d['risk_all_minicheck'])} | {_span(d['risk'])} |")
        lines += ["", "| 行 | 作答率 | AC_answered | 回答完整度 | F1_AC | 无据率 MiniCheck | 全部句子 MiniCheck | 无据率 TRUE |", "|---|---|---|---|---|---|---|---|"]
        for name, row in entry["rows"].items():
            f, m = row["four"], row["measures"]
            lines.append(f"| {name} | {_num(f['answered'])} | {_num(f['ac_answered'])} | {_num(f['coverage'])} | {_num(f['f1_ac'])} | "
                         f"{_num(m['risk_minicheck'])} | {_num(m['risk_all_minicheck'])} | {_num(m['risk'])} |")
        lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"])
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
