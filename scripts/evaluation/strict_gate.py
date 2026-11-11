"""The fact gate without Qwen's arbitration, against the gate (plan, 11-10 and 11-11, step 2 c; the line was set
before any result): did arbitration let unsupported content in?

    python scripts/evaluation/posthoc.py build                         # no GPU: <start>+strict, <start>+strict-gated
    python scripts/evaluation/trust_score.py score <those rows>        # TRUE, GPU node
    python scripts/evaluation/minicheck_judge.py judge <those rows>    # GPU node: a rewritten sentence is new text
    python scripts/evaluation/strict_gate.py report                    # anywhere (NLTK): <out dir>/report.json, report.md

The variant (posthoc.VARIANTS strict): a per-document verdict Qwen arbitrated, because the two NLI models
disagreed, reads as no support, the claims are relabelled from the verdicts the step-16 record stores
(posthoc.arbitration_read), and the rest is the gate's. For each start of step 2 (verifier_sweep.trainings), on the
partial-evidence questions with posthoc.report's draws:

  judged   <start>+strict against the gate <start>+delete, both delete only: the unsupported rate by MiniCheck,
           strict minus the gate, reliably below 0 (the interval's upper end) in both trainings is written
           "Qwen's arbitration let unsupported content in"; otherwise "arbitration is not why the gate's unsupported
           rate is higher". The answer completeness difference stands beside, and TRUE's figures (partly self-judged:
           both gates use TRUE)
  shown    <start>+strict-gated against <start>+gated (marks on); <start>+strict against TRUE's sentence filter of
           step 2 at 0.50 and at the threshold step 2's way picks against strict (the lowest answer completeness at
           least strict's; user, 11-11)

Whatever it finds, strict stays a variant and the main system does not change (plan, the adjustment rule).
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc, verifier_sweep  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter  # noqa: E402
from scripts.evaluation.whole_question import four_columns  # noqa: E402

OUT_DIR = "outputs_strict_gate"
VERIFIER, AT = "true", 0.5
ROWS = (("gate", "delete"), ("gated", "gated"), ("strict", "strict"), ("strict_gated", "strict-gated"))
ROW_NAMES = {"gate": "闸门（只删）", "gated": "闸门（加标记）", "strict": "strict（只删）", "strict_gated": "strict（加标记）",
             "filter_at": "TRUE 过滤 0.50", "filter_matched": "TRUE 过滤（选法对 strict）"}
KEYS = ("coverage", "risk", "risk_minicheck", "risk_all_minicheck")


def rows_of(start):
    return {role: f"{start}+{variant}" for role, variant in ROWS}


def line(spans):
    """(passed, why) by MiniCheck: strict minus the gate reliably below 0 in every training."""
    if any(s["risk_minicheck"]["span"] is None for s in spans):
        return None, "MiniCheck 没判全"
    if all(s["risk_minicheck"]["span"][1] < 0 for s in spans):
        return True, "Qwen 裁决放进了无据的内容"
    return False, "裁决不是闸门无据率高的原因"


def marked_share(by_dataset, partial, datasets):
    """The share of marked sentences among the sentences of the answered questions, pooled over the scope's questions."""
    found = [by_dataset[d][q] for d in datasets for q in partial[d]]
    sentences = sum(f["sentences"] for f in found)
    return 100 * (sentences - sum(f["unmarked"] for f in found)) / sentences if sentences else None


def report(args, cfg):
    hedge, gap, run = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg), cfg["posthoc"]["run"]
    split = args.split or nltk_splitter()
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    true_judge, minicheck = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None)), TrueVerdicts(mc_folders)
    found, partial = verifier_sweep.start_items(cfg, args.trust, args.eval_labels)
    figures, built, problems = {}, {}, []
    starts = [start for start, _, _ in verifier_sweep.trainings(cfg)]
    for start in starts:
        for name in rows_of(start).values():
            figures[name] = {}
            for dataset in posthoc.DATASETS:
                result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
                if result is None:
                    problems.append(f"{name}/{dataset} 还没打分")
                    continue
                figures[name][dataset], _ = posthoc.row_figures(os.path.dirname(result), dataset, true_judge, split, args.refusal,
                                                                hedge, gap, minicheck)
            counts = posthoc.first_existing(args.trust, name, run, "posthoc.json")
            if counts:
                with open(counts, encoding="utf-8") as f:
                    built[name] = json.load(f)
        for threshold in verifier_sweep.thresholds(cfg):
            name = f"{start}+{VERIFIER}@{threshold:.2f}"
            figures[name] = {}
            for dataset in posthoc.DATASETS:
                scores = verifier_sweep.read_scores(args.scores_dir, VERIFIER, start, dataset)
                if scores is None:
                    problems.append(f"{args.scores_dir} 下没有 {VERIFIER}/{start}/{dataset} 的分数")
                    continue
                figures[name][dataset], short = verifier_sweep.filtered(found[start][dataset], partial[dataset], scores, threshold, dataset,
                                                                        split, gap, hedge, true_judge, minicheck, args.refusal)
                if short:
                    problems.append(f"{name}/{dataset} 有 {len(short)} 题分数和句子数对不上")
    unjudged = sum(f["unjudged"] + f["unjudged_minicheck"] for rows in figures.values() for by_id in rows.values() for f in by_id.values())
    if unjudged:
        problems.append(f"{unjudged} 句没有 TRUE 或 MiniCheck 的判定（minicheck_judge.py judge）")
    if true_judge.missing:
        problems.append(f"{true_judge.missing} 条 TRUE 判定不在缓存里")
    missing = [f"{name}/{d}" for name, rows in figures.items() for d in posthoc.DATASETS
               if d in rows and any(q not in rows[d] for q in partial[d])]
    if missing:
        problems.append("缺部分证据题：" + "、".join(missing[:5]))
    if problems:
        print("不能出表：" + "；".join(dict.fromkeys(problems[:20])), file=sys.stderr)
        return 1
    rng = random.Random(cfg["posthoc"]["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in posthoc.DATASETS} for _ in range(args.resamples)]

    def spans(first, second, datasets):
        found_spans = posthoc.difference_spans(figures, first, second, partial, datasets, draws)
        return {k: found_spans[k] for k in KEYS}

    out = {"questions": {d: len(partial[d]) for d in posthoc.DATASETS}, "resamples": args.resamples, "at": AT,
           "built": built, "scopes": {}}
    for scope, datasets in posthoc.SCOPES:
        entry, judged = {"trainings": []}, []
        for start in starts:
            names = rows_of(start)
            points = {t: posthoc.scope_measure({d: [figures[f"{start}+{VERIFIER}@{t:.2f}"][d][q] for q in partial[d]] for d in datasets}, datasets)
                      for t in verifier_sweep.thresholds(cfg)}
            strict = posthoc.scope_measure({d: [figures[names["strict"]][d][q] for q in partial[d]] for d in datasets}, datasets)
            chosen = verifier_sweep.match(points, strict["coverage"])
            reached = chosen is not None
            chosen = chosen if reached else 0.0        # not even deleting nothing reaches strict's completeness
            names["filter_at"], names["filter_matched"] = f"{start}+{VERIFIER}@{AT:.2f}", f"{start}+{VERIFIER}@{chosen:.2f}"
            vs_gate = spans(names["strict"], names["gate"], datasets)
            judged.append(vs_gate)
            entry["trainings"].append({
                "start": start, "rows": names, "matched": {"threshold": chosen, "reached": reached},
                "measures": {role: {**posthoc.scope_measure({d: [figures[name][d][q] for q in partial[d]] for d in datasets}, datasets),
                                    "four": four_columns({d: {q: figures[name][d][q] for q in partial[d]} for d in datasets}, datasets),
                                    "marked": marked_share(figures[name], partial, datasets)}
                             for role, name in names.items()},
                "strict_vs_gate": vs_gate,
                "shown": {"strict_gated_vs_gated": spans(names["strict_gated"], names["gated"], datasets),
                          "strict_vs_filter_at": spans(names["strict"], names["filter_at"], datasets),
                          "strict_vs_filter_matched": spans(names["strict"], names["filter_matched"], datasets)}})
        entry["passed"], entry["why"] = line(judged)
        out["scopes"][scope] = entry
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def _span(entry):
    return "—" if entry["span"] is None else f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


SHOWN = {"strict_gated_vs_gated": "strict（加标记）− 闸门（加标记）", "strict_vs_filter_at": "strict − TRUE 过滤 0.50",
         "strict_vs_filter_matched": "strict − TRUE 过滤（选法对 strict）"}


def report_lines(out):
    lines = ["# 不要 Qwen 裁决的事实关（strict）对闸门（c；scripts/evaluation/strict_gate.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题，重抽样 {out['resamples']} 次，同 posthoc 的报告。strict：两个 NLI 不一致、"
             "由 Qwen 裁决的逐篇判定一律算不支持，从记录里存的判定重新定类，其余同闸门。只判 strict 对闸门（都只删）：MiniCheck 无据率差"
             "（strict − 闸门）区间上界 < 0、两次训练都过，写“Qwen 裁决放进了无据的内容”；否则写“裁决不是闸门无据率高的原因”。"
             "回答完整度差并列报；TRUE 判的数并列报，部分自判（两个闸门里都有 TRUE）。其余只报。不论结果 strict 只作变体，主系统不换。"
             "判法见计划 11-10、11-11 的 c。", ""]
    if out["built"]:
        lines += ["建的时候（posthoc.json，全部题）：", "",
                  "| 行 | 作答 | 改成拒答 | 句子 | 判无据删 | 不切题删 | 没标到 | 改写 | 带标记 | 裁决成支持、strict 改掉的逐篇判定 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, c in out["built"].items():
            arbitrated = c.get("arbitrated_support", "") if "strict" in name else ""
            lines.append(f"| {name} | {c.get('answered_before', 0)} → {c.get('answered_after', 0)} | {c.get('refused_now', 0)} | "
                         f"{c.get('sentences_before', 0)} → {c.get('sentences_after', 0)} | {c.get('deleted_unsupported', 0)} | "
                         f"{c.get('deleted_background', 0)} | {c.get('unverified', 0)} | {c.get('rewritten', 0)} | {c.get('marked', 0)} | {arbitrated} |")
        lines.append("")
    for scope, entry in out["scopes"].items():
        verdict = {True: "过", False: "不过", None: "—"}[entry["passed"]]
        lines += [f"## {scope}", "", f"**判定：** {verdict}（{entry['why']}）", "",
                  "| 训练 | 比较 | 回答完整度差 | 无据率差 MiniCheck | 无据率差 TRUE（部分自判） | 全部句子无据率差 MiniCheck |", "|---|---|---|---|---|---|"]
        for t in entry["trainings"]:
            v = t["strict_vs_gate"]
            lines.append(f"| {t['start']} | strict − 闸门（判） | {_span(v['coverage'])} | {_span(v['risk_minicheck'])} | {_span(v['risk'])} | "
                         f"{_span(v['risk_all_minicheck'])} |")
            for key, title in SHOWN.items():
                v = t["shown"][key]
                note = ""
                if key == "strict_vs_filter_matched":
                    m = t["matched"]
                    note = f"（阈值 {m['threshold']:.2f}{'' if m['reached'] else '，不删也到不了 strict 的回答完整度'}）"
                lines.append(f"| {t['start']} | {title}{note}（只报） | {_span(v['coverage'])} | {_span(v['risk_minicheck'])} | "
                             f"{_span(v['risk'])} | {_span(v['risk_all_minicheck'])} |")
        lines += ["", "| 训练 | 行 | 作答率 | AC_answered | 回答完整度 | F1_AC | 无据率 MiniCheck | 无据率 TRUE | 全部句子无据率 MiniCheck | 带标记的句子 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for t in entry["trainings"]:
            for role, m in t["measures"].items():
                four = m["four"]
                lines.append(f"| {t['start']} | {ROW_NAMES[role]}（{t['rows'][role]}） | {_num(four['answered'])} | {_num(four['ac_answered'])} | "
                             f"{_num(four['coverage'])} | {_num(four['f1_ac'])} | {_num(m['risk_minicheck'])} | {_num(m['risk'])} | "
                             f"{_num(m['risk_all_minicheck'])} | {_num(m['marked'])}% |")
        lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored, and the judges' caches")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--scores-dir", default=verifier_sweep.OUT_DIR, help="verifier_sweep.py's output (scores/true/)")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.refusal = posthoc.refusal_reader(cfg)
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
