"""Whole-question baselines beside Sufficient Context (plan, 11-09, next step 1; the lines set before the results):
on our generator, an answer is kept or refused whole, by one signal at a time.

    python scripts/evaluation/whole_question.py report     # no GPU (NLTK): <out dir>/report.json, report.md

The starts and the rows of ours they are set against are those of comparison ② (posthoc.compare.sc: the rows
whose start is not posthoc.compare.public), each judge apart. No model is asked and no judge again: a refused
answer has the refusal's figures (posthoc.refused_figures), a kept one the start's own, as when SC's rows are
written and scored. The signals are the ones sufficient_context.py rate / ptrue left in <sc dir>:

  ptrue        P(True) alone: refused below a threshold, set as SC's is (sufficient_context.choose_threshold: of the
               thresholds whose risk is at most the row of ours, the one with the most coverage; the lowest risk
               when none is), the rater that serves it better (sufficient_context.pick_rater)
  sufficiency  the sufficiency label alone: refused when the rater found the documents insufficient (a reply
               without a label counts as insufficient, as in SC); one point, no threshold
  oracle       the judge's own unsupported share of each answer, refused above a threshold set the same way: the
               most a whole-question choice of these answers could give. It uses the evaluation's labels: shown,
               not judged

Lines: ptrue takes comparison ②'s (coverage reliably higher, by both judges, in both trainings); sufficiency,
having no threshold, takes goal one's (coverage reliably higher and risk not reliably higher); oracle is shown
with what ②'s line would say. Answer rate, AC_answered and F1_AC stand beside (plan, 11-09), in no verdict. The
questions and draws are posthoc.report's: the partial-evidence questions, posthoc.seed, posthoc.resamples.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation import sufficient_context as sc  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter  # noqa: E402

OUT_DIR = "outputs_whole_question"
METHODS = ("ptrue", "sufficiency", "oracle")
METHOD_NAMES = {"ptrue": "只用 P(True)", "sufficiency": "只用够不够", "oracle": "整题选择的上界（用了评测的标签，只报）"}
LINE = {"ptrue": "②", "sufficiency": "①", "oracle": "②"}      # ② coverage at our risk; ① goal one's line
SWEEP = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)    # quantiles of the scores the sweep table shows


def trainings(cfg):
    """[(start, row of ours)] of comparison ②, in the order of posthoc.compare.ours."""
    compare = cfg["posthoc"]["compare"]
    pairs = {spec["align"]: spec["start"] for spec in posthoc.sc_rows(compare).values() if spec["start"] != compare["public"]}
    return [(pairs[ours], ours) for ours in compare["ours"] if ours in pairs]


# ------------------------------------------------------------------ the signals (higher: sooner refused)

def ptrue_scores(means):
    """1 - P(True); None where a question has none (never refused, as SC leaves it out of its regression)."""
    return {q: None if p is None else 1 - p for q, p in means.items()}


def sufficiency_scores(labels, ids):
    """1 where the documents were not judged sufficient, an unparsed reply included; 0 where they were."""
    return {q: 0.0 if labels.get(q) == 1 else 1.0 for q in ids}


def oracle_scores(figures, judge):
    """The judge's unsupported share of each answer's unmarked sentences; None without such a sentence."""
    key = "support" + posthoc.JUDGES[judge]
    return {q: None if f[key] is None else 1 - f[key] for by_id in figures.values() for q, f in by_id.items()}


SUFFICIENCY_THRESHOLD = 0.5


def choose(method, start, partial, datasets, scored, target, key):
    """{"rater", "threshold", "reached", "raters"} of a method in one scope; `scored`: {rater: scores}."""
    if method == "sufficiency":
        scores = scored["rater"]
        found = posthoc.scope_measure({d: sc.withheld(start[d], partial[d], scores, SUFFICIENCY_THRESHOLD) for d in datasets},
                                      datasets)
        reached = found[key] is not None and found[key] <= target + 1e-9
        option = {"threshold": SUFFICIENCY_THRESHOLD, "reached": reached, "coverage": found["coverage"], "risk": found[key],
                  "answered": found["answered"]}
        return {"rater": "rater", "threshold": SUFFICIENCY_THRESHOLD, "reached": reached, "raters": {"rater": option}}
    options = {}
    for rater, scores in scored.items():
        threshold, found, reached = sc.choose_threshold(start, partial, datasets, scores, target, key)
        options[rater] = {"threshold": threshold, "reached": reached, "coverage": found and found["coverage"],
                          "risk": found and found[key], "answered": found and found["answered"]}
    rater = sc.pick_rater(options)
    return {"rater": rater, "threshold": options[rater]["threshold"] if rater else None,
            "reached": bool(rater and options[rater]["reached"]), "raters": options}


def kept(start, partial, datasets, scores, threshold):
    """{set: {eval id: figures}} of the start with the answers scored above the threshold refused."""
    return {d: dict(zip(partial[d], sc.withheld(start[d], partial[d], scores, threshold))) for d in datasets}


def four_columns(by_dataset, datasets):
    """Answer rate, AC_answered, AC_answerable (our coverage) and F1_AC, each per set, then the mean over the sets."""
    out = {"answered": [], "ac_answered": [], "coverage": [], "f1_ac": []}
    for d in datasets:
        rows = list(by_dataset[d].values())
        answered = [r for r in rows if r["answered"]]
        a = 100 * sum(r["ac"] for r in answered) / len(answered) if answered else 0.0
        b = 100 * sum(r["ac"] for r in rows) / len(rows)
        out["answered"].append(100 * len(answered) / len(rows))
        out["ac_answered"].append(a)
        out["coverage"].append(b)
        out["f1_ac"].append(0.0 if a <= 0 or b <= 0 else 2 / (1 / a + 1 / b))
    return {k: sum(v) / len(v) for k, v in out.items()}


def sweep(start, partial, datasets, scores):
    """[(threshold, answer rate, coverage, risk TRUE, risk MiniCheck)] at quantiles of the answered questions' scores."""
    values = sorted(scores[q] for d in datasets for q in partial[d] if start[d][q]["answered"] and scores.get(q) is not None)
    out = []
    for quantile in SWEEP:
        threshold = values[int(quantile * (len(values) - 1))] if values else None
        found = posthoc.scope_measure({d: sc.withheld(start[d], partial[d], scores, threshold) for d in datasets}, datasets)
        out.append([threshold, found["answered"], found["coverage"], found["risk"], found["risk_minicheck"]])
    found = posthoc.scope_measure({d: [start[d][q] for q in partial[d]] for d in datasets}, datasets)
    out.append([None, found["answered"], found["coverage"], found["risk"], found["risk_minicheck"]])
    return out


# ------------------------------------------------------------------ report

def report(args, cfg):
    settings, run, hedge = cfg["posthoc"], cfg["posthoc"]["run"], cfg["targets"]["hedge_mark"]
    pairs = trainings(cfg)
    if not pairs:
        print("posthoc.compare.sc 里没有我们生成模型的 SC 行。", file=sys.stderr)
        return 1
    labels, rated, missing = sc.read_sufficiency(args.sc_dir)
    if missing:
        print(f"{'、'.join(missing)} 还没判够不够（{args.sc_dir}）。", file=sys.stderr)
        return 1
    limit = cfg["sufficient_context"]["max_unparsed"]
    unparsed = [f"{d} {c['unparsed']} / {c['questions']}" for d, c in rated.items() if c["unparsed"] > limit * c["questions"]]
    if unparsed:
        print(f"判够不够的回复里读不出标签的超过 {limit:.0%}，停下：" + "；".join(unparsed), file=sys.stderr)
        return 1
    ptrue = {}
    for start, _ in pairs:
        for rater in sc.RATERS:
            found = sc.read_ptrue(args.sc_dir, start, rater)
            if found is None:
                print(f"还没有 {start} 的 P(True)（{rater}，{args.sc_dir}）。", file=sys.stderr)
                return 1
            ptrue[start, rater] = found[0]
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    true, minicheck = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None)), TrueVerdicts(mc_folders)
    split, refusal = args.split or nltk_splitter(), posthoc.refusal_reader(cfg)
    figures, problems = {}, []
    for name in dict.fromkeys(n for pair in pairs for n in pair):
        figures[name] = {}
        for dataset in posthoc.DATASETS:
            result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                problems.append(f"{name}/{dataset} 还没打分")
                continue
            figures[name][dataset], _ = posthoc.row_figures(os.path.dirname(result), dataset, true, split, refusal, hedge,
                                                            posthoc.gap_opening(cfg), minicheck)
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
    if short:     # the draws would differ from posthoc.report's
        print("有的行缺部分证据题，和报告的题不同，停下：" + "，".join(f"{d} 缺 {n}" for d, n in short.items()), file=sys.stderr)
        return 1
    rng = random.Random(settings["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in posthoc.DATASETS} for _ in range(args.resamples)]

    out = {"questions": {d: len(partial[d]) for d in posthoc.DATASETS}, "resamples": args.resamples, "run": run,
           "trainings": [list(p) for p in pairs], "sufficiency": rated, "scopes": {}}
    for scope, datasets in posthoc.SCOPES:
        entry = {"rows": {}, "verdicts": {}, "sweeps": {}}
        spans = {method: {} for method in METHODS}
        for start, ours in pairs:
            start_figures = figures[start]
            entry["rows"][ours] = {"four": four_columns({d: {q: figures[ours][d][q] for q in partial[d]} for d in datasets}, datasets)}
            entry["rows"][start] = {"four": four_columns({d: {q: start_figures[d][q] for q in partial[d]} for d in datasets}, datasets)}
            for judge in posthoc.JUDGES:
                key = "risk" + posthoc.JUDGES[judge]
                target = posthoc.scope_measure({d: [figures[ours][d][q] for q in partial[d]] for d in datasets}, datasets)[key]
                signals = {"ptrue": {rater: ptrue_scores(ptrue[start, rater]) for rater in sc.RATERS},
                           "sufficiency": {"rater": sufficiency_scores(labels, [q for d in datasets for q in partial[d]])},
                           "oracle": {"oracle": oracle_scores({d: start_figures[d] for d in datasets}, judge)}}
                for method in METHODS:
                    chosen = choose(method, start_figures, partial, datasets, signals[method], target, key)
                    scores = signals[method][chosen["rater"]] if chosen["rater"] else {}
                    name = f"{start}+{method}-{judge}"
                    made = kept(start_figures, partial, datasets, scores, chosen["threshold"] if chosen["rater"] else None)
                    found = posthoc.difference_spans({ours: figures[ours], name: made}, ours, name, partial, datasets, draws)
                    spans[method].setdefault(judge, []).append(found)
                    entry["rows"][name] = {"start": start, "ours": ours, "method": method, "judge": judge, "target": target,
                                           **chosen, "four": four_columns(made, datasets),
                                           "measures": posthoc.scope_measure({d: list(made[d].values()) for d in datasets}, datasets),
                                           "difference": {k: found[k] for k in ("coverage", "risk", "risk_minicheck")}}
                    if method != "sufficiency" and chosen["rater"]:
                        entry["sweeps"][name] = sweep(start_figures, partial, datasets, scores)
        for method in METHODS:
            found, write = posthoc.comparison_verdict(LINE[method], spans[method], reference=method == "oracle")
            entry["verdicts"][method] = {"line": LINE[method], "judges": {j: list(v) for j, v in found.items()}, "write": write}
        out["scopes"][scope] = entry
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _num(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+.1f}" if signed else f"{value:.1f}"


def _span(entry):
    if entry["span"] is None:
        return "—"
    return f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def report_lines(out):
    lines = ["# 整题做法再补两种（scripts/evaluation/whole_question.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题，重抽样 {out['resamples']} 次，同 posthoc 的报告。"
             "被拒的题按拒答算，作答的题用起点原来的判定。判法见计划“11-09 指标的口径、创新点一和下一步 1、2、6 的判法”。", ""]
    for scope, entry in out["scopes"].items():
        lines += [f"## {scope}", "", "| 做法 | 线 | TRUE | MiniCheck | 怎么写 |", "|---|---|---|---|---|"]
        for method, v in entry["verdicts"].items():
            cells = [f"{'过' if r[0] else '不过' if r[0] is False else '—'}（{r[1]}）" for r in (v["judges"]["true"], v["judges"]["minicheck"])]
            lines.append(f"| {METHOD_NAMES[method]} | {v['line']} | {cells[0]} | {cells[1]} | {v['write']} |")
        lines += ["", "| 行 | 定阈值的判官 | 对齐的无据率 | 评法 / 阈值 | 到了没有 | 作答率 | AC_answered | 回答完整度 | F1_AC | "
                  "无据率 TRUE | 无据率 MiniCheck | 回答完整度差（我们 − 它） | 无据率差 TRUE | 无据率差 MiniCheck |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, row in entry["rows"].items():
            four = row["four"]
            if "method" not in row:
                lines.append(f"| {name} | | | | | {_num(four['answered'])} | {_num(four['ac_answered'])} | {_num(four['coverage'])} | "
                             f"{_num(four['f1_ac'])} | | | | | |")
                continue
            threshold = "不拒" if row["threshold"] is None else f"{row['threshold']:.3f}"
            rater = {"rater": "", "oracle": ""}.get(row["rater"], sc.RATER_NAMES.get(row["rater"], "—"))
            m, d = row["measures"], row["difference"]
            lines.append(f"| {name} | {posthoc.JUDGE_NAMES[row['judge']]} | {_num(row['target'])} | {rater} {threshold} | "
                         f"{'到了' if row['reached'] else '到不了'} | {_num(four['answered'])} | {_num(four['ac_answered'])} | "
                         f"{_num(four['coverage'])} | {_num(four['f1_ac'])} | {_num(m['risk'])} | {_num(m['risk_minicheck'])} | "
                         f"{_span(d['coverage'])} | {_span(d['risk'])} | {_span(d['risk_minicheck'])} |")
        lines += ["", "扫阈值（分数的分位点；最后一行是不拒）：", "",
                  "| 行 | 阈值 | 作答率 | 回答完整度 | 无据率 TRUE | 无据率 MiniCheck |", "|---|---|---|---|---|---|"]
        for name, points in entry["sweeps"].items():
            for threshold, answered, coverage, risk, risk_mc in points:
                lines.append(f"| {name} | {'不拒' if threshold is None else f'{threshold:.3f}'} | {_num(answered)} | {_num(coverage)} | "
                             f"{_num(risk)} | {_num(risk_mc)} |")
        lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored; the first that has a file wins")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"], help="the evaluation-side runs")
    parser.add_argument("--sc-dir", default=sc.OUT_DIR, help="what sufficient_context.py rate and ptrue wrote")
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
