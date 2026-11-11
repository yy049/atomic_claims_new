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

    python scripts/evaluation/whole_question.py report --ours true@0.50    # b (plan, 11-10 and 11-11): <out dir> outputs_whole_question_true

With --ours <verifier>@<threshold>, the row of ours is step 2's sentence filter instead (scripts/evaluation/
verifier_sweep.py: every sentence below the threshold against all five documents deleted, no marks; its figures
as verifier_sweep.report has them, from its scores in --scores-dir), and the methods are those above and
Sufficient Context itself:

  sc           SC's regression refit here as sufficient_context.build fits it (cross_fit per set and rater, over
               the questions the start answered, on sufficiency and P(True), the label whether the judge finds an
               unsupported unmarked sentence), its threshold and rater chosen as ptrue's

Only MiniCheck judges and sets the thresholds (user, 11-11: the filter uses TRUE, which would judge itself; TRUE's
figures stand beside, marked self-judged). The lines are as above, by MiniCheck in both trainings: sc and ptrue
②, sufficiency goal one's, oracle shown. The gate (<start>+gated) is put through the same methods, lines and judge
beside it, as the reference: it must read as step 1 and comparison ② did by MiniCheck. Written (plan, 11-10, set
before the results): where the gate passes, the filter passes too -> the per-sentence decision itself beats the
whole-question ones, whatever the verifier; otherwise as found, C2 standing on the gate alone.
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
from scripts.evaluation import verifier_sweep  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter  # noqa: E402

OUT_DIR = "outputs_whole_question"
METHODS = ("ptrue", "sufficiency", "oracle")
FILTER_METHODS = ("sc",) + METHODS
METHOD_NAMES = {"sc": "Sufficient Context（离线重算）", "ptrue": "只用 P(True)", "sufficiency": "只用够不够",
                "oracle": "整题选择的上界（用了评测的标签，只报）"}
LINE = {"sc": "②", "ptrue": "②", "sufficiency": "①", "oracle": "②"}      # ② coverage at our risk; ① goal one's line
SWEEP = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)    # quantiles of the scores the sweep table shows
TAGS = {"gate": "闸门（参照）", "filter": "逐句过滤"}


def parse_ours(text):
    """(verifier, threshold) of --ours "<verifier>@<threshold>"; None for the gate."""
    if text in (None, "gate"):
        return None
    name, _, threshold = text.partition("@")
    verifier_sweep.verifier_names([name])
    return name, float(threshold)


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


def sc_scores(figures, sufficient, means, judge, penalty):
    """SC's predicted probability that an answer holds an unmarked sentence the judge does not support, as
    sufficient_context.build has it: a regression per set over the questions the start answered with a P(True),
    each half of them predicted by the one fitted on the other. `figures`: {set: {eval id: the start's figures}}."""
    scores = {}
    for by_id in figures.values():
        examples = [(q, (sufficient.get(q) or 0, means[q]), sc.unsupported(f, judge))
                    for q, f in by_id.items() if f["answered"] and means.get(q) is not None]
        scores.update(sc.cross_fit(examples, penalty)[0])
    return scores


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
    ours_filter = parse_ours(args.ours)
    judges = ("minicheck",) if ours_filter else tuple(posthoc.JUDGES)
    methods = FILTER_METHODS if ours_filter else METHODS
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
    mine = {start: [(ours, None)] for start, ours in pairs}      # {start: [(row of ours, its tag)]}
    if ours_filter:
        verifier, threshold = ours_filter
        items, partial_items = verifier_sweep.start_items(cfg, args.trust, args.eval_labels)
        for start, ours in pairs:
            name = f"{start}+{verifier}@{threshold:.2f}"
            mine[start] = [(ours, "gate"), (name, "filter")]
            figures[name] = {}
            for dataset in posthoc.DATASETS:
                scores = verifier_sweep.read_scores(args.scores_dir, verifier, start, dataset)
                if scores is None:
                    problems.append(f"{args.scores_dir} 下没有 {verifier}/{start}/{dataset} 的分数")
                    continue
                figures[name][dataset], short = verifier_sweep.filtered(items[start][dataset], partial_items[dataset], scores, threshold, dataset,
                                                                        split, posthoc.gap_opening(cfg), hedge, true, minicheck, refusal)
                if short:
                    problems.append(f"{name}/{dataset} 有 {len(short)} 题分数和句子数对不上")
                unjudged = sum(q["unjudged"] + q["unjudged_minicheck"] for q in figures[name][dataset].values())
                if unjudged:
                    problems.append(f"{name}/{dataset} 有 {unjudged} 句没有判定")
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
    fitted = {}                     # SC's regressions: {(start, judge, rater): scores}, the same in every scope

    def sc_signal(start, judge):
        for rater in sc.RATERS:
            if (start, judge, rater) not in fitted:
                fitted[start, judge, rater] = sc_scores(figures[start], labels, ptrue[start, rater], judge,
                                                        cfg["sufficient_context"]["penalty"])
        return {rater: fitted[start, judge, rater] for rater in sc.RATERS}

    out = {"questions": {d: len(partial[d]) for d in posthoc.DATASETS}, "resamples": args.resamples, "run": run,
           "trainings": [list(p) for p in pairs], "sufficiency": rated, "ours": args.ours or "gate", "judges": list(judges),
           "scopes": {}}
    for scope, datasets in posthoc.SCOPES:
        entry = {"rows": {}, "verdicts": {}, "sweeps": {}}
        spans = {(method, tag): {} for method in methods for tag in ({tag for rows in mine.values() for _, tag in rows})}
        for start, _ in pairs:
            start_figures = figures[start]
            for name, tag in mine[start]:
                entry["rows"][name] = {"four": four_columns({d: {q: figures[name][d][q] for q in partial[d]} for d in datasets}, datasets),
                                       **({"tag": tag} if tag else {})}
            entry["rows"][start] = {"four": four_columns({d: {q: start_figures[d][q] for q in partial[d]} for d in datasets}, datasets)}
            for judge in judges:
                key = "risk" + posthoc.JUDGES[judge]
                signals = {"ptrue": {rater: ptrue_scores(ptrue[start, rater]) for rater in sc.RATERS},
                           "sufficiency": {"rater": sufficiency_scores(labels, [q for d in datasets for q in partial[d]])},
                           "oracle": {"oracle": oracle_scores({d: start_figures[d] for d in datasets}, judge)}}
                if "sc" in methods:
                    signals["sc"] = sc_signal(start, judge)
                for ours, tag in mine[start]:
                    target = posthoc.scope_measure({d: [figures[ours][d][q] for q in partial[d]] for d in datasets}, datasets)[key]
                    for method in methods:
                        chosen = choose(method, start_figures, partial, datasets, signals[method], target, key)
                        scores = signals[method][chosen["rater"]] if chosen["rater"] else {}
                        name = f"{start}+{method}-{judge}" + (f"@{tag}" if tag else "")
                        made = kept(start_figures, partial, datasets, scores, chosen["threshold"] if chosen["rater"] else None)
                        found = posthoc.difference_spans({ours: figures[ours], name: made}, ours, name, partial, datasets, draws)
                        spans[method, tag].setdefault(judge, []).append(found)
                        entry["rows"][name] = {"start": start, "ours": ours, **({"tag": tag} if tag else {}), "method": method, "judge": judge, "target": target,
                                               **chosen, "four": four_columns(made, datasets),
                                               "measures": posthoc.scope_measure({d: list(made[d].values()) for d in datasets}, datasets),
                                               "difference": {k: found[k] for k in ("coverage", "risk", "risk_minicheck")}}
                        if method != "sufficiency" and chosen["rater"]:
                            entry["sweeps"][name] = sweep(start_figures, partial, datasets, scores)
        for method in methods:
            if ours_filter:
                for tag in TAGS:
                    passed, why, write = minicheck_verdict(LINE[method], spans[method, tag]["minicheck"], reference=method == "oracle")
                    entry["verdicts"].setdefault(tag, {})[method] = {"line": LINE[method], "passed": passed, "why": why, "write": write}
                continue
            found, write = posthoc.comparison_verdict(LINE[method], spans[method, None], reference=method == "oracle")
            entry["verdicts"][method] = {"line": LINE[method], "judges": {j: list(v) for j, v in found.items()}, "write": write}
        out["scopes"][scope] = entry
    if ours_filter:
        out["conclusion"] = conclusion(out["scopes"])
    lines = filter_lines(out, ours_filter) if ours_filter else report_lines(out)
    out_dir = args.out_dir or (f"{OUT_DIR}_{ours_filter[0]}" if ours_filter else OUT_DIR)
    posthoc._save(os.path.join(out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def minicheck_verdict(line, trainings, reference=False):
    """(passed, why, how it may be written) by MiniCheck alone in every training (b; user, 11-11): ② the coverage
    reliably higher, ① goal one's line by MiniCheck's risk. A reference row is shown with what the line says."""
    if line == "②":
        passed = all(t["coverage"]["span"][0] > 0 for t in trainings)
        why = "回答完整度可靠地更高" if passed else "回答完整度没有可靠地更高"
    else:
        passed, why = posthoc.goal_one(trainings, "risk_minicheck")
    write = {True: "过", False: "不过，如实写", None: "MiniCheck 没判全"}[passed]
    return passed, why, f"参照，不判（照 {line} 的线：{write}）" if reference else write


def conclusion(scopes):
    """How b may be written (plan, 11-10, set before the results): wherever the gate passes a line, the filter
    passes it too, or as found, C2 standing on the gate alone. The oracle is no line to pass."""
    missed, passed = [], []
    for scope, entry in scopes.items():
        for method, gate in entry["verdicts"]["gate"].items():
            if method == "oracle" or not gate["passed"]:
                continue
            passed.append(f"{scope} {METHOD_NAMES[method]}")
            if not entry["verdicts"]["filter"][method]["passed"]:
                missed.append(f"{scope} {METHOD_NAMES[method]}")
    if missed:
        return {"holds": False, "gate_passes": passed, "missed": missed,
                "write": f"闸门过而逐句过滤不过：{'、'.join(missed)}。照写，C2 只立在闸门上"}
    return {"holds": True, "gate_passes": passed, "missed": [],
            "write": "闸门过了的地方逐句过滤也都过：逐句的决定本身胜过整题做法，和用哪个校验器无关"}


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


def filter_lines(out, ours_filter):
    verifier, threshold = ours_filter
    lines = [f"# 逐句过滤对整题做法（b；scripts/evaluation/whole_question.py --ours {out['ours']} 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题，重抽样 {out['resamples']} 次，同 posthoc 的报告。“我们”那一行换成 "
             f"{verifier_sweep.NAMES.get(verifier, verifier)} 逐句过滤（阈值 {threshold:.2f}，只删，不加标记）。整题做法的阈值定在它的 MiniCheck "
             "无据率上，只用 MiniCheck 判；TRUE 判的数并列报，过滤用的就是 TRUE 时是自判。闸门（加标记的主系统）走同样的做法、线和判官，"
             "作参照，应和第 1 项、比较 ② 的 MiniCheck 判定一致。被拒的题按拒答算，作答的题用起点原来的判定。判法见计划 11-10、11-11 的 b。", "",
             f"**怎么写：** {out['conclusion']['write']}", ""]
    for scope, entry in out["scopes"].items():
        lines += [f"## {scope}", "", f"| 做法 | 线 | {TAGS['filter']} | {TAGS['gate']} |", "|---|---|---|---|"]
        for method in entry["verdicts"]["filter"]:
            cells = [f"{v['write']}（{v['why']}）" for v in (entry["verdicts"]["filter"][method], entry["verdicts"]["gate"][method])]
            lines.append(f"| {METHOD_NAMES[method]} | {LINE[method]} | {cells[0]} | {cells[1]} |")
        lines += ["", "| 行 | 对的是 | 对齐的无据率 MiniCheck | 评法 / 阈值 | 到了没有 | 作答率 | AC_answered | 回答完整度 | F1_AC | "
                  "无据率 TRUE | 无据率 MiniCheck | 回答完整度差（我们 − 它） | 无据率差 TRUE | 无据率差 MiniCheck |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        self_judged = "（自判）" if verifier == "true" else ""
        for name, row in entry["rows"].items():
            four = row["four"]
            if "method" not in row:
                lines.append(f"| {name} | {TAGS.get(row.get('tag'), '起点')} | | | | {_num(four['answered'])} | {_num(four['ac_answered'])} | "
                             f"{_num(four['coverage'])} | {_num(four['f1_ac'])} | | | | | |")
                continue
            threshold_text = "不拒" if row["threshold"] is None else f"{row['threshold']:.3f}"
            rater = {"rater": "", "oracle": ""}.get(row["rater"], sc.RATER_NAMES.get(row["rater"], "—"))
            m, d = row["measures"], row["difference"]
            lines.append(f"| {name} | {TAGS[row['tag']]} | {_num(row['target'])} | {rater} {threshold_text} | "
                         f"{'到了' if row['reached'] else '到不了'} | {_num(four['answered'])} | {_num(four['ac_answered'])} | "
                         f"{_num(four['coverage'])} | {_num(four['f1_ac'])} | {_num(m['risk'])} | {_num(m['risk_minicheck'])} | "
                         f"{_span(d['coverage'])} | {_span(d['risk'])}{self_judged if row['tag'] == 'filter' else ''} | {_span(d['risk_minicheck'])} |")
        lines += ["", "扫阈值（分数的分位点；最后一行是不拒）：", "",
                  "| 行 | 阈值 | 作答率 | 回答完整度 | 无据率 TRUE | 无据率 MiniCheck |", "|---|---|---|---|---|---|"]
        for name, points in entry["sweeps"].items():
            for point, answered, coverage, risk, risk_mc in points:
                lines.append(f"| {name} | {'不拒' if point is None else f'{point:.3f}'} | {_num(answered)} | {_num(coverage)} | "
                             f"{_num(risk)} | {_num(risk_mc)} |")
        lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored; the first that has a file wins")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"], help="the evaluation-side runs")
    parser.add_argument("--sc-dir", default=sc.OUT_DIR, help="what sufficient_context.py rate and ptrue wrote")
    parser.add_argument("--out-dir", default=None, help=f"default {OUT_DIR}; with --ours <verifier>@<t>, {OUT_DIR}_<verifier>")
    parser.add_argument("--ours", default=None, help="the row of ours: the gate (default), or step 2's filter, e.g. true@0.50 (b)")
    parser.add_argument("--scores-dir", default=verifier_sweep.OUT_DIR, help="--ours <verifier>@<t>: verifier_sweep.py's output")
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
