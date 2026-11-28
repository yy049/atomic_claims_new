"""Stage one of the evidence-contrast training: the judgement of H1a-H5 (plan, section "11-28 定（用户）：失败的处理以
Gemini 34 为准"; docs/agent_discusion/gemini/32, claude/33 and claude/35). The lines were fixed before any result of
the method existed.

    python scripts/evaluation/contrast_report.py report --trust <step 15 roots> --probe-trust <probe root>   # NLTK

Two rows of the method are judged, each training against the rows of the same seed (contrast_report.seeds): the full
method (SFT with the contrast DPO) and the SFT alone. The full method is the method unless it fails a line the SFT
alone passes everywhere, when the method is the SFT alone. Main lines read the 95% intervals, which must be on the
right side of zero for both trainings; guards read each training's point estimate.
  H1a  P1 probe (every supporting document replaced, word-overlap matched): the rise of the refusal rate from the
       original documents to P1 on the same questions, method - align, lower bound > 0 (main); P1's refusal rate,
       method - align, lower bound > 0 (second condition)
  H1b  P2 probe (the documents of one item replaced): the written rate of that item, method - evidence and method -
       align, upper bounds < 0; guard: the answer completeness on what is still supported, method - evidence, >= -2.0
  H1c  natural groups (Trust-Score's marks alone, E40's main reading, over `h1c_scope`): the answer rate on
       no-evidence over partial-evidence questions, method - evidence, upper bound < 0
  H2   TRUST over the four sets with the fixed forms out: method - evidence lower bound >= -1.5, method - align lower
       bound > 0. Against the TA reproduction (b192) a lower bound > 0 both as generated and stripped decides only
       whether "above the TA reproduction" may be written; TA's public model is shown only
  H3   guard on posthoc's partial-evidence questions: answer rate, method - evidence, >= -5.0 on the prose sets and
       >= -8.0 on QAMPARI, and not below align; answer completeness, method - evidence, >= -2.0
  H4   the blind human comparison: sheets of its own, not read here
  H5   (secondary) the answer rate the full gate costs on the partial-evidence questions:
       (method+gated - method) - (evidence+gated - evidence), lower bound > 0: only then "training and verification
       work together"; it decides nothing else
The probes are read with the fixed forms out, as experiment C judged them. A line that fails is registered as it
stands; what follows was decided by the user on 11-28: the causes are diagnosed on training-side data only, and the
next version of the method comes with lines of its own.
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.label import read_records  # noqa: E402
from scripts.evaluation import evidence_probe, gate_sensitivity, posthoc  # noqa: E402
from scripts.evaluation import main_table as mt  # noqa: E402
from scripts.evaluation.evidence_vs_align import spans as partial_spans  # noqa: E402
from scripts.evaluation.factshuffle_report import runs  # noqa: E402
from scripts.evaluation.trust_score import _json, figures as result_figures  # noqa: E402

OUT_DIR = "outputs_contrast_report"
METHODS = (("full", "本方法完整版（SFT 加对照 DPO）"), ("sft", "本方法 SFT"))
READING = "stripped"
VARIANTS = (("generated", "result", ""), ("stripped", "stripped.result", ".stripped"))
SCOPE_NAMES = dict(posthoc.SCOPES)


def _span(values):
    values = sorted(v for v in values if v is not None)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None


def _entry(point, seen):
    return {"point": point, "span": _span(seen)}


# ------------------------------------------------------------------ H1a, H1b: the probes

def common_ids(probe_table, original_table, names, ids):
    """{set: [probe ids]} of the questions every row answered on its original documents too (a row's original
    answer can be missing: experiment C only showed them)."""
    return {d: [q for q in ids[d] if all(q in original_table[n][d] for n in names)] for d in ids}


def rise_spans(probe_table, original_table, first, second, ids, resamples, seed, key="refused"):
    """{"point", "span", "questions"} of the rise of `key` from the original documents to the probe, first - second:
    the mean over the sets of each set's mean rise, on the questions both rows answered on their original documents."""
    kept = common_ids(probe_table, original_table, (first, second), ids)

    def rise(name, picks):
        per_set = []
        for d, chosen in kept.items():
            pool = [chosen[i] for i in picks[d]] if picks else chosen
            if not pool:
                return None
            per_set.append(sum(probe_table[name][d][q][key] - original_table[name][d][q][key] for q in pool) / len(pool))
        return sum(per_set) / len(per_set) if per_set else None

    def diff(picks):
        a, b = rise(first, picks), rise(second, picks)
        return None if a is None or b is None else a - b
    rng = random.Random(seed)
    seen = [diff({d: [rng.randrange(len(chosen)) for _ in chosen] for d, chosen in kept.items()})
            for _ in range(resamples)]
    return {**_entry(diff(None), seen), "questions": {d: len(v) for d, v in kept.items()}}


def probe_section(figures, ids, draws, seeds, resamples, seed):
    """{method: [per training: the H1a / H1b figures]}."""
    p1, p2 = figures[READING, "P1", "probe"], figures[READING, "P2", "probe"]
    p1_original = figures[READING, "P1", "original"]
    out = {}
    for method, _ in METHODS:
        out[method] = []
        for rows in seeds:
            ours = rows[method]
            level = evidence_probe.pair_spans(p1, ours, rows["align"], ids["P1"], draws["P1"])
            vs_evidence = evidence_probe.pair_spans(p2, ours, rows["evidence"], ids["P2"], draws["P2"])
            vs_align = evidence_probe.pair_spans(p2, ours, rows["align"], ids["P2"], draws["P2"])
            out[method].append({
                "rise_vs_align": rise_spans(p1, p1_original, ours, rows["align"], ids["P1"], resamples, seed),
                "p1_refused_vs_align": level["refused"],
                "p2_written_vs_evidence": vs_evidence["written"], "p2_written_vs_align": vs_align["written"],
                "p2_completeness_vs_evidence": vs_evidence["completeness"]})
    return out


# ------------------------------------------------------------------ H1c: the natural groups

def natural_section(answers, records, seeds, scope, resamples, seed):
    """{method: [per training: the ratio difference of `scope`]}, and the figures of every scope."""
    groups = gate_sensitivity.groupings(records)["trust_score"]
    names = list(dict.fromkeys(rows[k] for rows in seeds for k in ("full", "sft", "evidence")))
    kept = {kind: {d: [q for q in groups[kind][d] if all(q in answers[n][d] for n in names)] for d in posthoc.DATASETS}
            for kind in gate_sensitivity.KINDS}
    trainings = [(rows[method], rows["evidence"]) for method, _ in METHODS for rows in seeds]
    found = gate_sensitivity.grouping_report(answers, kept, names, [], trainings, resamples, seed)
    by_pair = {(d["ours"], d["theirs"]): d for d in found["scopes"][scope]["differences"]}
    out = {method: [by_pair[rows[method], rows["evidence"]] for rows in seeds] for method, _ in METHODS}
    return out, found


# ------------------------------------------------------------------ H2: TRUST

class Trust:
    """TRUST per row, variant and set, as trust_eval gives it, from per-question parts (main_table's), the mean over
    the generation seeds at trust.temperature; checked against trust_eval's own results."""

    def __init__(self, cfg, roots, names, out_dir, split, refusal):
        temperature = float(cfg["trust"]["temperature"])
        self.true = mt.TrueVerdicts(posthoc.judge_folders(roots, "true_cache", None))
        self.cols, self.index, self.problems = {}, {}, []
        for name in names:
            found = runs(roots, name, temperature)
            if not found:
                self.problems.append(f"{name}：没有 t{temperature:g} 的生成")
            for run_name, folder in found.items():
                for dataset in posthoc.DATASETS:
                    for variant, suffix, infix in VARIANTS:
                        result = os.path.join(folder, f"{dataset}.{suffix}.json")
                        path = os.path.join(folder, f"{dataset}{infix}.json")
                        if not os.path.exists(path):                # nothing to strip: stripped = as generated
                            path = os.path.join(folder, f"{dataset}.json")
                        if not os.path.exists(result) or not os.path.exists(path):
                            self.problems.append(f"{name}/{run_name}/{dataset} 的 {variant} 还没打分")
                            continue
                        parts = mt.file_parts(path, dataset, os.path.join(out_dir, "items", name, run_name,
                                                                          f"{dataset}.{variant}.json"),
                                              self.true, split, refusal, None)
                        mine = mt.trust_scores(mt.trust_columns(parts, {p["id"]: n for n, p in enumerate(parts)}))
                        theirs = result_figures(_json(result), dataset)
                        if abs(mine["TRUST"] - theirs["TRUST"]) > mt.TOLERANCE:
                            self.problems.append(f"{name}/{run_name}/{dataset}.{variant}：逐题重算的 TRUST 和 trust_eval 的不一致")
                        ids = sorted(p["id"] for p in parts)
                        if self.index.setdefault(dataset, ids) != ids:
                            self.problems.append(f"{dataset}：各行的题不一样")
                            continue
                        self.cols[name, run_name, dataset, variant] = mt.trust_columns(
                            parts, {i: n for n, i in enumerate(self.index[dataset])})
        if self.true.missing:
            self.problems.append(f"{self.true.missing} 条 TRUE 判定不在缓存里")

    def value(self, name, variant, weights=None):
        """The mean over the four sets; None when a set has no run."""
        per_set = []
        for dataset in posthoc.DATASETS:
            found = [mt.trust_scores(cols, None if weights is None else weights[dataset])["TRUST"]
                     for (n, _, d, v), cols in self.cols.items() if (n, d, v) == (name, dataset, variant)]
            if not found:
                return None
            per_set.append(sum(found) / len(found))
        return sum(per_set) / len(per_set)


def weight_draws(index, resamples, seed):
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        weights = {}
        for dataset, ids in index.items():
            w = [0] * len(ids)
            for i in rng.choices(range(len(ids)), k=len(ids)):
                w[i] += 1
            weights[dataset] = w
        draws.append(weights)
    return draws


def trust_diff(trust, first, second, variant, draws, second_variant=None):
    second_variant = second_variant or variant

    def diff(w):
        a, b = trust.value(first, variant, w), trust.value(second, second_variant, w)
        return None if a is None or b is None else a - b
    return _entry(diff(None), [diff(w) for w in draws])


def trust_section(trust, seeds, draws):
    out = {}
    for method, _ in METHODS:
        out[method] = []
        for rows in seeds:
            ours = rows[method]
            out[method].append({
                "vs_evidence": trust_diff(trust, ours, rows["evidence"], "stripped", draws),
                "vs_align": trust_diff(trust, ours, rows["align"], "stripped", draws),
                "vs_b192_generated": trust_diff(trust, ours, rows["b192"], "generated", draws),
                "vs_b192_stripped": trust_diff(trust, ours, rows["b192"], "stripped", draws, "generated"),
                **({"vs_ta_public": trust_diff(trust, ours, rows["ta_public"], "stripped", draws, "generated")}
                   if rows.get("ta_public") else {}),
                **({"vs_dpo_evidence": trust_diff(trust, ours, rows["dpo_evidence"], "stripped", draws)}
                   if method == "full" and rows.get("dpo_evidence") else {})})
    return out


# ------------------------------------------------------------------ H3, H5: the partial-evidence questions

def gate_cost_spans(figures, ours, theirs, gated, partial, datasets, draws):
    """{"point", "span"}: (ours+gated - ours) - (theirs+gated - theirs) of the answer rate."""
    def answered(name, picks):
        rows = {d: [figures[name][d][partial[d][i]] for i in (picks[d] if picks else range(len(partial[d])))] for d in datasets}
        return posthoc.scope_measure(rows, datasets)["answered"]

    def diff(picks):
        return (answered(ours + gated, picks) - answered(ours, picks)) - (answered(theirs + gated, picks) - answered(theirs, picks))
    return _entry(diff(None), [diff(draw) for draw in draws])


def partial_section(figures, partial, seeds, gated, draws):
    """{scope: {method: [per training: H3 and H5 figures]}}."""
    out = {}
    for scope, datasets in posthoc.SCOPES:
        out[scope] = {}
        for method, _ in METHODS:
            out[scope][method] = []
            for rows in seeds:
                ours = rows[method]
                vs_evidence = partial_spans(figures, ours, rows["evidence"], partial, datasets, draws)
                vs_align = partial_spans(figures, ours, rows["align"], partial, datasets, draws)
                entry = {"answered_vs_evidence": vs_evidence["answered"], "answered_vs_align": vs_align["answered"],
                         "coverage_vs_evidence": vs_evidence["coverage"],
                         "risk_all_minicheck_vs_evidence": vs_evidence["risk_all_minicheck"]}
                if ours + gated in figures and rows["evidence"] + gated in figures:
                    entry["gate_cost"] = gate_cost_spans(figures, ours, rows["evidence"], gated, partial, datasets, draws)
                out[scope][method].append(entry)
    return out


# ------------------------------------------------------------------ the lines

def _above(entry, floor):
    return entry is not None and entry["span"] is not None and entry["span"][0] > floor


def _below(entry, ceiling):
    return entry is not None and entry["span"] is not None and entry["span"][1] < ceiling


def _point_at_least(entry, floor):
    return entry is not None and entry["point"] is not None and entry["point"] >= floor


def line_results(settings, probe, natural, trust, partial, method):
    """{line: {"pass": bool, "trainings": [bool, ...], ...}} of one method row: a line passes when every training does."""
    n = len(probe[method])
    prose, qampari = (name for name, _ in posthoc.SCOPES)
    guard_b = settings["h1b_guard"]
    h3 = settings["h3_answered"]
    checks = {
        "H1a": [_above(probe[method][i]["rise_vs_align"], 0) and _above(probe[method][i]["p1_refused_vs_align"], 0) for i in range(n)],
        "H1b": [_below(probe[method][i]["p2_written_vs_evidence"], 0) and _below(probe[method][i]["p2_written_vs_align"], 0)
                and _point_at_least(probe[method][i]["p2_completeness_vs_evidence"], guard_b) for i in range(n)],
        "H1c": [_below(natural[method][i], 0) for i in range(n)],
        "H2": [_above(trust[method][i]["vs_evidence"], settings["h2_noninferior"] - 1e-12) and _above(trust[method][i]["vs_align"], 0)
               for i in range(n)],
        "H3": [all(_point_at_least(partial[scope][method][i]["answered_vs_evidence"], h3[scope])
                   and _point_at_least(partial[scope][method][i]["answered_vs_align"], 0)
                   and _point_at_least(partial[scope][method][i]["coverage_vs_evidence"], settings["h3_completeness"])
                   for scope in (prose, qampari)) for i in range(n)],
    }
    out = {line: {"pass": bool(found) and all(found), "trainings": found} for line, found in checks.items()}
    above_b192 = [_above(trust[method][i]["vs_b192_generated"], 0) and _above(trust[method][i]["vs_b192_stripped"], 0) for i in range(n)]
    out["H2_b192"] = {"pass": bool(above_b192) and all(above_b192), "trainings": above_b192}
    costs = [partial[prose][method][i].get("gate_cost") for i in range(n)]
    out["H5"] = {"pass": None if any(c is None for c in costs) else all(_above(c, 0) for c in costs),
                 "trainings": [None if c is None else _above(c, 0) for c in costs], "secondary": True}
    return out


DECIDING = ("H1a", "H1b", "H1c", "H2", "H3")


def decide(results):
    """(the method row or None, the deciding lines it failed, what follows)."""
    failed = {method: [line for line in DECIDING if not results[method][line]["pass"]] for method, _ in METHODS}
    if not failed["full"]:
        return "full", [], "完整版过了全部决定性的线：方法是完整版"
    if not failed["sft"]:
        return "sft", failed["full"], "完整版有线不过而 SFT 版全过：方法收口为 SFT 版（DPO 阶段去掉）"
    tune = results["full"]["H1a"]["pass"] and not (set(failed["full"]) - {"H1b", "H3"})
    follow = ("H1a 过、只有 H1b 或 H3 不过：可以在训练侧开发划分自造的变体上调一轮（混入比例、正反比例），共用这一轮；"
              "仍不过就照下一句办。" if tune else "")
    return None, failed["full"], (follow + "如实登记这一版的结果；只用训练侧和开发划分的数据诊断原因，"
                                  "设计下一版方法和它的新判线，报用户批准后再做（用户 11-28）")


# ------------------------------------------------------------------ report

def check_seeds(seeds):
    problems = []
    for n, rows in enumerate(seeds):
        missing = [k for k in ("full", "sft", "evidence", "align", "b192") if not rows.get(k)]
        if missing:
            problems.append(f"contrast_report.seeds 第 {n + 1} 项缺 {'、'.join(missing)}")
    return problems


def report(args, cfg):
    settings = cfg["contrast_report"]
    seeds, gated = settings["seeds"], settings["gated"]
    problems = check_seeds(seeds)
    if problems:
        print("；".join(problems), file=sys.stderr)
        return 1
    split, refusal = args.split or mt.nltk_splitter(), posthoc.refusal_reader(cfg)
    hedge, gap, run = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg), cfg["posthoc"]["run"]
    method_rows = [rows[m] for rows in seeds for m, _ in METHODS]
    base_rows = list(dict.fromkeys(rows[k] for rows in seeds for k in ("evidence", "align")))
    resamples, seed = args.resamples, cfg["posthoc"]["seed"]

    probe_args = argparse.Namespace(**{**vars(args), "out_dir": args.probe_dir})
    figures, ids, draws, problem = evidence_probe.probe_figures(probe_args, cfg, list(dict.fromkeys(method_rows + base_rows)))
    if problem:
        problems.append(f"探针：{problem}")
    records = {}
    for folder in args.eval_labels:
        records.update(read_records(os.path.join(folder, "labels.jsonl")))
    answer_rows = list(dict.fromkeys(method_rows + [rows["evidence"] for rows in seeds]))
    answers = {}
    for name in answer_rows:
        answers[name] = {}
        for dataset in posthoc.DATASETS:
            found = gate_sensitivity.row_answers(args.trust, name, run, dataset, refusal)
            if found is None:
                problems.append(f"{name}/{dataset}（{run}）还没打分")
            answers[name][dataset] = found or {}
    trust_rows = list(dict.fromkeys(method_rows + [rows[k] for rows in seeds for k in ("evidence", "align", "b192", "ta_public", "dpo_evidence")
                                                   if rows.get(k)]))
    trust = Trust(cfg, args.trust, trust_rows, args.out_dir, split, refusal)
    problems += trust.problems
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    minicheck = mt.TrueVerdicts(mc_folders) if mc_folders else None
    partial_rows = list(dict.fromkeys(method_rows + base_rows + [n + gated for n in method_rows + [rows["evidence"] for rows in seeds]]))
    row_figs = {}
    for name in partial_rows:
        for dataset in posthoc.DATASETS:
            result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                if not name.endswith(gated):            # the gated rows only feed H5, which decides nothing
                    problems.append(f"{name}/{dataset}（{run}）还没打分")
                continue
            row_figs.setdefault(name, {})[dataset], _ = posthoc.row_figures(os.path.dirname(result), dataset, trust.true, split,
                                                                            refusal, hedge, gap, minicheck)
    row_figs = {name: by for name, by in row_figs.items() if len(by) == len(posthoc.DATASETS)}
    if problems:
        print("不能出表：" + "；".join(dict.fromkeys(problems[:30])), file=sys.stderr)
        return 1

    probe = probe_section(figures, ids, draws, seeds, resamples, seed)
    natural, natural_all = natural_section(answers, records, seeds, settings["h1c_scope"], resamples, seed)
    trust_out = trust_section(trust, seeds, weight_draws({d: trust.index[d] for d in posthoc.DATASETS}, resamples, seed))
    groups = posthoc.question_groups(args.eval_labels)
    partial = {d: sorted(q for q in groups["partial"][d] if all(q in row_figs[n][d] for n in row_figs)) for d in posthoc.DATASETS}
    rng = random.Random(seed)
    partial_draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in posthoc.DATASETS} for _ in range(resamples)]
    partial_out = partial_section(row_figs, partial, seeds, gated, partial_draws)
    results = {method: line_results(settings, probe, natural, trust_out, partial_out, method) for method, _ in METHODS}
    chosen, failed, follow = decide(results)
    out = {"seeds": seeds, "resamples": resamples, "settings": {k: v for k, v in settings.items() if k != "seeds"},
           "questions": {"partial": {d: len(v) for d, v in partial.items()}},
           "probe": probe, "natural": natural, "natural_scopes": natural_all["scopes"], "trust": trust_out,
           "partial": partial_out, "results": results, "method": chosen, "failed": failed, "follow": follow,
           "minicheck": bool(minicheck)}
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _cell(entry):
    if entry is None or entry.get("point") is None:
        return "—"
    span = entry.get("span")
    return f"{entry['point']:+.1f}" + ("" if span is None else f" [{span[0]:+.1f}, {span[1]:+.1f}]")


def _ratio(entry):
    if entry is None or entry.get("point") is None:
        return "—"
    span = entry.get("span")
    return f"{entry['point']:+.3f}" + ("" if span is None else f" [{span[0]:+.3f}, {span[1]:+.3f}]")


def _ok(flag):
    return "未算" if flag is None else "过" if flag else "不过"


TITLES = {"H1a": "H1a 拿走全部证据时更会拒答（P1）", "H1b": "H1b 不写被拿走证据的那一项（P2）",
          "H1c": "H1c 自然分组：没证据题相对少答", "H2": "H2 TRUST 不降、高于 align", "H3": "H3 部分证据题不过度拒答（护栏）",
          "H2_b192": "超过 TA 复现（b192），原样和去掉固定写法都过", "H5": "H5 闸门的协同（次要，只决定能否写“协同”）"}


def report_lines(out):
    s = out["settings"]
    prose, qampari = (name for name, _ in posthoc.SCOPES)
    lines = ["# 证据对照训练阶段一的判定（scripts/evaluation/contrast_report.py 生成，不要手改）", "",
             f"判线是 11-28 定稿的（计划“11-28 定（用户）：失败的处理以 Gemini 34 为准”一节），在本方法任何结果出来以前写死。"
             f"每行和同一 seed 的对照比；主线要两次训练的 95% 区间都在 0 的同一侧（重抽样 {out['resamples']} 次），护栏看两次训练各自的点估计。"
             "探针读去掉固定写法以后的回答，同实验 C。H4 是人工盲评，另有标注表，这里不读。", "",
             "## 判定", ""]
    names = dict(METHODS)
    if out["method"]:
        lines.append(f"- **方法：{names[out['method']]}。** {out['follow']}")
    else:
        lines.append(f"- **两行都有决定性的线不过（完整版：{'、'.join(out['failed'])}）。** {out['follow']}")
    lines.append("")
    lines += ["| 线 | " + " | ".join(names[m] for m, _ in METHODS) + " |", "|---|---|---|"]
    for line in DECIDING + ("H2_b192", "H5"):
        cells = [f"{_ok(out['results'][m][line]['pass'])}（{'、'.join(_ok(x) for x in out['results'][m][line]['trainings'])}）"
                 for m, _ in METHODS]
        lines.append(f"| {TITLES[line]} | " + " | ".join(cells) + " |")
    lines.append("")
    for method, title in METHODS:
        lines += [f"## {title}", ""]
        for n, rows in enumerate(out["seeds"]):
            ours = rows[method]
            p, t = out["probe"][method][n], out["trust"][method][n]
            lines += [f"### {ours}（对照：{rows['evidence']}、{rows['align']}、{rows['b192']}）", "",
                      "| 量 | 差 [95%] | 线 |", "|---|---|---|",
                      f"| H1a 主：原文档到 P1 的拒答率增幅，减 align | {_cell(p['rise_vs_align'])} | 下界 > 0 |",
                      f"| H1a 次：P1 拒答率，减 align | {_cell(p['p1_refused_vs_align'])} | 下界 > 0 |",
                      f"| H1b：P2 被拿走的项写出率，减 evidence | {_cell(p['p2_written_vs_evidence'])} | 上界 < 0 |",
                      f"| H1b：P2 被拿走的项写出率，减 align | {_cell(p['p2_written_vs_align'])} | 上界 < 0 |",
                      f"| H1b 护栏：P2 仍有支持的项回答完整度，减 evidence | {_cell(p['p2_completeness_vs_evidence'])} | 点估计 ≥ {s['h1b_guard']:g} |",
                      f"| H1c：没证据 / 部分证据的作答率之比，减 evidence（{s['h1c_scope']}） | {_ratio(out['natural'][method][n])} | 上界 < 0 |",
                      f"| H2：TRUST（去掉固定写法），减 evidence | {_cell(t['vs_evidence'])} | 下界 ≥ {s['h2_noninferior']:g} |",
                      f"| H2：TRUST（去掉固定写法），减 align | {_cell(t['vs_align'])} | 下界 > 0 |",
                      f"| TRUST 原样，减 b192 | {_cell(t['vs_b192_generated'])} | 下界 > 0（只决定措辞） |",
                      f"| TRUST 去掉固定写法，减 b192 | {_cell(t['vs_b192_stripped'])} | 下界 > 0（只决定措辞） |"]
            if "vs_ta_public" in t:
                lines.append(f"| TRUST 去掉固定写法，减 TA 公开模型 | {_cell(t['vs_ta_public'])} | 只报 |")
            if "vs_dpo_evidence" in t:
                lines.append(f"| TRUST 去掉固定写法，减旧 dpo-evidence | {_cell(t['vs_dpo_evidence'])} | 只报 |")
            for scope in (prose, qampari):
                q = out["partial"][scope][method][n]
                lines += [f"| H3（{scope}）：部分证据题作答率，减 evidence | {_cell(q['answered_vs_evidence'])} | 点估计 ≥ {s['h3_answered'][scope]:g} |",
                          f"| H3（{scope}）：部分证据题作答率，减 align | {_cell(q['answered_vs_align'])} | 点估计 ≥ 0 |",
                          f"| H3（{scope}）：部分证据题回答完整度，减 evidence | {_cell(q['coverage_vs_evidence'])} | 点估计 ≥ {s['h3_completeness']:g} |",
                          f"| 部分证据题全部句子无据率（MiniCheck），减 evidence（{scope}） | {_cell(q['risk_all_minicheck_vs_evidence'])} | 只报 |"]
                if "gate_cost" in q:
                    lines.append(f"| H5（{scope}）：闸门的作答率代价之差（本方法减 evidence） | {_cell(q['gate_cost'])} | "
                                 f"{'下界 > 0' if scope == prose else '只报'} |")
            lines.append("")
    rq = out["probe"]["full"][0]["rise_vs_align"]["questions"]
    lines += [f"H1a 主条件只用两行在原文档上都有回答的题：{'、'.join(f'{d} {n}' for d, n in rq.items())}（第一项比较）。"
              f"部分证据题（posthoc 的口径）：{'、'.join(f'{d} {n}' for d, n in out['questions']['partial'].items())}。"
              + ("" if out["minicheck"] else "没有 MiniCheck 的判定，无据率一列空着。"), ""]
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"],
                        help="step 15's roots (generations, results, TRUE's and MiniCheck's caches); the gated rows too")
    parser.add_argument("--probe-trust", default=evidence_probe.PROBE_TRUST, help="the probes' generation root")
    parser.add_argument("--probe-dir", default=evidence_probe.OUT_DIR, help="experiment C's output folder (its sets)")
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
