"""The matched subset (the tutor's suggestion of 11-13; line confirmed by the user on 11-20): once answering and answer
length are matched, are the answers of the model trained on our targets still better grounded than align's?

    python scripts/evaluation/matched_subset.py report     # anywhere (NLTK): <out dir>/report.json, report.md

The tutor's worry: the gain of our targets over the dataset's own (align) may come from answering at another rate and
writing shorter answers, not from the answers being better grounded. The 11-15 line matched question by question
(both answer, lengths within matched_subset.ratio of each other), which leaves too few ELI5 questions (13 and 29), so
the line follows the tutor's stratification instead, the pairwise version shown only:

  questions  those both rows of a pair answer (Trust-Score's refusal rule on the answer with the hedge mark and gap
             sentences taken out, as the main table reads it), per set
  bands      each answer falls in a band of its own length: the words of that answer without citations, cut at
             matched_subset.bins
  compare    in every band where both rows have at least matched_subset.min_per_bin judged answers (the full sample
             decides), the two rows' mean unsupported rates; the bands averaged, each weighted by the two rows'
             answers in it
  measure    MiniCheck's unsupported rate over all the sentences of an answer, marked ones too (align marks nothing,
             so the unmarked rate alone would favour ours), gap sentences out, against the documents they cite
  line       for every pair of matched_subset.pairs (ours, align): the mean over matched_subset.datasets of each set's
             difference, ours - align, 95% upper bound < 0

Shown, not judged: matched_subset.shown; the unmarked sentences' rate, TRUE's rate (partly self-judged), answer
completeness and TRUE's citation F1 (both as Trust-Score reads them), all by the same bands; the difference over all the
questions both answer without bands; the 11-15 pairwise version; the four sets one by one; each row's answer rate.
Intervals: the questions both answer drawn again within each set, posthoc.resamples times (a seed per pair from
posthoc.seed), the bands kept as the full sample has them.
"""
import argparse
import bisect
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter, question_parts, remove_citations  # noqa: E402

OUT_DIR = "outputs_matched_subset"
JUDGED = "unsupported"
MEASURES = ("unsupported", "unsupported_unmarked", "unsupported_true", "completeness", "citation_f1")
NAMES = {"unsupported": "无据率（全部句子，MiniCheck）", "unsupported_unmarked": "无据率（不带标记的句子，MiniCheck）",
         "unsupported_true": "无据率（全部句子，TRUE，部分自判）", "completeness": "回答完整度", "citation_f1": "引用 F1（TRUE）"}
SET_NAMES = {"asqa": "ASQA", "qampari": "QAMPARI", "eli5": "ELI5", "expertqa": "ExpertQA"}


def answers(folder, dataset, true, minicheck, split, refusal, hedge, gap):
    """({eval id: an answer's figures, None for a refusal}, judgments missing): words, the unsupported rates, the
    completeness and the citations' [recall, precision] (None when there is nothing to judge)."""
    figures, _ = posthoc.row_figures(folder, dataset, true, split, refusal, hedge, gap, minicheck)
    out, missing = {}, 0
    for item, plain in posthoc.scored_items(folder, dataset):
        found = figures[item["eval_id"]]
        if not found["answered"]:
            out[item["eval_id"]] = None
            continue
        missing += found["unjudged"] + found["unjudged_minicheck"]

        def rate(key):
            return None if found[key] is None else 1 - found[key]
        out[item["eval_id"]] = {
            "words": len(remove_citations(plain["output"]).split()),
            "unsupported": rate("support_all_minicheck"), "unsupported_unmarked": rate("support_minicheck"),
            "unsupported_true": rate("support_all"), "completeness": found["ac"],
            "citation_f1": question_parts(plain, dataset, true, split, refusal)["cit"]}
    return out, missing


def band(words, bins):
    return bisect.bisect_right(bins, words)


def value(values, measure):
    """A band's (or a sample's) figure from its answers' values, in points; None without one."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    if measure == "citation_f1":                # Trust-Score's F1 of the mean recall and precision
        recall = sum(v[0] for v in values) / len(values)
        precision = sum(v[1] for v in values) / len(values)
        return 100 * 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return 100 * sum(values) / len(values)


def kept_bands(x, y, questions, bins, least):
    """The bands where both rows have at least `least` answers judged on the line's measure."""
    out = []
    for b in range(len(bins) + 1):
        nx = sum(1 for q in questions if band(x[q]["words"], bins) == b and x[q][JUDGED] is not None)
        ny = sum(1 for q in questions if band(y[q]["words"], bins) == b and y[q][JUDGED] is not None)
        if nx >= least and ny >= least:
            out.append(b)
    return out


def stratified(x, y, questions, measure, kept, bins):
    """ours - theirs within the kept bands, each weighted by the two rows' answers in it; None when no band is left."""
    num = den = 0.0
    for b in kept:
        vx = [x[q][measure] for q in questions if band(x[q]["words"], bins) == b and x[q][measure] is not None]
        vy = [y[q][measure] for q in questions if band(y[q]["words"], bins) == b and y[q][measure] is not None]
        if not vx or not vy:
            continue
        weight = len(vx) + len(vy)
        num += weight * (value(vx, measure) - value(vy, measure))
        den += weight
    return num / den if den else None


def overall(x, y, questions, measure):
    """ours - theirs over all the questions both answer, without bands."""
    a, b = value([x[q][measure] for q in questions], measure), value([y[q][measure] for q in questions], measure)
    return None if a is None or b is None else a - b


def paired(x, y, matched):
    """ours - theirs on the line's measure over the questions matched one by one (the 11-15 version)."""
    pairs = [(x[q][JUDGED], y[q][JUDGED]) for q in matched if x[q][JUDGED] is not None and y[q][JUDGED] is not None]
    return 100 * sum(a - b for a, b in pairs) / len(pairs) if pairs else None


def span(values):
    values = sorted(v for v in values if v is not None)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None


def set_entry(x, y, settings):
    """One set of one pair: the questions, the bands and every difference (points), and the material for draws."""
    bins, (low, high) = [float(b) for b in settings["bins"]], settings["ratio"]
    questions = sorted(q for q in x if x[q] is not None and y.get(q) is not None)
    kept = kept_bands(x, y, questions, bins, int(settings["min_per_bin"]))
    matched = [q for q in questions if y[q]["words"] and low <= x[q]["words"] / y[q]["words"] <= high]
    bands = []
    for b in range(len(bins) + 1):
        ours = [q for q in questions if band(x[q]["words"], bins) == b]
        theirs = [q for q in questions if band(y[q]["words"], bins) == b]
        bands.append({"band": b, "kept": b in kept, "answers": [len(ours), len(theirs)],
                      "words": [sum(x[q]["words"] for q in ours) / len(ours) if ours else None,
                                sum(y[q]["words"] for q in theirs) / len(theirs) if theirs else None],
                      "unsupported": [value([x[q][JUDGED] for q in ours], JUDGED), value([y[q][JUDGED] for q in theirs], JUDGED)]})
    return {"questions": len(questions), "answered": [100 * sum(v is not None for v in x.values()) / len(x),
                                                      100 * sum(v is not None for v in y.values()) / len(y)],
            "kept": kept, "bands": bands, "matched": len(matched),
            "stratified": {m: stratified(x, y, questions, m, kept, bins) for m in MEASURES},
            "overall": {m: overall(x, y, questions, m) for m in MEASURES},
            "paired": paired(x, y, matched),
            "_questions": questions, "_matched": matched}


def pair_entry(rows, ours, theirs, settings, datasets, resamples, seed):
    """{"sets": {set: entry}, "scope": {...}}: each set's differences, and the scope's (the mean over `datasets`)
    with intervals from the same draws for every measure."""
    bins = [float(b) for b in settings["bins"]]
    sets = {d: set_entry(rows[ours][d], rows[theirs][d], settings) for d in posthoc.DATASETS}
    rng = random.Random(f"{seed}/{ours}/{theirs}")
    seen = {m: [] for m in MEASURES}
    seen_paired = []
    for _ in range(resamples):
        per = {m: [] for m in MEASURES}
        per_paired = []
        for d in datasets:
            entry, x, y = sets[d], rows[ours][d], rows[theirs][d]
            qs = entry["_questions"]
            drawn = [qs[rng.randrange(len(qs))] for _ in qs] if qs else []
            for m in MEASURES:
                per[m].append(stratified(x, y, drawn, m, entry["kept"], bins))
            ms = entry["_matched"]
            per_paired.append(paired(x, y, [ms[rng.randrange(len(ms))] for _ in ms]) if ms else None)
        for m in MEASURES:
            if all(v is not None for v in per[m]):
                seen[m].append(sum(per[m]) / len(per[m]))
        if all(v is not None for v in per_paired):
            seen_paired.append(sum(per_paired) / len(per_paired))

    def mean(values):
        return None if any(v is None for v in values) else sum(values) / len(values)
    scope = {m: {"point": mean([sets[d]["stratified"][m] for d in datasets]), "span": span(seen[m])} for m in MEASURES}
    scope["overall"] = {m: mean([sets[d]["overall"][m] for d in datasets]) for m in MEASURES}
    scope["paired"] = {"point": mean([sets[d]["paired"] for d in datasets]), "span": span(seen_paired),
                       "questions": {d: sets[d]["matched"] for d in datasets}}
    for entry in sets.values():
        entry.pop("_questions")
        entry.pop("_matched")
    return {"ours": ours, "theirs": theirs, "sets": sets, "scope": scope}


def report(args, cfg):
    settings, run = cfg["matched_subset"], cfg["posthoc"]["run"]
    hedge, gap = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
    split, refusal = args.split or nltk_splitter(), posthoc.refusal_reader(cfg)
    datasets = list(settings["datasets"])
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    true, minicheck = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None)), TrueVerdicts(mc_folders)
    pairs, shown = [tuple(p) for p in settings["pairs"]], [tuple(p) for p in settings["shown"]]
    rows, problems = {}, []
    for name in dict.fromkeys(n for pair in pairs + shown for n in pair):
        rows[name] = {}
        for dataset in posthoc.DATASETS:
            result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                problems.append(f"{name}/{dataset} 还没打分")
                continue
            rows[name][dataset], missing = answers(os.path.dirname(result), dataset, true, minicheck, split, refusal, hedge, gap)
            if missing:
                problems.append(f"{name}/{dataset} 有 {missing} 句没有判定")
    if true.missing:
        problems.append(f"{true.missing} 条 TRUE 判定不在缓存里")
    if problems:
        print("不能出表：" + "；".join(problems), file=sys.stderr)
        return 1
    seed = cfg["posthoc"]["seed"]
    out = {"run": run, "bins": settings["bins"], "min_per_bin": settings["min_per_bin"], "ratio": settings["ratio"],
           "datasets": datasets, "resamples": args.resamples,
           "pairs": [pair_entry(rows, a, b, settings, datasets, args.resamples, seed) for a, b in pairs],
           "shown": [pair_entry(rows, a, b, settings, datasets, args.resamples, seed) for a, b in shown]}
    verdicts = [p["scope"][JUDGED]["span"] is not None and p["scope"][JUDGED]["span"][1] < 0 for p in out["pairs"]]
    out["verdict"] = {"passed": bool(verdicts) and all(verdicts), "pairs": verdicts}
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _num(v, signed=False):
    return "—" if v is None else (f"{v:+.1f}" if signed else f"{v:.1f}")


def _span(entry):
    if entry["point"] is None or entry["span"] is None:
        return "—"
    return f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def band_names(bins):
    edges = [int(b) if float(b).is_integer() else b for b in bins]
    names = [f"<{edges[0]}"] + [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + [f"≥{edges[-1]}"]
    return names


def report_lines(out):
    scope = "、".join(SET_NAMES[d] for d in out["datasets"])
    names = band_names(out["bins"])
    v = out["verdict"]
    lines = ["# 匹配子集（scripts/evaluation/matched_subset.py 生成，不要手改）", "",
             f"生成 {out['run']}。只用两边都作答的题（去掉标记和缺答句后，按 Trust-Score 的拒答规则），每个回答按自己的词数分档"
             f"（{'、'.join(names)}），一档里两边都至少 {out['min_per_bin']} 条才比，各档按两边回答数之和加权。差是前一行减后一行；"
             f"范围是 {scope} 各集的差再平均；区间是各集内按题重抽样 {out['resamples']} 次。线 11-20 用户确认：无据率（全部句子，MiniCheck）"
             "差的区间上界 < 0，每对都要过。", "",
             f"**判定：{'过' if v['passed'] else '不过'}**（" + "、".join("过" if x else "不过" for x in v["pairs"]) + "）", ""]
    for title, entries in (("判的比较", out["pairs"]), ("只报的比较", out["shown"])):
        if not entries:
            continue
        lines += [f"## {title}：{scope}", "", "| 比较 | " + " | ".join(NAMES[m] for m in MEASURES) + " | 不分档（全部句子无据率） | 逐题配对（11-15 的线，只报） |",
                  "|---|" + "---|" * (len(MEASURES) + 2)]
        for p in entries:
            s = p["scope"]
            pair_q = "、".join(f"{SET_NAMES[d]} {n}" for d, n in s["paired"]["questions"].items())
            lines.append(f"| {p['ours']} − {p['theirs']} | " + " | ".join(_span(s[m]) for m in MEASURES)
                         + f" | {_num(s['overall'][JUDGED], True)} | {_span(s['paired'])}（{pair_q} 题） |")
        lines.append("")
    lines += ["## 各集（分档后的差；只报）", "", "| 比较 | 集 | 作答率（前 / 后） | 两边都作答 | 计入的档 | 无据率差（全部句子） | 回答完整度差 | 引用 F1 差 | 逐题配对的题 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for p in out["pairs"] + out["shown"]:
        for d, e in p["sets"].items():
            kept = "、".join(names[b] for b in e["kept"]) or "无"
            lines.append(f"| {p['ours']} − {p['theirs']} | {SET_NAMES[d]} | {_num(e['answered'][0])} / {_num(e['answered'][1])} | {e['questions']} | {kept} | "
                         f"{_num(e['stratified']['unsupported'], True)} | {_num(e['stratified']['completeness'], True)} | "
                         f"{_num(e['stratified']['citation_f1'], True)} | {e['matched']} |")
    lines += ["", "## 各档（判的比较；回答数、平均词数、无据率，前 / 后）", ""]
    for p in out["pairs"]:
        for d in out["datasets"]:
            e = p["sets"][d]
            lines += [f"**{p['ours']} − {p['theirs']}，{SET_NAMES[d]}**", "", "| 档 | 计入 | 回答数 | 平均词数 | 无据率 |", "|---|---|---|---|---|"]
            for b in e["bands"]:
                lines.append(f"| {names[b['band']]} | {'是' if b['kept'] else '否'} | {b['answers'][0]} / {b['answers'][1]} | "
                             f"{_num(b['words'][0])} / {_num(b['words'][1])} | {_num(b['unsupported'][0])} / {_num(b['unsupported'][1])} |")
            lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="step 15's roots: the rows' scored files and the judges' caches")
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
