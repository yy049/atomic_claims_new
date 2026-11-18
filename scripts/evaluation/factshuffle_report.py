"""Experiment B's report (plan, 11-15 and 11-16; the line was set and confirmed before any result): do the gates'
choices of what to write train a better model than the same amount of facts drawn at random?

    python scripts/evaluation/factshuffle_report.py report     # anywhere (NLTK): <out dir>/report.json, report.md
    python scripts/evaluation/factshuffle_report.py report --arm supportshuffle   # the stricter arm (plan, 11-17)

Each pair of factshuffle_report.pairs is (evidence-plain at step 408, the shuffled arm at step 408), seed with seed.
Two measures on factshuffle_report.scope (ELI5 and ExpertQA, every evaluation question; the mean of the sets):
  (i)  TRUST, recomputed per question as main_table does (trust_eval mirrored, every file checked against its own
       result), the mean of the generation seeds (trust.seeds at trust.temperature)
  (ii) the unsupported rate by MiniCheck over all sentences of the answered questions (posthoc.row_figures' support_all,
       the generation seed posthoc.run, which MiniCheck judged), per set the mean over the questions, then over the sets
Intervals are 95%, the questions of every set drawn with replacement, the same draws for every row. Training noise is
the gap between the two trainings of evidence-plain at step 408 (factshuffle_report.noise) on the same measure.

The line: in both pairs, (i)'s difference (evidence-plain - shuffled) above 0 (the interval's lower end) and larger
than the noise, and (ii)'s below 0 (upper end) and larger in size than the noise:
  both hold          "the gain comes from the gates' judgment itself"
  only (i) holds     "holds only by measures that use TRUE"
  only (ii) holds    "holds by the independent judge; TRUST shows no reliable difference"
  neither            innovation two shrinks to the marks' information
Shown, not judged: the shuffled arm against align (factshuffle_report.align: what the writing contributes), every set
apart, F1_AC, the partial-evidence questions (answer rate, completeness, MiniCheck), the pairs of
factshuffle_report.sensitivity (checkpoints chosen by step 14b's rule) when set, and a set whose shuffled targets
differ in mean length from evidence-plain's by more than 5% (targets_factshuffle_stats.json) is marked "control not
strict" there.

--arm supportshuffle reads supportshuffle_report and targets_supportshuffle_stats.json instead, for the stricter arm
whose facts are drawn only from the claims the fact gate passed (user, 11-17). Both arms' supported facts, so the
line is TRUST alone (in both pairs above 0 and larger than the noise): "among supported claims, the gates' choice of
on-topic ones helps too"; otherwise B's gain is mainly the fact gate's. MiniCheck is shown; supportshuffle_report.shown
adds pairs to show (the stricter arm against B's, which splits B's gain into the two gates' parts).

Plan 11-18: both shuffled arms cite at random, and the unsupported rate and F1_GC are judged against the documents a
sentence cites, so almost all of their gap was citations. Every report now also shows the four parts of TRUST and the
unsupported rate against all five documents (MiniCheck, minicheck_judge.py judge --passage all; "—" for a row not
judged so). --arm supportcite reads supportcite_report: the stricter arm's draws cited as evidence cites, which differs
from evidence-plain only in the answer gate; its line is the stricter arm's (TRUST alone).
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import main_table as mt  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.trust_score import _RUN, _json, figures as result_figures  # noqa: E402

OUT_DIR = "outputs_factshuffle"
MEASURES = ("trust", "f1_gr", "f1_ac", "f1_gc", "unsupported", "content")
ARMS = {    # --arm -> (config section, output dir, stats file, the measures the line reads, title, (passed, failed) under TRUST alone)
    "factshuffle": ("factshuffle_report", "outputs_factshuffle", "targets_factshuffle_stats.json", ("trust", "unsupported"),
                    "实验 B：判定挑的事实对随机挑的事实", None),
    "supportshuffle": ("supportshuffle_report", "outputs_supportshuffle", "targets_supportshuffle_stats.json", ("trust",),
                       "更严的 B：判定挑的事实对有据陈述里随机挑的事实",
                       ("按线过；但这一臂的引用是随机的，差几乎全在引用上，不能读成回答关的作用（计划 11-18）",
                        "不过：B 的提升主要来自事实关；在有据陈述之内判定挑的和随机挑的差不可靠")),
    "supportcite": ("supportcite_report", "outputs_supportcite", "targets_supportcite_stats.json", ("trust",),
                    "更严的 B 重做：判定挑的事实对有据陈述里随机挑的事实，引用两边都照 evidence 的办法",
                    ("在有据的陈述里，判定挑切题的也带来提升（回答关的作用；两边引用的办法一样）",
                     "不过：引用的办法一样、只差回答关时，判定挑的和随机挑的差不可靠（剂量小：ELI5 约两成，只能写这个剂量下没看出）")),
}


def runs(roots, row, temperature):
    """The run folders of a row at the temperature (a later root replaces an earlier one's run)."""
    found = {}
    for root in roots:
        folder = os.path.join(root, row)
        for run in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            match = _RUN.match(run)
            if match and float(match[1]) == temperature:
                found[run] = os.path.join(folder, run)
    return found


class Rows:
    """Per row: TRUST columns of every generation seed and the MiniCheck figures of posthoc.run, per set."""

    def __init__(self, cfg, args, names, datasets):
        self.datasets, self.problems = datasets, []
        temperature, run = float(cfg["trust"]["temperature"]), cfg["posthoc"]["run"]
        hedge, gap = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
        split, refusal = args.split or mt.nltk_splitter(), posthoc.refusal_reader(cfg)
        self.true = mt.TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None))
        minicheck = mt.TrueVerdicts(posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/"))))
        self.parts, self.mc, self.index, self.lengths, self.content_figures = {}, {}, {}, {}, {}
        self.content_missing = []
        for name in names:
            found = runs(args.trust, name, temperature)
            if not found:
                self.problems.append(f"{name}：没有 t{temperature:g} 的生成")
                continue
            for run_name, folder in found.items():
                for dataset in datasets:
                    path, result = os.path.join(folder, f"{dataset}.json"), os.path.join(folder, f"{dataset}.result.json")
                    if not os.path.exists(result):
                        self.problems.append(f"{name}/{run_name}/{dataset} 还没打分")
                        continue
                    parts = mt.file_parts(path, dataset, os.path.join(args.out_dir, "items", name, run_name, f"{dataset}.json"),
                                          self.true, split, refusal, None)
                    mine = mt.trust_scores(mt.trust_columns(parts, {p["id"]: n for n, p in enumerate(parts)}))
                    theirs = result_figures(_json(result), dataset)
                    if any(abs(mine[k] - theirs[k]) > mt.TOLERANCE for k in ("TRUST", "F1_GR", "F1_AC", "F1_GC")):
                        self.problems.append(f"{name}/{run_name}/{dataset}：逐题重算的 TRUST 和 trust_eval 的结果不一致")
                    self.parts[name, run_name, dataset] = parts
                    answered = [len(mt.remove_citations(item["output"]).split()) for item in _json(path)["data"]
                                if not refusal(mt.remove_citations(item["output"]))]
                    self.lengths[name, run_name, dataset] = sum(answered) / len(answered) if answered else None
            if run not in found:
                self.problems.append(f"{name}：没有 {run}，MiniCheck 的数没法算")
                continue
            for dataset in datasets:
                if os.path.exists(os.path.join(found[run], f"{dataset}.result.json")):
                    figures, _ = posthoc.row_figures(found[run], dataset, self.true, split, refusal, hedge, gap, minicheck)
                    short = sum(f["unjudged_minicheck"] for f in figures.values())
                    if short:
                        self.problems.append(f"{name}/{dataset} 有 {short} 句 MiniCheck 没判（minicheck_judge.py judge {name}）")
                    self.mc[name, dataset] = figures
                    shares, unjudged = content_shares(found[run], dataset, minicheck, split, refusal, hedge, gap)
                    if unjudged:
                        self.content_missing.append(f"{name}/{dataset} {unjudged} 句")
                    else:
                        self.content_figures[name, dataset] = shares
        for (_, _, dataset), parts in self.parts.items():
            ids = sorted(p["id"] for p in parts)
            known = self.index.setdefault(dataset, ids)
            if ids != known:
                self.problems.append(f"{dataset}：各行的题不一样")
        self.cols = {key: mt.trust_columns(parts, {i: n for n, i in enumerate(self.index[key[2]])}) for key, parts in self.parts.items()}
        if self.true.missing:
            self.problems.append(f"{self.true.missing} 条 TRUE 判定不在缓存里")

    def trust(self, name, dataset, w=None, key="TRUST"):
        values = [mt.trust_scores(cols, w)[key] for (n, _, d), cols in self.cols.items() if n == name and d == dataset]
        return sum(values) / len(values) if values else None

    def f1_ac(self, name, dataset, w=None):
        return self.trust(name, dataset, w, "F1_AC")

    def f1_gr(self, name, dataset, w=None):
        return self.trust(name, dataset, w, "F1_GR")

    def f1_gc(self, name, dataset, w=None):
        return self.trust(name, dataset, w, "F1_GC")

    def content(self, name, dataset, w=None):
        """The unsupported rate against all five documents (posthoc.run), as `unsupported` reads the cited ones."""
        shares = self.content_figures.get((name, dataset))
        if shares is None:
            return None
        num = den = 0.0
        for n, q in enumerate(self.index[dataset]):
            share = shares.get(q)
            if share is None:
                continue
            weight = 1 if w is None else w[n]
            num, den = num + weight * share, den + weight
        return 100 * (1 - num / den) if den else None

    def unsupported(self, name, dataset, w=None, ids=None):
        figures = self.mc.get((name, dataset))
        if figures is None:
            return None
        num = den = 0.0
        for n, q in enumerate(self.index[dataset]):
            f = figures.get(q)
            if f is None or f["support_all_minicheck"] is None or (ids is not None and q not in ids):
                continue
            weight = 1 if w is None else w[n]
            num, den = num + weight * f["support_all_minicheck"], den + weight
        return 100 * (1 - num / den) if den else None

    def words(self, name, dataset):
        """Mean words of the answered outputs (citations removed), the mean over the generation seeds; shown only."""
        values = [v for (n, _, d), v in self.lengths.items() if n == name and d == dataset and v is not None]
        return sum(values) / len(values) if values else None

    def value(self, measure, name, datasets, weights=None):
        found = [getattr(self, measure)(name, d, weights[d] if weights else None) for d in datasets]
        return None if any(v is None for v in found) else sum(found) / len(found)


def content_shares(folder, dataset, judge, split, refusal, hedge, gap):
    """({eval id: share of the sentences all five documents support}, sentences not judged) of the answers a row did
    not refuse, the sentences minicheck_judge.py --passage all asks about."""
    shares, unjudged = {}, 0
    for item, plain in posthoc.scored_items(folder, dataset):
        if refusal(plain["output"]):
            continue
        documents = posthoc.all_documents(item)
        verdicts = [judge.get(documents, claim) for _, _, claim in
                    posthoc.risk_pairs(item, posthoc._sentences(item, dataset, split, gap), hedge) if claim]
        unjudged += sum(v is None for v in verdicts)
        judged = [v for v in verdicts if v is not None]
        if judged:
            shares[item["eval_id"]] = sum(judged) / len(judged)
    return shares, unjudged


def differences(rows, pairs, datasets, draws):
    """[(a, b, {measure: {"point", "span"}})] of a - b."""
    out = []
    for a, b in pairs:
        entry = {}
        for measure in MEASURES:
            x, y = rows.value(measure, a, datasets), rows.value(measure, b, datasets)
            seen = []
            for w in draws:
                xa, yb = rows.value(measure, a, datasets, w), rows.value(measure, b, datasets, w)
                if xa is not None and yb is not None:
                    seen.append(xa - yb)
            seen.sort()
            entry[measure] = {"point": None if x is None or y is None else x - y,
                              "span": [seen[int(.025 * len(seen))], seen[int(.975 * len(seen)) - 1]] if seen else None}
        out.append((a, b, entry))
    return out


def verdict(found, noise, judge=("trust", "unsupported"), texts=None):
    """(which holds: "both" / "true_only" / "minicheck_only" / "neither", why) by the line; with judge ("trust",),
    the stricter arms' line: ("trust" / "neither", why), why from `texts` (passed, failed) when given."""
    def ok_true(d):
        t = d["trust"]
        return t["span"] is not None and t["span"][0] > 0 and t["point"] > noise["trust"]

    def ok_mc(d):
        m = d["unsupported"]
        return m["span"] is not None and m["span"][1] < 0 and -m["point"] > noise["unsupported"]
    t_ok = all(ok_true(d) for _, _, d in found)
    if tuple(judge) == ("trust",):
        passed, failed = texts or ("在有据的陈述里，判定挑切题的也带来提升（回答关的作用）",
                                   "不过：B 的提升主要来自事实关；在有据陈述之内判定挑的和随机挑的差不可靠")
        return ("trust", passed) if t_ok else ("neither", failed)
    m_ok = all(ok_mc(d) for _, _, d in found)
    if t_ok and m_ok:
        return "both", "提升来自判定本身"
    if t_ok:
        return "true_only", "只在含 TRUE 的指标下成立"
    if m_ok:
        return "minicheck_only", "独立判官下成立，TRUST 无可靠差别"
    return "neither", "不过：创新点二缩成“标记有信息量”一条"


def report(args, cfg):
    section, _, stats_name, judge, title, texts = ARMS[args.arm]
    settings = cfg[section]
    pairs = [tuple(p) for p in settings["pairs"]]
    shown = [tuple(p) for key in ("align", "shown", "sensitivity") for p in settings.get(key) or []]
    noise_pair = tuple(settings["noise"])
    scope = list(settings["scope"])
    names = list(dict.fromkeys([n for p in pairs + shown for n in p] + list(noise_pair)))
    rows = Rows(cfg, args, names, posthoc.DATASETS)
    if rows.problems:
        print("不能出表：" + "；".join(dict.fromkeys(rows.problems[:20])), file=sys.stderr)
        return 1
    rng = random.Random(cfg["posthoc"]["seed"])
    draws = []
    for _ in range(args.resamples):
        weights = {}
        for dataset in posthoc.DATASETS:
            n = len(rows.index[dataset])
            w = [0] * n
            for i in rng.choices(range(n), k=n):
                w[i] += 1
            weights[dataset] = w
        draws.append(weights)
    def gap(m):
        a, b = rows.value(m, noise_pair[0], scope), rows.value(m, noise_pair[1], scope)
        return None if a is None or b is None else abs(a - b)
    noise = {m: gap(m) for m in MEASURES}
    main = differences(rows, pairs, scope, draws)
    holds, why = verdict(main, noise, judge, texts)
    per_set = {d: differences(rows, pairs, [d], draws) for d in posthoc.DATASETS}
    stats_path = os.path.join(args.run_dir, stats_name)
    not_strict = []
    if os.path.exists(stats_path):
        by = _json(stats_path)["by_dataset"]
        not_strict = [d for d in scope if by.get(d, {}).get("length_within_5pct") is False]
    groups = posthoc.question_groups(args.eval_labels)
    partial = {d: set(groups["partial"][d]) for d in scope}
    def mean(values):
        return None if None in values else sum(values) / len(values)
    partial_rows = {}
    for name in names:
        answered, unsupported, completeness = [], [], []
        for d in scope:
            figures = rows.mc.get((name, d), {})
            chosen = [figures[q] for q in partial[d] if q in figures]
            answered.append(100 * sum(f["answered"] for f in chosen) / len(chosen) if chosen else None)
            completeness.append(100 * sum(f["ac"] for f in chosen) / len(chosen) if chosen else None)
            unsupported.append(rows.unsupported(name, d, ids=partial[d]))
        partial_rows[name] = {"answered": mean(answered), "unsupported": mean(unsupported), "completeness": mean(completeness)}
    out = {"arm": args.arm, "title": title, "judge": list(judge), "scope": scope, "resamples": args.resamples, "noise": noise,
           "holds": holds, "write": why, "not_strict": not_strict, "content_missing": rows.content_missing,
           "levels": {n: {m: rows.value(m, n, scope) for m in MEASURES} for n in names},
           "words": {n: {d: rows.words(n, d) for d in posthoc.DATASETS} for n in names},
           "pairs": [{"ours": a, "theirs": b, **d} for a, b, d in main],
           "shown": [{"ours": a, "theirs": b, **d} for a, b, d in differences(rows, shown, scope, draws)],
           "per_set": {ds: [{"ours": a, "theirs": b, **d} for a, b, d in found] for ds, found in per_set.items()},
           "partial": partial_rows}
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
    judged = "只判 TRUST，其余只报" if out.get("judge") == ["trust"] else "判 TRUST 和 MiniCheck（所引文档），其余只报"
    lines = [f"# {out.get('title', ARMS['factshuffle'][4])}（scripts/evaluation/factshuffle_report.py 生成，不要手改）", "",
             f"范围：{'、'.join(out['scope'])} 两集平均，全部评测题；重抽样 {out['resamples']} 次。两边都用第 408 步，同 seed 配对。"
             "TRUST 和它的三项逐题重算、生成 seed 平均。无据率是 MiniCheck 判的全部句子：“所引”对着句子引的文档（和 F1_GC 一样看引用），"
             f"“五篇”对着题目的全部五篇文档（不看引用，计划 11-18 加，只报）。{judged}。判法见计划 11-15、11-16、11-17、11-18。", "",
             f"训练噪声（evidence-plain 两次训练之差）：TRUST {out['noise']['trust']:.2f}，无据率（所引）{out['noise']['unsupported']:.2f}", "",
             f"**判定：** {out['write']}", ""]
    if out["not_strict"]:
        lines += [f"对照不严（打乱版的平均长度和 evidence-plain 差 5% 以上）：{'、'.join(out['not_strict'])}", ""]
    if out.get("content_missing"):
        lines += ["“五篇”一列还没判全，显示为 —（minicheck_judge.py judge --passage all <行>）：" + "；".join(out["content_missing"]), ""]
    columns = [("trust", "TRUST"), ("f1_gr", "F1_GR"), ("f1_ac", "F1_AC"), ("f1_gc", "F1_GC"), ("unsupported", "无据率（所引）"),
               ("content", "无据率（五篇）")]
    head = ["| 比较 | " + " | ".join(f"{title} 差" for _, title in columns) + " |", "|---|" + "---|" * len(columns)]

    def pair_line(p, prefix=""):
        return f"| {prefix}{p['ours']} − {p['theirs']} | " + " | ".join(_span(p[key]) if key in p else "—" for key, _ in columns) + " |"
    lines += head + [pair_line(p) for p in out["pairs"]]
    lines += ["", "只报：", ""] + head + [pair_line(p) for p in out["shown"]]
    lines += ["", "各行的数（范围内两集平均）：", "",
              "| 行 | " + " | ".join(title for _, title in columns) + " | 部分证据题：作答率 | 部分证据题：回答完整度 | 部分证据题：无据率（所引） |",
              "|---|" + "---|" * (len(columns) + 3)]
    for name, level in out["levels"].items():
        p = out["partial"][name]
        lines.append(f"| {name} | " + " | ".join(_num(level.get(key)) for key, _ in columns) + f" | {_num(p['answered'])} | "
                     f"{_num(p['completeness'])} | {_num(p['unsupported'])} |")
    if out.get("words"):
        lines += ["", "作答的平均词数（去掉引用，生成 seed 平均；只报，11-18 在看到结果以前加，为了看目标长度的差有没有传到回答上）：", "",
                  "| 行 | " + " | ".join(posthoc.DATASETS) + " |", "|---|" + "---|" * len(posthoc.DATASETS)]
        for name, found in out["words"].items():
            lines.append(f"| {name} | " + " | ".join(_num(found[d]) for d in posthoc.DATASETS) + " |")
    lines += ["", "各集（只报）：", "", "| 集 | 比较 | " + " | ".join(f"{title} 差" for _, title in columns) + " |",
              "|---|---|" + "---|" * len(columns)]
    for dataset, found in out["per_set"].items():
        for p in found:
            lines.append(f"| {dataset} " + pair_line(p))
    lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"])
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--arm", choices=tuple(ARMS), default="factshuffle", help="factshuffle: experiment B; supportshuffle: its stricter arm; supportcite: that arm cited as evidence cites")
    parser.add_argument("--run-dir", default="outputs_label_full", help="where targets_<arm>_stats.json is")
    parser.add_argument("--out-dir", help="default outputs_<arm>")
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    args.out_dir = args.out_dir or ARMS[args.arm][1]
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
