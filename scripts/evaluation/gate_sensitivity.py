"""How the gate's refusals follow missing evidence, beside the trainings' (plan 11-24, extra c). Shown, not judged:
point estimates of a rougher version (no-evidence questions over four sets against partial-evidence ones over the
three prose sets) were looked at on 11-24 before this report was written.

    python3 scripts/evaluation/gate_sensitivity.py report    # no models, no NLTK: <out dir>/report.json, report.md

Questions are grouped three ways from the evaluation-side records: by Trust-Score's per-document marks alone (the
main reading: no gold item found / some but not all), by our gates alone (no gold claim labelled 1 or 4 / some but
not all), and by both (posthoc.question_groups). Trust-Score marks documents with TRUE, which the gate's fact gate
uses too, so even the first grouping is not wholly apart from the gate.

A question is answered when its answer, with the fixed forms out, does not read as a refusal: posthoc.row_figures'
"answered". For each (as generated, through the gate) row of gate_sensitivity.rows and each group: the answer rates,
and the share of the answered questions the gate turns into refusals (the gate only deletes, so this is
1 - answered after / answered before; a question answered only after the gate is counted and reported). The
inference side is the gap between that share on no-evidence and on partial-evidence questions. For each pair of
gate_sensitivity.trainings, the training side is each row's answer rate on no-evidence questions over its rate on
partial-evidence ones, and the difference of that ratio between the two trainings. Every figure is a mean over the
sets of a scope of per-set figures; intervals resample questions within each set and group, the same draws for
every row. With --posthoc-report, the answer rates on the no-evidence questions of the third grouping, over the four
sets, must equal posthoc's table of them, or nothing is written.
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
from scripts.evaluation import posthoc  # noqa: E402

OUT_DIR = "outputs_gate_sensitivity"
GROUPINGS = (("trust_score", "只按 Trust-Score 的标记（主口径）"), ("ours", "只按我们的判定"), ("both", "两种都判（posthoc 的口径）"))
KINDS = ("none", "partial")
SCOPES = posthoc.SCOPES + (("四集", posthoc.DATASETS),)
CHECK_TOLERANCE = 0.05


def groupings(records):
    """{grouping: {"none" | "partial": {dataset: [ids]}}} of the evaluation-side records."""
    out = {g: {k: collections.defaultdict(list) for k in KINDS} for g, _ in GROUPINGS}
    for record_id, record in records.items():
        found = sum(1 for flag in record["trust_score"]["found"] if flag)
        total = len(record["trust_score"]["found"])
        good = sum(claim["label"] in posthoc.ON_TOPIC for claim in record["claims"])
        claims = len(record["claims"])
        kinds = {"trust_score": "none" if found == 0 else "partial" if found < total else None,
                 "ours": "none" if good == 0 else "partial" if good < claims else None,
                 # posthoc.question_groups
                 "both": "partial" if 0 < found < total and 0 < good < claims else "none" if found == 0 and good == 0 else None}
        for grouping, kind in kinds.items():
            if kind:
                out[grouping][kind][record["dataset"]].append(record_id)
    return out


def row_answers(roots, name, run, dataset, refusal):
    """{eval id: 1 if answered else 0} of a row's scored file, or None when it is not scored."""
    result = posthoc.first_existing(roots, name, run, f"{dataset}.result.json")
    if result is None:
        return None
    return {item["eval_id"]: int(not refusal(plain["output"])) for item, plain in posthoc.scored_items(os.path.dirname(result), dataset)}


def masks(answers, names, ids):
    """One int per question: bit i is whether names[i] answered it."""
    return [sum(answers[name][q] << i for i, name in enumerate(names)) for q in ids]


def _answered(counts, bit):
    return sum(c for m, c in counts.items() if m >> bit & 1)


def set_figures(counts, bits, rows):
    """Per-set figures from a Counter of masks: answer rate of every row, and the gate's conversion per row pair."""
    n = sum(counts.values())
    rate = {name: 100 * _answered(counts, bit) / n if n else None for name, bit in bits.items()}
    conversion, late = {}, {}
    for raw, gated in rows:
        before = _answered(counts, bits[raw])
        turned = sum(c for m, c in counts.items() if m >> bits[raw] & 1 and not m >> bits[gated] & 1)
        conversion[raw] = 100 * turned / before if before else None
        late[raw] = sum(c for m, c in counts.items() if not m >> bits[raw] & 1 and m >> bits[gated] & 1)
    return {"rate": rate, "conversion": conversion, "late": late}


def _mean(values):
    return None if not values or any(v is None for v in values) else sum(values) / len(values)


def scope_figures(per_set, datasets, rows, trainings):
    """The figures of one scope from per-set figures {kind: {dataset: set_figures}}."""
    def mean_of(kind, part, name):
        return _mean([per_set[kind][d][part][name] for d in datasets])
    out = {"rows": {}, "trainings": {}}
    for raw, gated in rows:
        entry = {f"{part}_{kind}": mean_of(kind, "rate", name) for kind in KINDS for part, name in (("before", raw), ("after", gated))}
        entry.update({f"conversion_{kind}": mean_of(kind, "conversion", raw) for kind in KINDS})
        entry["gap"] = None if None in (entry["conversion_none"], entry["conversion_partial"]) else entry["conversion_none"] - entry["conversion_partial"]
        out["rows"][raw] = entry
    names = dict.fromkeys(n for pair in trainings for n in pair)
    for name in names:
        ratios = []
        for d in datasets:
            none, partial = per_set["none"][d]["rate"][name], per_set["partial"][d]["rate"][name]
            ratios.append(none / partial if partial else None)
        out["trainings"][name] = {"none": mean_of("none", "rate", name), "partial": mean_of("partial", "rate", name), "ratio": _mean(ratios)}
    return out


def _span(values):
    values = sorted(v for v in values if v is not None)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None


def grouping_report(answers, groups, names, rows, trainings, resamples, seed):
    """{"questions", "late", "scopes": {scope: figures with spans}} of one grouping."""
    bits = {name: i for i, name in enumerate(names)}
    packed = {k: {d: masks(answers_of(answers, names, d), names, groups[k][d]) for d in posthoc.DATASETS} for k in KINDS}

    def per_set(draw):
        return {k: {d: set_figures(draw(packed[k][d]), bits, rows) for d in posthoc.DATASETS} for k in KINDS}
    whole = per_set(collections.Counter)
    points = {scope: scope_figures(whole, datasets, rows, trainings) for scope, datasets in SCOPES}
    rng = random.Random(seed)
    seen = {scope: collections.defaultdict(list) for scope, _ in SCOPES}
    for _ in range(resamples):
        drawn = per_set(lambda ms: collections.Counter(rng.choices(ms, k=len(ms))) if ms else collections.Counter())
        for scope, datasets in SCOPES:
            f = scope_figures(drawn, datasets, rows, trainings)
            for raw, _ in rows:
                for key in ("conversion_none", "conversion_partial", "gap"):
                    seen[scope][("rows", raw, key)].append(f["rows"][raw][key])
            for ours, theirs in trainings:
                a, b = f["trainings"][ours]["ratio"], f["trainings"][theirs]["ratio"]
                seen[scope][("difference", ours, theirs)].append(None if None in (a, b) else a - b)
    out = {"questions": {k: {d: len(groups[k][d]) for d in posthoc.DATASETS} for k in KINDS},
           "late": {raw: sum(whole[k][d]["late"][raw] for k in KINDS for d in posthoc.DATASETS) for raw, _ in rows}, "scopes": {}}
    for scope, _ in SCOPES:
        p = points[scope]
        for raw, _ in rows:
            p["rows"][raw]["spans"] = {key: _span(seen[scope][("rows", raw, key)]) for key in ("conversion_none", "conversion_partial", "gap")}
        p["differences"] = []
        for ours, theirs in trainings:
            a, b = p["trainings"][ours]["ratio"], p["trainings"][theirs]["ratio"]
            p["differences"].append({"ours": ours, "theirs": theirs, "point": None if None in (a, b) else a - b,
                                     "span": _span(seen[scope][("difference", ours, theirs)])})
        out["scopes"][scope] = p
    return out


def answers_of(answers, names, dataset):
    return {name: answers[name][dataset] for name in names}


def check_posthoc(out, path, rows):
    """[differences] between the both-grouping no-evidence answer rates over the four sets and posthoc's table."""
    with open(path, encoding="utf-8") as f:
        theirs = json.load(f).get("no_evidence", {})
    mine = out["groupings"]["both"]["scopes"]["四集"]["rows"]
    found = {}
    for raw, gated in rows:
        found[raw], found[gated] = mine[raw]["before_none"], mine[raw]["after_none"]
    return [f"{name}：{value:.2f} 对 posthoc 的 {theirs[name]:.2f}" for name, value in found.items()
            if name in theirs and abs(value - theirs[name]) > CHECK_TOLERANCE], sorted(set(found) & set(theirs))


def _pct(value):
    return "—" if value is None else f"{value:.1f}"


def _with_span(value, span, fmt="{:+.1f}"):
    if value is None:
        return "—"
    return fmt.format(value) + ("" if span is None else " [" + ", ".join(fmt.format(v) for v in span) + "]")


def report_lines(out):
    lines = ["# 闸门对证据缺失的反应（补充项 c；scripts/evaluation/gate_sensitivity.py 生成，不要手改）", "",
             f"重抽样 {out['resamples']} 次，各集内按题、按组重抽，所有行用同一批抽样。只报不判：11-24 用另一种口径粗算时看过点估计。"
             "作答 = 去掉固定写法后不读作拒答（同 posthoc）。“改成拒答的比例”= 原样作答的题里，接闸门后拒答的比例。"
             "Trust-Score 的标记也用 TRUE，闸门的事实关里也有 TRUE，所以哪种分组都不完全独立于闸门。", ""]
    if out["check"]:
        lines += [f"对账：两种都判的没证据题、四集平均的作答率，和 posthoc 报告的表一致（{len(out['check'])} 行）。", ""]
    for grouping, title in GROUPINGS:
        g = out["groupings"][grouping]
        counts = "；".join(f"{d} {g['questions']['none'][d]} / {g['questions']['partial'][d]}" for d in posthoc.DATASETS)
        lines += [f"## 分组：{title}", "", f"题数（没证据 / 部分证据）：{counts}。"]
        late = {raw: n for raw, n in g["late"].items() if n}
        if late:
            lines.append("原样拒答、接闸门后反而作答的题：" + "，".join(f"{raw} {n}" for raw, n in late.items()) + "。")
        lines.append("")
        for scope, p in g["scopes"].items():
            lines += [f"### {scope}", "",
                      "| 行 | 原样作答：没证据 / 部分证据 | 接闸门后作答：没证据 / 部分证据 | 改成拒答的比例：没证据 | 改成拒答的比例：部分证据 | 差（没证据 − 部分证据） |",
                      "|---|---|---|---|---|---|"]
            for raw, e in p["rows"].items():
                s = e["spans"]
                lines.append(f"| {raw} | {_pct(e['before_none'])} / {_pct(e['before_partial'])} | {_pct(e['after_none'])} / {_pct(e['after_partial'])} | "
                             f"{_with_span(e['conversion_none'], s['conversion_none'], '{:.1f}')} | "
                             f"{_with_span(e['conversion_partial'], s['conversion_partial'], '{:.1f}')} | {_with_span(e['gap'], s['gap'])} |")
            lines += ["", "| 训练侧：行 | 原样作答：没证据 | 原样作答：部分证据 | 之比 |", "|---|---|---|---|"]
            for name, t in p["trainings"].items():
                ratio = "—" if t["ratio"] is None else f"{t['ratio']:.2f}"
                lines.append(f"| {name} | {_pct(t['none'])} | {_pct(t['partial'])} | {ratio} |")
            lines += ["", "| 训练侧：比较 | 之比的差 |", "|---|---|"]
            for d in p["differences"]:
                lines.append(f"| {d['ours']} − {d['theirs']} | {_with_span(d['point'], d['span'], '{:+.3f}')} |")
            lines.append("")
    return lines


def report(args, cfg):
    settings, run = cfg["gate_sensitivity"], cfg["posthoc"]["run"]
    rows = [tuple(p) for p in settings["rows"]]
    trainings = [tuple(p) for p in settings["trainings"]]
    names = list(dict.fromkeys([n for pair in rows for n in pair] + [n for pair in trainings for n in pair]))
    refusal = posthoc.refusal_reader(cfg)
    answers, problems = {}, []
    for name in names:
        answers[name] = {}
        for dataset in posthoc.DATASETS:
            found = row_answers(args.trust, name, run, dataset, refusal)
            if found is None:
                problems.append(f"{name}/{dataset} 还没打分")
            answers[name][dataset] = found or {}
    if problems:
        print("不能出表：" + "；".join(problems), file=sys.stderr)
        return 1
    records = {}
    for folder in args.eval_labels:
        records.update(read_records(os.path.join(folder, "labels.jsonl")))
    groups, dropped = groupings(records), {}
    for grouping, _ in GROUPINGS:
        for kind in KINDS:
            for dataset in posthoc.DATASETS:
                ids = groups[grouping][kind][dataset]
                kept = [q for q in ids if all(q in answers[n][dataset] for n in names)]
                if len(kept) < len(ids):
                    dropped[f"{grouping}/{kind}/{dataset}"] = len(ids) - len(kept)
                groups[grouping][kind][dataset] = kept
    out = {"resamples": args.resamples, "dropped": dropped, "check": [], "groupings": {}}
    for grouping, _ in GROUPINGS:
        out["groupings"][grouping] = grouping_report(answers, groups[grouping], names, rows, trainings, args.resamples,
                                                     f"{cfg['posthoc']['seed']}/{grouping}")
    if args.posthoc_report:
        if not os.path.exists(args.posthoc_report):
            print(f"没有 posthoc 的报告 {args.posthoc_report}，不能对账。", file=sys.stderr)
            return 1
        differences, compared = check_posthoc(out, args.posthoc_report, rows)
        if differences:
            print("和 posthoc 报告的没证据题作答率对不上，停下：" + "；".join(differences), file=sys.stderr)
            return 1
        out["check"] = compared
    lines = report_lines(out)
    if dropped:
        lines.insert(2, "有的行缺题，只用所有行都有的题：" + "，".join(f"{k} 少 {n}" for k, n in dropped.items()) + "。")
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored; the first that has a file wins")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--posthoc-report", default=None, help="posthoc's report.json, to check the no-evidence answer rates against")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
