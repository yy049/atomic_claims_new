"""The introduction's figure (draft): per-claim against whole-question decisions, panels (c) and (d) of
innovation_one_bars.py side by side on one shared axis, in English for the paper and in Chinese for the draft.

    python3 docs/figures/intro_per_claim.py --font-dir <folder with Noto Sans CJK SC>   # -> docs/draws/创新点一对比/

For each set of questions (the prose sets together, QAMPARI), each whole-question method is set at the
unsupported rate (MiniCheck) of a per-claim decision, and the bar is the per-claim decision's answer completeness
minus the method's: the full gate and the support-only TRUE filter, each in both training runs (the second
hatched), with the reports' 95% intervals. The numbers come from the same report as panels (c) and (d)
(innovation_one_bars.WHOLE); nothing is typed here. The note that the image of (c) and (d) carries goes to the
caption instead, so the image holds only the plot. The figure is a draft in docs/draws/ (not in git) until the
user picks it.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import innovation_one_bars as bars  # noqa: E402
import svg_render  # noqa: E402

TEXT = {
    "en": {"groups": {"sc": "Sufficient Context", "ptrue": "P(True) only", "sufficiency": "Sufficiency only",
                      "oracle": "Oracle (reference)"},
           "panels": {"长答案三集": "(a) Long-form answers", "QAMPARI": "(b) QAMPARI"},
           "series": {"gate": "Full gate", "filter": "TRUE filter"}, "runs": ("run 1", "run 2"),
           "xlabel": "Answer completeness, per-claim minus whole-question (points)",
           "file": "intro_per_claim_vs_whole_question_en"},
    "zh": {"groups": {"sc": "Sufficient Context", "ptrue": "只用 P(True)", "sufficiency": "只用够不够", "oracle": "整题上界（参照）"},
           "panels": {"长答案三集": "（a）长答案三集", "QAMPARI": "（b）QAMPARI"},
           "series": {"gate": "闸门", "filter": "TRUE 逐句过滤"}, "runs": ("第一次训练", "第二次训练"),
           "xlabel": "回答完整度差（百分点；逐句决定 − 整题决定）",
           "file": "intro_逐句决策对整题决策_zh"},
}
W = 1400
LABEL, TICK, VALUE, LEGEND, PANEL = 21, 19, 15.5, 19, 22
BAR, GAP, ROW_PAD = 15.0, 1.4, 24.0
PANEL_GAP = 46


def data():
    """([groups], [series], {scope: {(tag, start): {method: (point, low, high)}}})."""
    whole = bars._load(bars.WHOLE)
    starts = [start for start, _ in whole["trainings"]]
    series = [(tag, start, n) for tag in ("gate", "filter") for n, start in enumerate(starts)]
    return [m for m, _ in bars.METHODS], series, {scope: bars.per_sentence(whole, scope) for scope, _ in bars.SCOPES}


def value(v):
    """A bar's label, with a true minus sign."""
    return f"+{v:.1f}" if v > 0 else f"{v:.1f}".replace("-", "\u2212")


def domain(points, scale, step):
    """(x_min, x_max) on multiples of `step` holding every bar, interval and value label at `scale` px a point."""
    low, high = min(0.0, min(p[1] for p in points)), max(0.0, max(p[2] for p in points))
    for p, lo, hi in points:
        room = (svg_render.text_width(value(p), VALUE, 700) + 10) / scale
        if p < 0:
            low = min(low, lo - room)
        else:
            high = max(high, hi + room)
    return step * math.floor(low / step), step * math.ceil(high / step)


def domains(by_panel, width):
    """{panel: (x_min, x_max)} and the px a point: the panels share one scale, each spans only its own range."""
    scale = width / sum(max(p[2] for p in pts) - min(0.0, min(p[1] for p in pts)) for pts in by_panel.values()) / 1.3
    for _ in range(5):
        step = bars._nice_step(max(hi for pts in by_panel.values() for _, _, hi in pts) - min(lo for pts in by_panel.values() for _, lo, _ in pts))
        found = {k: domain(pts, scale, step) for k, pts in by_panel.items()}
        scale = width / sum(b - a for a, b in found.values())
    return found, scale, step


def draw(lang):
    t = TEXT[lang]
    groups, series, found = data()
    colors = {"gate": bars.NAVY, "filter": bars.ORANGE}
    labels = [t["groups"][g] for g in groups]
    left = max(svg_render.text_width(label, LABEL) for label in labels) + 30
    right = W - 14
    by_panel = {scope: [found[scope][tag, start][g] for tag, start, _ in series for g in groups] for scope in found}
    ranges, scale, step = domains(by_panel, right - left - PANEL_GAP)
    n = len(series)
    block = n * BAR + (n - 1) * GAP
    pitch = block + ROW_PAD
    top = 104
    bottom = top + pitch * len(groups)
    height = bottom + 92
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height:.0f}" viewBox="0 0 {W} {height:.0f}">',
           f'<rect x="0" y="0" width="{W}" height="{height:.0f}" fill="{bars.WHITE}"/>']
    # legend
    names = [f"{t['series'][tag]} · {t['runs'][k]}" for tag, _, k in series]
    widths = [svg_render.text_width(name, LEGEND) for name in names]
    x = (W - (sum(26 + 9 + w for w in widths) + 30 * (n - 1))) / 2
    for (tag, _, k), name, w in zip(series, names, widths):
        out.append(f'<rect x="{x:.1f}" y="15" width="26" height="12" fill="{colors[tag]}"/>')
        if k:
            out += bars._hatch(x, 15, 26, 12, 6)
        out.append(bars._text(x + 35, 21, name, LEGEND))
        x += 26 + 9 + w + 30
    # category labels, shared by both panels
    for i, label in enumerate(labels):
        out.append(bars._text(left - 16, top + pitch * (i + 0.5), label, LABEL, anchor="end"))
    x0 = left
    for scope, _ in bars.SCOPES:
        x_min, x_max = ranges[scope]
        width = (x_max - x_min) * scale
        X = lambda v, x0=x0, x_min=x_min: x0 + (v - x_min) * scale   # noqa: E731
        out.append(bars._text(x0, 70, t["panels"][scope], PANEL, weight="bold"))
        for i in range(len(groups)):
            cy = top + pitch * (i + 0.5)
            out.append(f'<line x1="{x0:.1f}" y1="{cy:.1f}" x2="{x0 + width:.1f}" y2="{cy:.1f}" stroke="{bars.GRID}" stroke-width="1.1"/>')
        # the oracle is a reference, not a method one could run: a dashed line sets it apart
        sep = top + pitch * (len(groups) - 1)
        out.append(f'<line x1="{x0:.1f}" y1="{sep:.1f}" x2="{x0 + width:.1f}" y2="{sep:.1f}" stroke="{bars.MUTED}" '
                   f'stroke-width="1.1" stroke-dasharray="5,4"/>')
        tick = x_min
        while tick <= x_max + 1e-9:
            out.append(f'<line x1="{X(tick):.1f}" y1="{bottom:.1f}" x2="{X(tick):.1f}" y2="{bottom + 6:.1f}" stroke="{bars.INK}" stroke-width="1.3"/>')
            out.append(bars._text(X(tick), bottom + 25, f"{tick:g}".replace("-", "\u2212"), TICK, anchor="middle"))
            tick += step
        for i, g in enumerate(groups):
            cy = top + pitch * (i + 0.5)
            for k, (tag, start, run) in enumerate(series):
                v, lo, hi = found[scope][tag, start][g]
                y = cy - block / 2 + k * (BAR + GAP)
                a, b = sorted((X(0), X(v)))
                out.append(f'<rect x="{a:.2f}" y="{y:.2f}" width="{max(b - a, 0.6):.2f}" height="{BAR:.2f}" fill="{colors[tag]}"/>')
                if run:
                    out += bars._hatch(a, y, b - a, BAR, 6.0)
                my = y + BAR / 2
                out.append(f'<line x1="{X(lo):.2f}" y1="{my:.2f}" x2="{X(hi):.2f}" y2="{my:.2f}" stroke="{bars.INK}" stroke-width="1.1"/>')
                for end in (lo, hi):
                    out.append(f'<line x1="{X(end):.2f}" y1="{my - 4:.2f}" x2="{X(end):.2f}" y2="{my + 4:.2f}" stroke="{bars.INK}" stroke-width="1.1"/>')
                if v < 0:
                    out.append(bars._text(X(min(v, lo)) - 5, my, value(v), VALUE, anchor="end", weight="bold"))
                else:
                    out.append(bars._text(X(max(v, hi)) + 5, my, value(v), VALUE, weight="bold"))
        out.append(f'<line x1="{X(0):.1f}" y1="{top:.1f}" x2="{X(0):.1f}" y2="{bottom:.1f}" stroke="{bars.INK}" stroke-width="1.5"/>')
        out.append(f'<line x1="{x0:.1f}" y1="{bottom:.1f}" x2="{x0 + width:.1f}" y2="{bottom:.1f}" stroke="{bars.INK}" stroke-width="1.5"/>')
        x0 += width + PANEL_GAP
    out.append(bars._text((left + right) / 2, bottom + 66, t["xlabel"], LABEL, anchor="middle"))
    out.append("</svg>")
    return "\n".join(out) + "\n", t["file"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="a folder holding Noto Sans CJK SC, when it is not installed")
    parser.add_argument("--out", default=os.path.join(bars.ROOT, bars.OUT_DIR))
    parser.add_argument("--lang", nargs="*", choices=sorted(TEXT), default=sorted(TEXT))
    args = parser.parse_args(argv)
    if args.font_dir:
        bars.use_fonts(args.font_dir)
    svg_render.FONT = bars.FONT
    os.makedirs(args.out, exist_ok=True)
    for lang in args.lang:
        svg, name = draw(lang)
        base = os.path.join(args.out, name)
        with open(base + ".svg", "w", encoding="utf-8") as f:
            f.write(svg)
        boxes = svg_render.render(base + ".svg", base + ".png", scale=3)
        svg_render.render(base + ".svg", base + ".pdf")
        clash = bars.overlaps(boxes)
        print(f"{name}：{len(boxes)} 段文字" + (f"，重叠 {clash}" if clash else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
