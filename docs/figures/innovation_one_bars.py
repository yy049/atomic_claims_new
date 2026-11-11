"""Draft bar charts of the comparisons behind innovation one, in the style of the user's figure
docs/draws/Materials/陈述级闸门在不同生成模型上降低无据内容.png (horizontal grouped bars, values at the bar ends,
legend on top, a note below). Every number is read from a report, none is typed here.

    python3 docs/figures/innovation_one_bars.py --font-dir <folder with Noto Sans CJK SC>   # -> docs/draws/创新点一对比/

  a  comparison ④: the gate after each generator, MiniCheck's unsupported rate (unmarked sentences), after - before
  b  comparison ④: answer completeness, after - before (the cost the paper's sentence names)
  c  per-sentence against whole-question decisions on the prose sets: answer completeness, ours - theirs, with
     the whole-question threshold set at ours' MiniCheck unsupported rate (E24, E28, comparison ②)
  d  the same on QAMPARI

Error bars are the reports' 95% intervals (questions resampled, posthoc.resamples draws). Each figure is an SVG
drawn in the shapes docs/figures/svg_render.py understands, then a PNG at 3x (the template's 4170 px width) and
a PDF. The font is Noto Sans CJK SC (the template's); --font-dir points fontconfig at a folder holding it when it
is not installed. The figures are drafts and go to docs/draws/ (not in git) until the user picks them.
"""
import argparse
import json
import math
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import svg_render  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
POSTHOC = "outputs_stage3/thinkcite_1108/outputs_posthoc/report.json"
WHOLE = "outputs_stage3/filter_bd_1111/outputs_whole_question_true/report.json"
OUT_DIR = "docs/draws/创新点一对比"
FONT = "Noto Sans CJK SC"

INK, MUTED, GRID, WHITE = "#1B2638", "#5F6B7A", "#D9E0E8", "#FFFFFF"
NAVY, ORANGE, GREEN = "#1F4E79", "#D97730", "#2A7F62"          # the template's three colours
GENERATORS = (("prompt-base", "prompt-base"), ("prompt-qwen", "prompt-qwen"), ("trustalign", "Trust-Align"),
              ("selfrag", "Self-RAG"), ("thinkcite", "Think&Cite"))
METHODS = (("sc", "Sufficient Context"), ("ptrue", "只用 P(True)"), ("sufficiency", "只用够不够"), ("oracle", "整题上界（参照）"))
SCOPES = (("长答案三集", "长答案三集"), ("QAMPARI", "QAMPARI"))

W = 1390                     # canvas width; the PNG is 3x
LEFT_PAD, RIGHT = 14, 1376   # category labels end LEFT_PAD before the axis; the plot ends at RIGHT
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, VALUE_SIZE, LEGEND_SIZE, NOTE_SIZE = 28, 24, 22, 19, 21, 19


# ------------------------------------------------------------------ the numbers

def _load(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return json.load(f)


def _cell(entry):
    """(point, low, high) of a difference_spans entry."""
    return entry["point"], entry["span"][0], entry["span"][1]


def comparison_four(report, key):
    """{scope: {generator: (point, low, high)}} of comparison ④ (X+gated - X) for one measure."""
    out = {}
    for scope, _ in SCOPES:
        out[scope] = {c["opponent"]: _cell(c["spans"]["minicheck"][0][key])
                      for c in report["scopes"][scope]["comparisons"] if c["kind"] == "④"}
    return out


def per_sentence(report, scope):
    """{(tag, start): {method: (point, low, high)}}: answer completeness, the per-sentence decision (tag gate or
    filter) minus the whole-question method, thresholds by MiniCheck."""
    rows = report["scopes"][scope]["rows"]
    out = {}
    for start, _ in report["trainings"]:
        for tag in ("gate", "filter"):
            out[tag, start] = {m: _cell(rows[f"{start}+{m}-minicheck@{tag}"]["difference"]["coverage"]) for m, _ in METHODS}
    return out


def panels():
    four = _load(POSTHOC)
    risk, completeness = comparison_four(four, "risk_minicheck"), comparison_four(four, "coverage")
    groups = [name for _, name in GENERATORS]
    scope_series = lambda found: [{"name": SCOPES[0][1], "color": NAVY, "values": [found[SCOPES[0][0]][g] for g, _ in GENERATORS]},  # noqa: E731
                                  {"name": SCOPES[1][1], "color": GREEN, "values": [found[SCOPES[1][0]][g] for g, _ in GENERATORS]}]
    out = [
        {"key": "a", "title": "（a）陈述级闸门在不同生成模型上降低无据内容", "groups": groups, "series": scope_series(risk),
         "xlabel": "无据率变化（百分点；闸门后 − 原始回答）",
         "note": "负值表示更优。判官为 MiniCheck，无据率只算不带标记的句子；误差线为按题重抽样 1000 次的 95% 区间。"
                 "prompt-qwen 是 Qwen2.5-32B 加提示。"},
        {"key": "b", "title": "（b）接入闸门对回答完整度的影响", "groups": groups, "series": scope_series(completeness),
         "xlabel": "回答完整度变化（百分点；闸门后 − 原始回答）",
         "note": "正值表示更优。回答完整度是部分证据题上 Trust-Score 的每题正确性（拒答记 0）；误差线同（a）。"}]
    whole = _load(WHOLE)
    starts = [start for start, _ in whole["trainings"]]
    notes = {"长答案三集": "正值表示逐句决定更优。整题做法的阈值定在逐句决定的 MiniCheck 无据率上；只用够不够只有一个工作点，"
                       "到不了这个无据率（高 4–6 点）。整题上界用了评测的标签，只作参照。误差线为 95% 区间。",
             "QAMPARI": "正值表示逐句决定更优。阈值的定法同（c）；只用够不够只有一个工作点，它的无据率不低于逐句决定。"
                        "整题上界用了评测的标签，只作参照。误差线为 95% 区间。"}
    for key, (scope, scope_name) in zip("cd", SCOPES):
        found = per_sentence(whole, scope)
        series = []
        for tag, name, color in (("gate", "闸门", NAVY), ("filter", "TRUE 逐句过滤", ORANGE)):
            for n, start in enumerate(starts):
                series.append({"name": f"{name} · {'第一次' if n == 0 else '第二次'}训练", "color": color, "hatch": n == 1,
                               "values": [found[tag, start][m] for m, _ in METHODS]})
        out.append({"key": key, "title": f"（{key}）逐句决定对整题决定：{scope_name}", "groups": [name for _, name in METHODS],
                    "series": series, "xlabel": "回答完整度差（百分点；逐句决定 − 整题决定）", "note": notes[scope]})
    return out


# ------------------------------------------------------------------ drawing

def _esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _text(x, y, text, size, fill=INK, anchor="start", weight="400"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" dominant-baseline="central">{_esc(text)}</text>')


def _hatch(x, y, w, h, step=7.0):
    """White diagonal lines ("/") inside a rectangle, clipped to it."""
    lines, c = [], x + y + step / 2
    while c < x + w + y + h:
        x0, x1 = max(x, c - (y + h)), min(x + w, c - y)
        if x1 > x0:
            lines.append(f'<line x1="{x0:.2f}" y1="{c - x0:.2f}" x2="{x1:.2f}" y2="{c - x1:.2f}" stroke="{WHITE}" stroke-width="1.6"/>')
        c += step
    return lines


def _nice_step(span):
    for step in (1, 2, 5, 10, 20, 50):
        if span / step <= 9:
            return step
    return 100


_TOKEN = re.compile(r"[A-Za-z0-9.%+\-–&()]+|.")
_NO_START = "。，；：、）"


def _wrap(text, size, width):
    """Lines of at most `width` px, broken between Chinese characters or before a run of Latin letters and
    digits, never inside such a run nor before closing punctuation."""
    lines, line = [], ""
    for token in _TOKEN.findall(text):
        if line and token not in _NO_START and svg_render.text_width(line + token, size) > width:
            lines.append(line.rstrip())
            line = token.lstrip()
        else:
            line += token
    return lines + [line] if line else lines


def _value(v):
    return f"{v:+.1f}" if v > 0 else f"{v:.1f}"


def draw(panel):
    """The SVG of one panel."""
    series, groups = panel["series"], panel["groups"]
    n = len(series)
    bar = 22.0 if n <= 3 else 19.0
    gap = 1.6
    pitch = n * bar + (n - 1) * gap + (37 if n <= 3 else 30)
    left = max(svg_render.text_width(g, LABEL_SIZE) for g in groups) + LEFT_PAD + 26
    top = 141
    bottom = top + pitch * len(groups)
    # the domain: the bars, their intervals and room for the value labels outside them
    points = [v for s in series for v in s["values"]]
    low, high = min(0.0, min(p[1] for p in points)), max(0.0, max(p[2] for p in points))
    scale = (RIGHT - left) / ((high - low) * 1.25 or 1)
    for _ in range(3):
        need_low, need_high = low, high
        for p, lo, hi in points:
            room = (svg_render.text_width(_value(p), VALUE_SIZE, 700) + 14) / scale
            if p < 0:
                need_low = min(need_low, lo - room)
            else:
                need_high = max(need_high, hi + room)
        step = _nice_step(need_high - need_low)
        x_min = step * math.floor(need_low / step) if need_low < 0 else 0.0
        x_max = step * math.ceil(need_high / step) if need_high > 0 else 0.0
        x_min = min(x_min, need_low - 0.02 * (need_high - need_low)) if need_low < 0 else x_min
        x_max = max(x_max, need_high + 0.02 * (need_high - need_low)) if need_high > 0 else x_max
        scale = (RIGHT - left) / (x_max - x_min)
    X = lambda v: left + (v - x_min) * scale   # noqa: E731
    note_lines = _wrap(panel["note"], NOTE_SIZE, W - left - 20)
    height = bottom + 112 + 28 * len(note_lines)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height:.0f}" viewBox="0 0 {W} {height:.0f}">',
           f'<rect x="0" y="0" width="{W}" height="{height:.0f}" fill="{WHITE}"/>']
    # legend, centred on top
    items = [(s, svg_render.text_width(s["name"], LEGEND_SIZE)) for s in series]
    total = sum(28 + 10 + w for _, w in items) + 34 * (len(items) - 1)
    x = (W - total) / 2
    for s, w in items:
        out.append(f'<rect x="{x:.1f}" y="17.5" width="28" height="13" fill="{s["color"]}"/>')
        if s.get("hatch"):
            out += _hatch(x, 17.5, 28, 13, 6)
        out.append(_text(x + 38, 24, s["name"], LEGEND_SIZE))
        x += 28 + 10 + w + 34
    out.append(_text(left + 20, 104, panel["title"], TITLE_SIZE, weight="bold"))
    # grid, axes
    for i in range(len(groups)):
        cy = top + pitch * (i + 0.5)
        out.append(f'<line x1="{left:.1f}" y1="{cy:.1f}" x2="{RIGHT:.1f}" y2="{cy:.1f}" stroke="{GRID}" stroke-width="1.2"/>')
    step = _nice_step(x_max - x_min)
    tick = step * math.ceil(x_min / step)
    while tick <= x_max + 1e-9:
        tx = X(tick)
        out.append(f'<line x1="{tx:.1f}" y1="{bottom:.1f}" x2="{tx:.1f}" y2="{bottom + 7:.1f}" stroke="{INK}" stroke-width="1.4"/>')
        out.append(_text(tx, bottom + 30, f"{tick:g}", TICK_SIZE, anchor="middle"))
        tick += step
    # bars
    for i, label in enumerate(groups):
        cy = top + pitch * (i + 0.5)
        out.append(f'<line x1="{left - 7:.1f}" y1="{cy:.1f}" x2="{left:.1f}" y2="{cy:.1f}" stroke="{INK}" stroke-width="1.4"/>')
        out.append(_text(left - LEFT_PAD, cy, label, LABEL_SIZE, anchor="end"))
        block = n * bar + (n - 1) * gap
        for k, s in enumerate(series):
            p, lo, hi = s["values"][i]
            y = cy - block / 2 + k * (bar + gap)
            x0, x1 = sorted((X(0), X(p)))
            out.append(f'<rect x="{x0:.2f}" y="{y:.2f}" width="{max(x1 - x0, 0.6):.2f}" height="{bar:.2f}" fill="{s["color"]}"/>')
            if s.get("hatch"):
                out += _hatch(x0, y, x1 - x0, bar)
            my = y + bar / 2
            out.append(f'<line x1="{X(lo):.2f}" y1="{my:.2f}" x2="{X(hi):.2f}" y2="{my:.2f}" stroke="{INK}" stroke-width="1.3"/>')
            for end in (lo, hi):
                out.append(f'<line x1="{X(end):.2f}" y1="{my - 5:.2f}" x2="{X(end):.2f}" y2="{my + 5:.2f}" stroke="{INK}" stroke-width="1.3"/>')
            if p < 0:
                out.append(_text(X(min(p, lo)) - 7, my, _value(p), VALUE_SIZE, anchor="end", weight="bold"))
            else:
                out.append(_text(X(max(p, hi)) + 7, my, _value(p), VALUE_SIZE, weight="bold"))
    out.append(f'<line x1="{X(0):.1f}" y1="{top:.1f}" x2="{X(0):.1f}" y2="{bottom:.1f}" stroke="{INK}" stroke-width="1.6"/>')
    out.append(f'<line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}" y2="{bottom:.1f}" stroke="{INK}" stroke-width="1.6"/>')
    out.append(f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{RIGHT:.1f}" y2="{bottom:.1f}" stroke="{INK}" stroke-width="1.6"/>')
    out.append(_text((left + RIGHT) / 2, bottom + 70, panel["xlabel"], LABEL_SIZE, anchor="middle"))
    for k, line in enumerate(note_lines):
        out.append(_text(left - 20, bottom + 116 + 28 * k, line, NOTE_SIZE, fill=MUTED))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def overlaps(boxes):
    """Pairs of texts whose boxes overlap."""
    found = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a["x0"] < b["x1"] and b["x0"] < a["x1"] and a["y0"] < b["y1"] and b["y0"] < a["y1"]:
                found.append((a["text"], b["text"]))
    return found


def use_fonts(font_dir):
    """Point fontconfig at a folder of fonts (before pango is first loaded)."""
    conf = os.path.join(tempfile.mkdtemp(prefix="fonts-"), "fonts.conf")
    with open(conf, "w", encoding="utf-8") as f:
        f.write(f'<?xml version="1.0"?>\n<fontconfig>\n  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n'
                f'  <dir>{os.path.abspath(font_dir)}</dir>\n  <cachedir>{os.path.dirname(conf)}</cachedir>\n</fontconfig>\n')
    os.environ["FONTCONFIG_FILE"] = conf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="a folder holding Noto Sans CJK SC, when it is not installed")
    parser.add_argument("--out", default=os.path.join(ROOT, OUT_DIR))
    parser.add_argument("--only", nargs="*", help="these panels only (a b c d)")
    args = parser.parse_args(argv)
    if args.font_dir:
        use_fonts(args.font_dir)
    svg_render.FONT = FONT
    os.makedirs(args.out, exist_ok=True)
    for panel in panels():
        if args.only and panel["key"] not in args.only:
            continue
        base = os.path.join(args.out, f"{panel['key']}_{panel['title'].split('）', 1)[1].replace('：', '_')}")
        with open(base + ".svg", "w", encoding="utf-8") as f:
            f.write(draw(panel))
        boxes = svg_render.render(base + ".svg", base + ".png", scale=3)
        svg_render.render(base + ".svg", base + ".pdf")
        clash = overlaps(boxes)
        print(f"{os.path.basename(base)}：{len(boxes)} 段文字" + (f"，重叠 {clash}" if clash else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
