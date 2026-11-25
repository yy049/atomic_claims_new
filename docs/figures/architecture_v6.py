"""The method figure, v6 (11-25): one set of shared judgments, used along two paths.

    python3 docs/figures/architecture_v6.py --font-dir <folder with Noto Sans CJK SC> [--out-dir DIR] [--png-dir DIR] [--force]

Writes <out-dir>/architecture_v6_zh.svg / .drawio and architecture_v6_en.svg / .drawio (default out-dir: the draft
folder docs/draws/架构图v6/, not in git); refuses to overwrite them without --force. The .svg has its text drawn as
glyph outlines (svg_render.render), the .drawio holds the same shapes as draw.io cells.

Layout A of the 11-25 discussion (user's decision): the shared core on the left (1 decomposition, 2 the three gates
and their five labels), the verification at inference above on the right (3), the offline targets (4) and the
training (5) below it; the numbers are the subsections of the method section. Decided with it: the labels are named
as in the text; the stability gate keeps its name and is drawn as "same verdict when the judge or the threshold
changes"; the support-only filter is TRUE at 0.50 and only asserts or omits; no gap statement at inference, and on
the training side only a small note; DPO dashed.

Revised after the user's review of the first draft (11-25):
- the generators are a row of small icons with short names, not a sentence;
- the training column sits right under the generator and reads upwards (SFT, sampling, the same gates, DPO), so a
  short dashed line takes pi_DPO into the generator's "ours" icon: the main system;
- the offline targets read downwards beside it, and the two columns are joined where they interact (y* is the SFT
  target and the chosen side of every preference pair; the post-write check and the pair selection use gate 2);
- indices are subscripts: a1 is a with a subscript 1, and so on.
"""
import argparse
import contextlib
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import architecture  # noqa: E402
import svg_render  # noqa: E402
from architecture import Fig, width  # noqa: E402
from architecture_v4 import (ASSERT, ASSERT_BG, CONTRA, CONTRA_BG, FAINT, HEDGE, HEDGE_BG, INK, JUDGE, JUDGE_BG,  # noqa: E402
                             LINE, MID, MODEL, MODEL_BG, OMIT, PANEL, SOFT, WHITE)

VERSION = "v6"
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DRAFTS = os.path.join(ROOT, "docs", "draws", "架构图v6")
FONT = "Noto Sans CJK SC"
W, H = 1200, 676
H1, H2, BODY, SUB = 21, 18, 17, 14          # panel titles, box titles, every other text, subscripts only

TEXT = {
    "zh": {
        "core": "共享判定", "core_sub": "Qwen2.5-32B、TRUE、DeBERTa-v3",
        "split": "拆分", "aspects": "问点（只由 q 得出）", "answer": ("离线：标准答案、正例", "推理：模型输出"), "claims": "原子陈述",
        "gates": "三关判定", "gates_sub": "逐篇对照",
        "evidence": "事实关", "marks": ("支持", "不明确", "矛盾"),
        "align": "回答关", "align_sub": "命中哪个问点",
        "stable_gate": "稳定关", "stable_sub": ("换判官、挪阈值，支持不变",),
        "labels": {"1": "稳定", "4": "不稳定", "2": "不切题", "3": "矛盾", "NE": "证据不足"},
        "maps": (("稳定 → 断言", ASSERT, ASSERT_BG), ("不稳定 → 存疑", HEDGE, HEDGE_BG), ("其余 → 舍弃", OMIT, WHITE)),
        "infer": "推理核验", "infer_sub": "接在任意生成模型之后；不用标准答案，不写缺答句",
        "gen": "任意生成模型",
        "generators": (("chat", "提示 LLM"), ("shield", "Trust-Align"), ("loop", "Self-RAG"), ("tree", "Think&Cite"), ("net", "我们的模型")),
        "verify": "逐陈述核验", "full": "完整闸门", "full_sub": "调用",
        "filter": "轻量过滤", "filter_sub": "TRUE ≥ 0.50，只断言或舍弃",
        "actions": (("断言 [i]", ASSERT, ASSERT_BG, None), ("存疑 (uncertain)", HEDGE, HEDGE_BG, None),
                    ("改写：只留有据陈述", ASSERT, WHITE, None), ("舍弃", OMIT, WHITE, None),
                    ("全部舍弃 → 整题拒答", SOFT, WHITE, "5 4")),
        "main": ("主系统：", "π", "DPO", " 接完整闸门"),
        "targets": "离线目标", "train": "训练",
        "pool": "事实池", "pool_sub": "稳定、不稳定的陈述",
        "compose": "成文", "compose_sub": "只看事实，引用由事实关选",
        "check": "写后核对", "check_sub": "退回、补引、降档",
        "target_note": "部分回答另附缺答句",
        "sft_sub": "(q, D) → y*", "sample": "采样 k = 4",
        "judge": "同一套判定", "judge_sub": "选出 y⁻，组成 y* ≻ y⁻",
        "as_target": "目标", "as_chosen": "正例",
    },
    "en": {
        "core": "Shared judgments", "core_sub": "Qwen2.5, TRUE, DeBERTa",
        "split": "Decomposition", "aspects": "aspects (from q alone)", "answer": ("offline: gold, positive", "inference: output"),
        "claims": "atomic claims",
        "gates": "Three gates", "gates_sub": "per document",
        "evidence": "Evidence support", "marks": ("support", "unclear", "contra."),
        "align": "Alignment", "align_sub": "which aspect",
        "stable_gate": "Stability", "stable_sub": ("same verdict across", "judges and thresholds"),
        "labels": {"1": "stable", "4": "unstable", "2": "off-aspect", "3": "contradicted", "NE": "insufficient"},
        "maps": (("stable → assert", ASSERT, ASSERT_BG), ("unstable → hedge", HEDGE, HEDGE_BG), ("rest → omit", OMIT, WHITE)),
        "infer": "Verification at inference", "infer_sub": "no reference answers, no gap statements",
        "gen": "Any generator",
        "generators": (("chat", "prompted LLM"), ("shield", "Trust-Align"), ("loop", "Self-RAG"), ("tree", "Think&Cite"), ("net", "ours")),
        "verify": "Per-claim verification", "full": "Full gate", "full_sub": "uses",
        "filter": "Support-only filter", "filter_sub": "TRUE ≥ 0.50; assert or omit",
        "actions": (("assert [i]", ASSERT, ASSERT_BG, None), ("hedge (uncertain)", HEDGE, HEDGE_BG, None),
                    ("rewrite: keep supported", ASSERT, WHITE, None), ("omit", OMIT, WHITE, None),
                    ("all omitted → refusal", SOFT, WHITE, "5 4")),
        "main": ("main system:", "π", "DPO", " + full gate"),
        "targets": "Offline targets", "train": "Training",
        "pool": "Fact pool", "pool_sub": "stable and unstable claims",
        "compose": "Compose", "compose_sub": "facts only; gate picks citations",
        "check": "Post-write check", "check_sub": "revert, re-cite, downgrade",
        "target_note": "gap statements if partial",
        "sft_sub": "(q, D) → y*", "sample": "sample k = 4",
        "judge": "Same gates", "judge_sub": "select y⁻: y* ≻ y⁻",
        "as_target": "target", "as_chosen": "chosen",
    },
}

LABEL_STYLE = {"1": (ASSERT, ASSERT_BG), "4": (HEDGE, HEDGE_BG), "2": (OMIT, WHITE), "3": (OMIT, WHITE), "NE": (OMIT, WHITE)}
EXAMPLE = (("1", "1"), ("2", "4"), ("3", "3"), ("4", "2"), ("5", "NE"))   # claim index, label: the record of v5
GRID = {(0, 3): "+", (1, 1): "?", (2, 0): "−", (3, 4): "+"}                # claim, document -> mark


# ---------------------------------------------------------------- helpers

def sym(letter, index, size=BODY, weight=400):
    """Runs of a symbol with a subscript index, e.g. c with 1 below."""
    return [(letter, size, weight, 0), (str(index), SUB, weight, 5)]


def badge(f, x, y, number, size=26):
    """A black square with a step number: the subsection of the method section."""
    return f.rect(x, y, size, size, 6, INK, INK, 1, label=(str(number), BODY, 700, WHITE))


def heading(f, x, y, number, icon, title, sub=None):
    """Badge, icon and title of a panel or card whose top-left corner is (x, y); sub: a string or runs."""
    size = H1 if number in (3, 4, 5) else H2 + 1
    badge(f, x, y, number)
    f.icon(icon, x + 32, y - 2, 30, MID, FAINT)
    f.text(x + 68, y + 13, title, size, 700, INK, "start")
    if sub:
        f.text(x + 68 + width(title, size, 700) + 14, y + 13, sub, BODY, 400, SOFT, "start")


def pill(f, x, y, text, color, fill, h=30, weight=400, dash=None, pad=10):
    w = width(text, BODY, weight) + 2 * pad
    return f.rect(x, y, w, h, h / 2, fill, color, 1.4, dash=dash, label=(text, BODY, weight, color)), w


def pill_rows(f, x, y, max_w, items, h=30, gap=8, row_gap=8):
    """Pills [(text, color, fill, dash)] in rows that fit max_w, from (x, y); returns the bottom."""
    cx, cy = x, y
    for text, color, fill, dash in items:
        w = width(text, BODY) + 20
        if cx > x and cx + w > x + max_w:
            cx, cy = x, cy + h + row_gap
        pill(f, cx, cy, text, color, fill, h, dash=dash)
        cx += w + gap
    return cy + h


def model_text(f, x, y, name, sub, size=19, color=MODEL, anchor="start"):
    f.text(x, y, [(name, size, 700, 0), (sub, SUB, 400, 5)], size, 700, color, anchor)


def generator_icon(f, kind, x, y, s, color):
    """A small pictogram in an s x s square at (x, y): the icons of the shared set, or a shield (an aligned model),
    a loop (a model that critiques its own output) and a tree (a search over reasoning steps)."""
    if kind in ("chat", "net"):
        f.icon(kind, x, y, s, color, WHITE)
        return
    if kind == "shield":
        pts = [(0.5, 0.06), (0.9, 0.2), (0.84, 0.58), (0.5, 0.94), (0.16, 0.58), (0.1, 0.2), (0.5, 0.06)]
        f.path([(x + s * a, y + s * b) for a, b in pts], color, 1.8, arrow=False)
        f.path([(x + s * a, y + s * b) for a, b in ((0.3, 0.5), (0.45, 0.65), (0.72, 0.36))], color, 2.0, arrow=False)
    elif kind == "loop":
        f.ellipse(x + s / 2, y + s / 2, s * 0.32, "none", color, 1.8)
        f.path([(x + s * 0.92, y + s * 0.36), (x + s * 0.82, y + s * 0.52)], color, 1.8)
        f.ellipse(x + s / 2, y + s / 2, s * 0.08, color, color, 1)
    elif kind == "tree":
        root, kids = (x + s / 2, y + s * 0.16), [(x + s * 0.18, y + s * 0.84), (x + s * 0.5, y + s * 0.84), (x + s * 0.82, y + s * 0.84)]
        for kx, ky in kids:
            f.path([root, (kx, ky)], color, 1.6, arrow=False)
        for cx_, cy_ in [root] + kids:
            f.ellipse(cx_, cy_, s * 0.11, WHITE, color, 1.6)


def line_box(f, x, y, w, h, icon, title, sub=None, color=INK, fill=WHITE, stroke=MID, sw=1.5, dash=None,
             icon_color=MID, badges=(), right=None):
    """A box: an icon at the left, a bold title with step badges after it, a line under it, an optional text at
    the right of the title line (a string, or runs); returns the box id."""
    id = f.rect(x, y, w, h, 12, fill, stroke, sw, dash=dash)
    left = x + 12
    if icon:
        f.icon(icon, left, y + h / 2 - 13, 26, icon_color, WHITE)
        left += 34
    title_y = y + h / 2 - (11 if sub else 0)
    f.text(left, title_y, title, H2, 700, color, "start")
    bx = left + width(title, H2, 700) + 8
    for number in badges:
        badge(f, bx, title_y - 12, number, 24)
        bx += 28
    if right is not None:
        f.text(x + w - 12, title_y, right, BODY, 400, INK, "end")
    if sub:
        f.text(left, y + h / 2 + 12, sub, BODY, 400, INK, "start")
        assert left + width(sub, BODY) <= x + w - 10, ("text leaves its box", sub)
    assert bx <= x + w - 10 and (right is None or left + width(title, H2, 700) + 20 <= x + w - 12 - width(right, BODY)), \
        ("text leaves its box", title)
    return id


# ---------------------------------------------------------------- the figure

def build(lang):
    t = TEXT[lang]
    f = Fig(W, H)

    # ---- left: the shared core (1, 2)
    lx, ly, lw, lh = 12, 12, 478, H - 24
    f.rect(lx, ly, lw, lh, 18, JUDGE_BG, JUDGE, 1.6)
    f.icon("scale", lx + 16, ly + 12, 30, JUDGE, WHITE)
    f.text(lx + 54, ly + 27, t["core"], H1, 700, JUDGE, "start")
    f.text(lx + 54 + width(t["core"], H1, 700) + 14, ly + 27, t["core_sub"], BODY, 400, SOFT, "start")

    # 1 decomposition
    cx, cy, cw = lx + 14, ly + 52, lw - 28
    f.rect(cx, cy, cw, 150, 14, WHITE, LINE, 1.3)
    heading(f, cx + 12, cy + 12, 1, "split", t["split"])
    q = f.rect(cx + 14, cy + 50, 50, 34, 9, WHITE, MID, 1.5, label=("q", H2 + 1, 700, INK))
    aspects = []
    for i in range(3):
        aspects.append(f.ellipse(cx + 100 + 36 * i, cy + 67, 15, WHITE, MID, 1.4))
        f.text(cx + 100 + 36 * i, cy + 65, sym("a", i + 1), BODY, 400, INK)
    f.path([(cx + 64, cy + 67), (cx + 83, cy + 67)], MID, 1.8, src=q, dst=aspects[0])
    f.text(cx + 100 + 36 * 2 + 26, cy + 67, t["aspects"], BODY, 400, SOFT, "start")
    answer_w = max(width(line, BODY) for line in t["answer"]) + 24
    answer = f.rect(cx + 14, cy + 94, answer_w, 50, 9, WHITE, MID, 1.5)
    for k, line in enumerate(t["answer"]):
        f.text(cx + 26, cy + 108 + 22 * k, line, BODY, 400, INK, "start")
    chips_x = cx + 14 + answer_w + 26
    f.text(chips_x, cy + 100, t["claims"], BODY, 400, SOFT, "start")
    chip_w = (cx + cw - 12 - chips_x - 4 * 6) / 5
    chips = []
    for i in range(5):
        x0 = chips_x + (chip_w + 6) * i
        chips.append(f.rect(x0, cy + 114, chip_w, 30, 8, WHITE, MID, 1.3))
        f.text(x0 + chip_w / 2, cy + 127, sym("c", i + 1), BODY, 400, INK)
    f.path([(cx + 14 + answer_w, cy + 129), (chips_x - 2, cy + 129)], MID, 1.8, src=answer, dst=chips[0])

    # 2 the three gates, then the labels
    gy0 = cy + 158
    gx, gw = cx + 12, 262
    ey = gy0 + 48
    eh, ah, sh = 174, 60, 38 + 22 * len(t["stable_sub"])
    ay, sy = ey + eh + 8, ey + eh + 8 + ah + 8
    g_bottom = sy + sh + 10
    f.rect(cx, gy0, cw, g_bottom - gy0, 14, WHITE, LINE, 1.3)
    heading(f, cx + 12, gy0 + 12, 2, "scale", t["gates"], [(t["gates_sub"] + " d", BODY, 400, 0), ("1", SUB, 400, 5),
                                                          ("–d", BODY, 400, 0), ("5", SUB, 400, 5)])
    # evidence support: claims by documents, the three marks beside
    f.rect(gx, ey, gw, eh, 12, PANEL, LINE, 1.2)
    f.text(gx + 12, ey + 18, t["evidence"], H2, 700, INK, "start")
    step, cell = 24, 20
    grid_x = gx + 42
    for j in range(5):
        f.text(grid_x + step * j + cell / 2, ey + 40, sym("d", j + 1), BODY, 400, SOFT)
    for i in range(5):
        f.text(gx + 22, ey + 62 + step * i, sym("c", i + 1, BODY, 700), BODY, 700, INK)
        for j in range(5):
            mark = GRID.get((i, j))
            color, fill = {"+": (ASSERT, ASSERT_BG), "?": (HEDGE, HEDGE_BG), "−": (CONTRA, CONTRA_BG)}.get(mark, (LINE, WHITE))
            f.rect(grid_x + step * j, ey + 54 + step * i, cell, cell, 4, fill, color, 1.1,
                   label=(mark, BODY, 700, color) if mark else None)
    mx = grid_x + step * 5 + 6
    for k, ((symbol, color, fill), word) in enumerate(zip((("+", ASSERT, ASSERT_BG), ("?", HEDGE, HEDGE_BG), ("−", CONTRA, CONTRA_BG)),
                                                          t["marks"])):
        yy = ey + 72 + 36 * k
        f.rect(mx, yy - 10, 20, 20, 4, fill, color, 1.1, label=(symbol, BODY, 700, color))
        f.text(mx + 26, yy, word, BODY, 400, color, "start")
    # alignment
    f.rect(gx, ay, gw, ah, 12, PANEL, LINE, 1.2)
    f.text(gx + 12, ay + 19, t["align"], H2, 700, INK, "start")
    f.text(gx + 12, ay + 42, t["align_sub"], BODY, 400, SOFT, "start")
    for k, (claim, hit) in enumerate(((1, 1), (4, None))):
        yy = ay + 18 + 24 * k
        right = gx + gw - 12
        f.ellipse(right - 12, yy, 11, WHITE, MID if hit else LINE, 1.2, dash=None if hit else "3 3",
                  label=None if hit else ("∅", 15, 400, SOFT))
        if hit:
            f.text(right - 12, yy - 2, sym("a", hit, 15), 15, 400, INK)
        f.path([(right - 52, yy), (right - 26, yy)], MID if hit else LINE, 1.4, arrow=False)
        f.text(right - 64, yy - 2, sym("c", claim, BODY, 700), BODY, 700, INK if hit else SOFT)
    # stability: the verdict holds when the judge or the threshold changes
    f.rect(gx, sy, gw, sh, 12, PANEL, LINE, 1.2)
    f.text(gx + 12, sy + 19, t["stable_gate"], H2, 700, INK, "start")
    for k, line in enumerate(t["stable_sub"]):
        f.text(gx + 12, sy + 42 + 22 * k, line, BODY, 400, SOFT, "start")
    # labels, joined to the three gates by a bracket
    bx = gx + gw + 10
    tops = (ey + 89, ay + ah / 2, sy + sh / 2)
    for mid in tops:
        f.path([(gx + gw, mid), (bx, mid)], MID, 1.4, arrow=False)
    f.path([(bx, tops[0]), (bx, tops[2])], MID, 1.4, arrow=False)
    lab_x = bx + 12
    centre = (tops[0] + tops[2]) / 2
    f.path([(bx, centre), (lab_x - 2, centre)], MID, 1.8)
    pills_h, pills_gap = 30, 14
    top = centre - (5 * pills_h + 4 * pills_gap) / 2
    for k, (index, label) in enumerate(EXAMPLE):
        color, fill = LABEL_STYLE[label]
        yy = top + (pills_h + pills_gap) * k
        f.text(lab_x + 2, yy + pills_h / 2 - 2, sym("c", index, BODY, 700), BODY, 700, INK, "start")
        pill(f, lab_x + 30, yy, t["labels"][label], color, fill, pills_h, 700 if label in ("1", "4") else 400, pad=8)
    # from labels to actions
    my = g_bottom + 10
    x = cx + 2
    for text, color, fill in t["maps"]:
        _, w = pill(f, x, my, text, color, fill, 30, pad=8)
        x += w + 8
    assert my + 30 <= ly + lh - 6 and x - 8 <= lx + lw - 6, (lang, my, x)

    # ---- right top: verification at inference (3)
    px, pw = lx + lw + 14, W - (lx + lw + 14) - 12
    py = 12
    panel3 = f.rect(px, py, pw, 10, 18, PANEL, LINE, 1.4)    # its height is set once the contents are placed
    heading(f, px + 14, py + 14, 3, "chat", t["infer"], t["infer_sub"])
    qd = f.rect(px + 16, py + 70, 92, 52, 10, WHITE, MID, 1.5)
    f.icon("doc", px + 24, py + 82, 28, MID)
    f.text(px + 58, py + 96, "(q, D)", BODY, 400, INK, "start")
    gen_x, gen_w = px + 128, 196
    gen = line_box(f, gen_x, py + 64, gen_w, 64, "net", t["gen"], color=MODEL, fill=MODEL_BG, stroke=MODEL, sw=1.8,
                   icon_color=MODEL)
    f.path([(px + 108, py + 96), (gen_x - 2, py + 96)], MID, 1.8, src=qd, dst=gen)
    vx = gen_x + gen_w + 50
    vw = px + pw - 14 - vx
    # the generators: small icons with short names, the last one ours (the main system's generator)
    names = t["generators"]
    rows = [names[:3], names[3:]]
    tile, pitch_y = 30, 56
    fx, fy = px + 16, py + 144
    row_w = [sum(width(name, BODY) for _, name in row) + 18 * (len(row) - 1) for row in rows]
    frame_w = min(max(row_w) + 24, vx - 12 - fx)
    f.rect(fx, fy, frame_w, 24 + pitch_y * len(rows) - 6, 12, WHITE, LINE, 1.2, dash="4 3")
    f.path([(gen_x + gen_w / 2, py + 128), (gen_x + gen_w / 2, fy - 2)], LINE, 1.4, arrow=False)
    ours = None
    for r, row in enumerate(rows):
        x = fx + (frame_w - row_w[r]) / 2
        for kind, name in row:
            w = width(name, BODY)
            color = MODEL if kind == "net" else MID
            icon_x, icon_y = x + w / 2 - tile / 2, fy + 10 + pitch_y * r
            box = f.rect(icon_x - 2, icon_y - 2, tile + 4, tile + 4, 8, MODEL_BG if kind == "net" else FAINT, color, 1.2)
            generator_icon(f, kind, icon_x + 3, icon_y + 3, tile - 6, color)
            f.text(x + w / 2, icon_y + tile + 12, name, BODY, 700 if kind == "net" else 400, color)
            if kind == "net":
                ours = (box, x + w / 2, icon_y + tile + 22)
            x += w + 18
    frame_bottom = fy + 24 + pitch_y * len(rows) - 6
    # per-claim verification and what it writes
    verify = f.rect(vx, py + 52, vw, 152, 12, WHITE, JUDGE, 1.6)
    f.text(vx + 14, py + 71, t["verify"], H2, 700, JUDGE, "start")
    f.path([(gen_x + gen_w, py + 96), (vx - 2, py + 96)], MID, 1.8, src=gen, dst=verify)
    f.text(gen_x + gen_w + 25, py + 82, "ŷ", H2, 700, INK)
    f.rect(vx + 12, py + 86, vw - 24, 46, 10, JUDGE_BG, JUDGE, 1.4)
    f.icon("scale", vx + 22, py + 95, 28, JUDGE, WHITE)
    f.text(vx + 58, py + 109, t["full"], H2, 700, JUDGE, "start")
    used = vx + vw - 24 - 2 * 26 - 6
    f.text(used - 8, py + 109, t["full_sub"], BODY, 400, SOFT, "end")
    badge(f, used, py + 96, 1)
    badge(f, used + 32, py + 96, 2)
    f.rect(vx + 12, py + 140, vw - 24, 54, 10, WHITE, MID, 1.4)
    f.text(vx + 24, py + 156, t["filter"], H2, 700, INK, "start")
    f.text(vx + 24, py + 180, t["filter_sub"], BODY, 400, INK, "start")
    f.path([(vx + vw / 2, py + 204), (vx + vw / 2, py + 214)], MID, 1.8)
    out_bottom = pill_rows(f, vx, py + 218, vw, t["actions"])
    main_y = frame_bottom + 18                                 # two lines, left of the dashed line into "ours"
    ph = max(out_bottom, main_y + 22 + 12) + 12 - py
    f.find(panel3)["h"] = ph

    # ---- right bottom: training (5) under the generator, offline targets (4) beside it
    ty = py + ph + 14
    th = H - 12 - ty
    f.rect(px, ty, pw, th, 18, PANEL, LINE, 1.4)
    tr_x, tr_w, channel = px + 14, 290, 62
    tg_x = tr_x + tr_w + channel
    tg_w = px + pw - 14 - tg_x
    heading(f, tr_x, ty + 12, 5, "cap", t["train"])
    heading(f, tg_x, ty + 12, 4, "pencil", t["targets"])
    heights = (50, 50, 50, 62)
    r0 = ty + 48
    gap = (ty + th - 10 - r0 - sum(heights)) / 3
    assert gap >= 8, (lang, gap)
    ys = [r0 + sum(heights[:k]) + gap * k for k in range(4)]
    centre = [ys[k] + heights[k] / 2 for k in range(4)]
    # offline targets, read downwards
    pool = line_box(f, tg_x, ys[0], tg_w, heights[0], None, t["pool"], t["pool_sub"], badges=(1, 2))
    compose = line_box(f, tg_x, ys[1], tg_w, heights[1], "robot", t["compose"], t["compose_sub"])
    check = line_box(f, tg_x, ys[2], tg_w, heights[2], "scale", t["check"], t["check_sub"], JUDGE, JUDGE_BG, JUDGE,
                     icon_color=JUDGE, badges=(2,))
    yt = ys[3]
    target = f.rect(tg_x, yt, tg_w, heights[3], 12, WHITE, MID, 1.6)
    f.icon("target", tg_x + 12, yt + 8, 26, MID)
    f.text(tg_x + 46, yt + 21, "y*", H2, 700, INK, "start")
    x = tg_x + 76
    for pieces, color in (([("c", BODY, 400, 0), ("1", SUB, 400, 5), (" [4].  ", BODY, 400, 0)], ASSERT),
                          ([("c", BODY, 400, 0), ("2", SUB, 400, 5), (" (uncertain) [2].", BODY, 400, 0)], HEDGE)):
        f.text(x, yt + 21, pieces, BODY, 400, color, "start")
        x += sum(width(p[0], p[1], p[2]) for p in pieces)
    f.text(tg_x + 46, yt + 46, t["target_note"], BODY, 400, SOFT, "start")
    assert x <= tg_x + tg_w - 10 and tg_x + 46 + width(t["target_note"], BODY) <= tg_x + tg_w - 10, (lang, "y* box")
    mid_t = tg_x + tg_w / 2
    for a, b, k in ((pool, compose, 0), (compose, check, 1), (check, target, 2)):
        f.path([(mid_t, ys[k] + heights[k]), (mid_t, ys[k + 1] - 2)], MID, 1.8, src=a, dst=b)
    # training, read upwards: SFT, sampling from pi_SFT, the same gates pick the pairs, DPO
    sft = line_box(f, tr_x, ys[3], tr_w, heights[3], "net", "SFT", t["sft_sub"], MODEL, MODEL_BG, MODEL, 1.8, icon_color=MODEL)
    sample = f.rect(tr_x, ys[2], tr_w, heights[2], 12, WHITE, MODEL, 1.4)
    f.icon("dice", tr_x + 12, centre[2] - 13, 26, MODEL)
    model_text(f, tr_x + 46, centre[2], "π", "SFT")
    f.text(tr_x + tr_w - 12, centre[2], t["sample"], BODY, 400, INK, "end")
    judge = line_box(f, tr_x, ys[1], tr_w, heights[1], "scale", t["judge"], t["judge_sub"], JUDGE, JUDGE_BG, JUDGE,
                     icon_color=JUDGE, badges=(2,))
    dpo = f.rect(tr_x, ys[0], tr_w, heights[0], 12, MODEL_BG, MODEL, 1.6, dash="7 5")
    f.icon("net", tr_x + 12, centre[0] - 13, 26, MODEL)
    f.text(tr_x + 46, centre[0], "DPO", H2, 700, MODEL, "start")
    model_text(f, tr_x + tr_w - 12, centre[0], "→ π", "DPO", 19, MODEL, "end")
    mid_s = tr_x + tr_w / 2
    for a, b, k, color in ((sft, sample, 3, MODEL), (sample, judge, 2, MODEL), (judge, dpo, 1, JUDGE)):
        f.path([(mid_s, ys[k]), (mid_s, ys[k - 1] + heights[k - 1] + 2)], color, 1.8, src=a, dst=b)
    # where the columns meet: y* is the SFT target and the chosen side of every pair
    ch = tr_x + tr_w + channel / 2
    f.path([(tg_x, centre[3] + 10), (tr_x + tr_w + 2, centre[3] + 10)], MID, 1.8, src=target, dst=sft)
    f.text(ch, centre[3] - 2, t["as_target"], BODY, 400, MID)
    f.path([(tg_x, centre[3] - 14), (ch + 18, centre[3] - 14), (ch + 18, centre[1]), (tr_x + tr_w + 2, centre[1])],
           MID, 1.8, src=target, dst=judge)
    f.text(ch, centre[1] - 14, t["as_chosen"], BODY, 400, MID)
    # the main system: pi_DPO is the generator called "ours", checked by the full gate
    box_id, ox, oy = ours
    assert tr_x + 20 < ox < tr_x + tr_w - 20, (lang, ox)
    f.path([(ox, ys[0]), (ox, oy + 2)], MODEL, 1.8, dash="7 5", src=dpo, dst=box_id)
    first, name, sub, tail = t["main"]
    f.text(ox - 12, main_y, first, BODY, 400, MODEL, "end")
    f.text(ox - 12, main_y + 22, [(name, BODY, 400, 0), (sub, SUB, 400, 5), (tail, BODY, 400, 0)], BODY, 400, MODEL, "end")
    assert ox - 12 - width(name + tail, BODY) - width(sub, SUB) > px + 8, (lang, "main system label")
    return f


# ---------------------------------------------------------------- output

def use_fonts(font_dir):
    """Point fontconfig at a folder of fonts, before pango is first loaded (as innovation_one_bars.use_fonts)."""
    conf = os.path.join(tempfile.mkdtemp(prefix="fonts-"), "fonts.conf")
    with open(conf, "w", encoding="utf-8") as f:
        f.write(f'<?xml version="1.0"?>\n<fontconfig>\n  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n'
                f'  <dir>{os.path.abspath(font_dir)}</dir>\n  <cachedir>{os.path.dirname(conf)}</cachedir>\n</fontconfig>\n')
    os.environ["FONTCONFIG_FILE"] = conf


@contextlib.contextmanager
def figure_fonts():
    """Measure and set the text in Noto Sans CJK SC while drawing, and give the shared modules their fonts back."""
    saved = svg_render.FONT, architecture.FONT
    svg_render.FONT, architecture.FONT = FONT, f"{FONT},DejaVu Sans,sans-serif"
    try:
        yield
    finally:
        svg_render.FONT, architecture.FONT = saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="a folder holding Noto Sans CJK SC, when it is not installed")
    parser.add_argument("--out-dir", default=DRAFTS)
    parser.add_argument("--lang", nargs="*", choices=sorted(TEXT), default=sorted(TEXT))
    parser.add_argument("--png-dir", help="also draw PNG previews here (never into the repository)")
    parser.add_argument("--force", action="store_true", help="overwrite this version's files")
    args = parser.parse_args(argv)
    if args.font_dir:
        use_fonts(args.font_dir)
    with figure_fonts():
        return write(args)


def write(args):
    os.makedirs(args.out_dir, exist_ok=True)
    stems = {lang: os.path.join(args.out_dir, f"architecture_{VERSION}_{lang}") for lang in args.lang}
    existing = [stem + ext for stem in stems.values() for ext in (".svg", ".drawio") if os.path.exists(stem + ext)]
    if existing and not args.force:
        for path in existing:
            print(f"ERROR: {path} 已经存在；确实要覆盖就加 --force", file=sys.stderr)
        return 1
    for lang, stem in stems.items():
        fig = build(lang)
        with tempfile.TemporaryDirectory() as tmp:          # the SVG with text is only the source of the outlined one
            source = os.path.join(tmp, "source.svg")
            with open(source, "w", encoding="utf-8") as f:
                f.write(architecture.to_svg(fig))
            svg_render.render(source, stem + ".svg")
            if args.png_dir:
                os.makedirs(args.png_dir, exist_ok=True)
                svg_render.render(source, os.path.join(args.png_dir, os.path.basename(stem) + ".png"), 1.5)
        with open(stem + ".drawio.tmp", "w", encoding="utf-8") as f:
            f.write(architecture.to_drawio(fig, f"architecture {VERSION} {lang}"))
        os.replace(stem + ".drawio.tmp", stem + ".drawio")
        clashes = architecture.overlaps(fig)
        print(f"写好 {stem}.svg、.drawio" + (f"；文字重叠 {len(clashes)} 处" if clashes else ""))
        for a, b in clashes:
            print(f"WARNING: {lang} 文字重叠：{a!r} 和 {b!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
