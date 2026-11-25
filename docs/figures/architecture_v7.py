"""The method figure, v7 (11-25): v6 with what the user and the Claude–Gemini review asked for.

    python3 docs/figures/architecture_v7.py --font-dir <folder with Noto Sans CJK SC> [--out-dir DIR] [--png-dir DIR] [--force]

Writes <out-dir>/architecture_v7_zh.svg / .drawio and architecture_v7_en.svg / .drawio (default out-dir: the draft
folder docs/draws/架构图v7/, not in git); refuses to overwrite them without --force. With --paper (the approved figure,
11-25) it writes paper/figures/architecture_v7.svg / .drawio (English) and architecture_v7_zh.svg / .drawio, named as
the introduction's figure is; the paper includes them with the svgfigure macro of paper/macros.tex.

The layout is v6's (docs/figures/architecture_v6.py, whose helpers this imports). What changed, from
docs/agent_discusion/claude/16 (the user's decisions relayed in gemini/15 included):
- the left panel is the "decision engine" (决策引擎), shared by the offline targets and verification at inference;
  each step carries tags of the models it uses (Qwen splits and names the aspect hit, TRUE and DeBERTa judge
  support, Qwen settles their disagreements);
- the decomposed text is "the text judged": the gold answer and the positive response offline, the policy's samples
  for DPO, the generator's output at inference;
- the stability gate states its criterion (both NLI models agree, both scores outside [0.3, 0.7]), and the grid's
  marks read "clear / unclear", the words the method section defines;
- verification at inference reads only q, D and the output; a footnote says it writes no gap statement;
- the offline targets show the answer / partial / refuse decision (in the pool's box), the three forms of y*, and
  the post-write check uses gates 1 and 2; so does the pair selection in training;
- SFT shows its model (pi_SFT) as DPO does, and the U of the two columns has heavier arrows.
"""
import argparse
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
from architecture_v6 import (BODY, EXAMPLE, FONT, GRID, H1, H2, LABEL_STYLE, SUB, badge, figure_fonts,  # noqa: E402
                             generator_icon, heading, model_text, pill, pill_rows, sym, use_fonts)

VERSION = "v7"
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DRAFTS = os.path.join(ROOT, "docs", "draws", "架构图v7")
PAPER = os.path.join(ROOT, "paper", "figures")
W, H = 1200, 736
TAG = 16                                    # model tags: bold, the only text under BODY besides subscripts
TAGS = {"Qwen": ("#6D28D9", "#EEE9FB"), "TRUE": ("#A21CAF", "#FAE8FF"), "DeBERTa": ("#4D7C0F", "#ECFCCB")}
THICK = 2.3                                 # the U of the offline targets and the training

TEXT = {
    "zh": {
        "core": "决策引擎", "core_sub": "离线造目标与推理核验共用",
        "split": "拆分", "aspects": "问点（只由 q 得出）", "judged": "待判文本",
        "answer": ("离线：标准答案、正例", "DPO：采样回答", "推理：模型输出 ŷ"), "claims": "原子陈述",
        "gates": "三关判定", "gates_sub": "逐篇对照",
        "evidence": "事实关", "evidence_sub": "分歧时 Qwen 裁决", "marks": ("明确", "不明确", "矛盾"),
        "align": "回答关", "align_sub": "命中哪个问点",
        "stable_gate": "稳定关", "stable_sub": ("明确支持：双 NLI 一致，", "分数都在 [0.3, 0.7] 之外"),
        "labels": {"1": "稳定", "4": "不稳定", "2": "不切题", "3": "矛盾", "NE": "证据不足"},
        "maps": (("稳定 → 断言", ASSERT, ASSERT_BG), ("不稳定 → 存疑", HEDGE, HEDGE_BG), ("其余 → 舍弃", OMIT, WHITE)),
        "infer": "推理核验", "infer_sub": "后置核验：只读 q、D 和 ŷ",
        "gen": "任意生成模型",
        "generators": (("chat", "提示 LLM"), ("shield", "Trust-Align"), ("loop", "Self-RAG"), ("tree", "Think&Cite"), ("net", "我们的模型")),
        "verify": "逐陈述核验", "verify_in": "输入：q、D、ŷ（无标准答案）", "full": "完整闸门", "full_sub": "调用",
        "filter": "轻量过滤", "filter_sub": "≥ 0.50，只断言或舍弃",
        "actions": (("断言 [i]", ASSERT, ASSERT_BG, None), ("存疑 (uncertain)", HEDGE, HEDGE_BG, None),
                    ("改写：只留有据陈述", ASSERT, WHITE, None), ("舍弃", OMIT, WHITE, None),
                    ("全部舍弃 → 整题拒答", SOFT, WHITE, "5 4")),
        "infer_note": "推理期不输出缺答句",
        "main": ("主系统：", "π", "DPO", " 接完整闸门"),
        "targets": "离线目标", "train": "训练",
        "pool": "事实池与定答拒", "pool_sub": ("标准答案、正例的稳定 / 不稳定陈述", "按问点覆盖定：回答 / 部分 / 拒答"),
        "compose": "成文", "compose_sub": "只看事实，引用由事实关选",
        "check": "写后核对", "check_sub": "退回、补引、降档，再定答拒",
        "forms": (("回答", ASSERT, WHITE, None), ("部分 + 缺答句", MID, WHITE, None), ("拒答", SOFT, WHITE, "5 4")),
        "sft_sub": "(q, D) → y*", "sample": "采样 k = 4",
        "judge": "同一套判定", "judge_sub": "拆、判采样回答，选出 y⁻",
        "as_target": "目标", "as_chosen": "正例",
    },
    "en": {
        "core": "Decision engine", "core_sub": "used offline and at inference",
        "split": "Decomposition", "aspects": "aspects (from q alone)", "judged": "text judged",
        "answer": ("offline: gold, positive", "DPO: samples", "inference: output ŷ"), "claims": "atomic claims",
        "gates": "Three gates", "gates_sub": "per document",
        "evidence": "Evidence", "evidence_sub": "Qwen if they disagree", "marks": ("clear", "unclear", "contra."),
        "align": "Alignment", "align_sub": "which aspect",
        "stable_gate": "Stability", "stable_sub": ("clear: both NLI models agree,", "scores outside [0.3, 0.7]"),
        "labels": {"1": "stable", "4": "unstable", "2": "off-aspect", "3": "contradicted", "NE": "insufficient"},
        "maps": (("stable → assert", ASSERT, ASSERT_BG), ("unstable → hedge", HEDGE, HEDGE_BG), ("rest → omit", OMIT, WHITE)),
        "infer": "Verification at inference", "infer_sub": "post-hoc: reads only q, D and ŷ",
        "gen": "Any generator",
        "generators": (("chat", "prompted LLM"), ("shield", "Trust-Align"), ("loop", "Self-RAG"), ("tree", "Think&Cite"), ("net", "ours")),
        "verify": "Per-claim verification", "verify_in": "input: q, D, ŷ (no gold)", "full": "Full gate", "full_sub": "uses",
        "filter": "Support-only filter", "filter_sub": "≥ 0.50; assert or omit",
        "actions": (("assert [i]", ASSERT, ASSERT_BG, None), ("hedge (uncertain)", HEDGE, HEDGE_BG, None),
                    ("rewrite: keep supported", ASSERT, WHITE, None), ("omit", OMIT, WHITE, None),
                    ("all omitted → refusal", SOFT, WHITE, "5 4")),
        "infer_note": "no gap statements at inference",
        "main": ("main system:", "π", "DPO", " + full gate"),
        "targets": "Offline targets", "train": "Training",
        "pool": "Fact pool & decision", "pool_sub": ("stable and unstable claims", "by aspects: answer, partial, refuse"),
        "compose": "Compose", "compose_sub": "facts only; gate picks citations",
        "check": "Post-write check", "check_sub": "revert, downgrade, re-decide",
        "forms": (("answer", ASSERT, WHITE, None), ("partial + gap", MID, WHITE, None), ("refusal", SOFT, WHITE, "5 4")),
        "sft_sub": "(q, D) → y*", "sample": "sample k = 4",
        "judge": "Same gates", "judge_sub": "judge samples, pick y⁻",
        "as_target": "target", "as_chosen": "chosen",
    },
}


# ---------------------------------------------------------------- helpers

def tags(f, x, y, names, align="start"):
    """Model tags in a row centred on y, from x (or ending at x when align is "end"); returns where they end."""
    widths = [width(name, TAG, 700) + 12 for name in names]
    if align == "end":
        x -= sum(widths) + 6 * (len(names) - 1)
    for name, w in zip(names, widths):
        color, fill = TAGS[name]
        f.rect(x, y - 12, w, 24, 7, fill, color, 1.2, label=(name, TAG, 700, color))
        x += w + 6
    return x - 6


def card(f, x, y, w, h, icon, title, lines=(), color=INK, fill=WHITE, stroke=MID, sw=1.5, dash=None,
         icon_color=MID, badges=(), right=None, model_tags=()):
    """A box: an icon, a bold title followed by step badges and model tags, then lines of text; right: text (or runs)
    at the right of the title line. Every line is checked against the box."""
    id = f.rect(x, y, w, h, 12, fill, stroke, sw, dash=dash)
    left = x + 12
    if icon:
        f.icon(icon, left, y + h / 2 - 13, 26, icon_color, WHITE)
        left += 34
    step = 21
    title_y = y + h / 2 - step * len(lines) / 2
    f.text(left, title_y, title, H2, 700, color, "start")
    end = left + width(title, H2, 700) + 8
    for number in badges:
        badge(f, end, title_y - 12, number, 24)
        end += 28
    if model_tags:
        end = tags(f, end + 2, title_y, model_tags) + 4
    room = x + w - 12 - (width(right, BODY) if isinstance(right, str) else 0 if right is None else
                         sum(width(r[0], r[1], r[2]) for r in right))
    assert end - 4 <= room - 8, ("text leaves its box", title)
    if right is not None:
        f.text(x + w - 12, title_y, right, BODY, 400, INK, "end")
    for k, line in enumerate(lines):
        f.text(left, title_y + step * (k + 1), line, BODY, 400, INK, "start")
        assert left + width(line, BODY) <= x + w - 10, ("text leaves its box", line)
    return id


# ---------------------------------------------------------------- the figure

def build(lang):
    t = TEXT[lang]
    f = Fig(W, H)

    # ---- left: the decision engine (1, 2)
    lx, ly, lw, lh = 12, 12, 478, H - 24
    f.rect(lx, ly, lw, lh, 18, JUDGE_BG, JUDGE, 1.6)
    f.icon("scale", lx + 16, ly + 12, 30, JUDGE, WHITE)
    f.text(lx + 54, ly + 27, t["core"], H1, 700, JUDGE, "start")
    f.text(lx + 54 + width(t["core"], H1, 700) + 14, ly + 27, t["core_sub"], BODY, 400, SOFT, "start")
    assert lx + 54 + width(t["core"], H1, 700) + 14 + width(t["core_sub"], BODY) <= lx + lw - 10, lang

    # 1 decomposition: Qwen splits, the two NLI models check the split
    cx, cy, cw = lx + 14, ly + 52, lw - 28
    f.rect(cx, cy, cw, 190, 14, WHITE, LINE, 1.3)
    heading(f, cx + 12, cy + 12, 1, "split", t["split"])
    title_end = cx + 12 + 68 + width(t["split"], H2 + 1, 700)
    start = tags(f, cx + cw - 12, cy + 25, ("Qwen", "TRUE", "DeBERTa"), "end")
    start = cx + cw - 12 - sum(width(n, TAG, 700) + 12 for n in ("Qwen", "TRUE", "DeBERTa")) - 12
    assert title_end + 8 <= start, (lang, "decomposition tags")
    q = f.rect(cx + 14, cy + 50, 50, 34, 9, WHITE, MID, 1.5, label=("q", H2 + 1, 700, INK))
    aspects = []
    for i in range(3):
        aspects.append(f.ellipse(cx + 100 + 36 * i, cy + 67, 15, WHITE, MID, 1.4))
        f.text(cx + 100 + 36 * i, cy + 65, sym("a", i + 1), BODY, 400, INK)
    f.path([(cx + 64, cy + 67), (cx + 83, cy + 67)], MID, 1.8, src=q, dst=aspects[0])
    f.text(cx + 100 + 36 * 2 + 26, cy + 67, t["aspects"], BODY, 400, SOFT, "start")
    f.text(cx + 14, cy + 102, t["judged"], BODY, 400, SOFT, "start")
    answer_w = max(width(line, BODY) for line in t["answer"]) + 24
    answer = f.rect(cx + 14, cy + 114, answer_w, 68, 9, WHITE, MID, 1.5)
    for k, line in enumerate(t["answer"]):
        f.text(cx + 26, cy + 128 + 20 * k, line, BODY, 400, INK, "start")
    chips_x = cx + 14 + answer_w + 26
    f.text(chips_x, cy + 118, t["claims"], BODY, 400, SOFT, "start")
    chip_w = (cx + cw - 12 - chips_x - 4 * 6) / 5
    assert chip_w >= 30, (lang, chip_w)
    chips = []
    for i in range(5):
        x0 = chips_x + (chip_w + 6) * i
        chips.append(f.rect(x0, cy + 134, chip_w, 30, 8, WHITE, MID, 1.3))
        f.text(x0 + chip_w / 2, cy + 147, sym("c", i + 1), BODY, 400, INK)
    f.path([(cx + 14 + answer_w, cy + 149), (chips_x - 2, cy + 149)], MID, 1.8, src=answer, dst=chips[0])

    # 2 the three gates, then the labels
    gy0 = cy + 196
    gx, gw = cx + 12, 262
    ey = gy0 + 48
    eh, ah, sh = 200, 60, 38 + 22 * len(t["stable_sub"])
    ay, sy = ey + eh + 8, ey + eh + 8 + ah + 8
    g_bottom = sy + sh + 10
    f.rect(cx, gy0, cw, g_bottom - gy0, 14, WHITE, LINE, 1.3)
    heading(f, cx + 12, gy0 + 12, 2, "scale", t["gates"], [(t["gates_sub"] + " d", BODY, 400, 0), ("1", SUB, 400, 5),
                                                          ("–d", BODY, 400, 0), ("5", SUB, 400, 5)])
    # evidence support: TRUE and DeBERTa per document, Qwen when they disagree
    f.rect(gx, ey, gw, eh, 12, PANEL, LINE, 1.2)
    f.text(gx + 12, ey + 18, t["evidence"], H2, 700, INK, "start")
    end = tags(f, gx + 12 + width(t["evidence"], H2, 700) + 10, ey + 18, ("TRUE", "DeBERTa"))
    assert end <= gx + gw - 8, (lang, "evidence tags")
    step, cell = 24, 20
    grid_x = gx + 42
    for j in range(5):
        f.text(grid_x + step * j + cell / 2, ey + 44, sym("d", j + 1), BODY, 400, SOFT)
    for i in range(5):
        f.text(gx + 22, ey + 66 + step * i, sym("c", i + 1, BODY, 700), BODY, 700, INK)
        for j in range(5):
            mark = GRID.get((i, j))
            color, fill = {"+": (ASSERT, ASSERT_BG), "?": (HEDGE, HEDGE_BG), "−": (CONTRA, CONTRA_BG)}.get(mark, (LINE, WHITE))
            f.rect(grid_x + step * j, ey + 58 + step * i, cell, cell, 4, fill, color, 1.1,
                   label=(mark, BODY, 700, color) if mark else None)
    mx = grid_x + step * 5 + 6
    for k, ((symbol, color, fill), word) in enumerate(zip((("+", ASSERT, ASSERT_BG), ("?", HEDGE, HEDGE_BG), ("−", CONTRA, CONTRA_BG)),
                                                          t["marks"])):
        yy = ey + 76 + 36 * k
        f.rect(mx, yy - 10, 20, 20, 4, fill, color, 1.1, label=(symbol, BODY, 700, color))
        f.text(mx + 26, yy, word, BODY, 400, color, "start")
        assert mx + 26 + width(word, BODY) <= gx + gw - 6, (lang, word)
    f.text(gx + 12, ey + eh - 16, t["evidence_sub"], BODY, 400, SOFT, "start")
    # alignment: Qwen names the aspects a claim answers
    f.rect(gx, ay, gw, ah, 12, PANEL, LINE, 1.2)
    f.text(gx + 12, ay + 19, t["align"], H2, 700, INK, "start")
    end = tags(f, gx + 12 + width(t["align"], H2, 700) + 10, ay + 19, ("Qwen",))
    right = gx + gw - 12
    assert end <= right - 68, (lang, "alignment tag")
    f.text(gx + 12, ay + 42, t["align_sub"], BODY, 400, SOFT, "start")
    for k, (claim, hit) in enumerate(((1, 1), (4, None))):
        yy = ay + 18 + 24 * k
        f.ellipse(right - 12, yy, 11, WHITE, MID if hit else LINE, 1.2, dash=None if hit else "3 3",
                  label=None if hit else ("∅", 15, 400, SOFT))
        if hit:
            f.text(right - 12, yy - 2, sym("a", hit, 15), 15, 400, INK)
        f.path([(right - 46, yy), (right - 26, yy)], MID if hit else LINE, 1.4, arrow=False)
        f.text(right - 58, yy - 2, sym("c", claim, BODY, 700), BODY, 700, INK if hit else SOFT)
    # stability: derived from the evidence gate's scores, no model of its own
    f.rect(gx, sy, gw, sh, 12, PANEL, LINE, 1.2)
    f.text(gx + 12, sy + 19, t["stable_gate"], H2, 700, INK, "start")
    for k, line in enumerate(t["stable_sub"]):
        f.text(gx + 12, sy + 42 + 22 * k, line, BODY, 400, SOFT, "start")
        assert gx + 12 + width(line, BODY) <= gx + gw - 8, (lang, line)
    # labels, joined to the three gates by a bracket
    bx = gx + gw + 10
    tops = (ey + 93, ay + ah / 2, sy + sh / 2)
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
    gen = card(f, gen_x, py + 64, gen_w, 64, "net", t["gen"], color=MODEL, fill=MODEL_BG, stroke=MODEL, sw=1.8, icon_color=MODEL)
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
    # per-claim verification: what it reads, its two implementations, what it writes
    vy = py + 52
    verify = f.rect(vx, vy, vw, 164, 12, WHITE, JUDGE, 1.6)
    f.text(vx + 14, vy + 19, t["verify"], H2, 700, JUDGE, "start")
    f.text(vx + 14, vy + 41, t["verify_in"], BODY, 400, SOFT, "start")
    assert vx + 14 + width(t["verify_in"], BODY) <= vx + vw - 10, lang
    f.path([(gen_x + gen_w, py + 96), (vx - 2, py + 96)], MID, 1.8, src=gen, dst=verify)
    f.text(gen_x + gen_w + 25, py + 82, "ŷ", H2, 700, INK)
    f.rect(vx + 12, vy + 56, vw - 24, 42, 10, JUDGE_BG, JUDGE, 1.4)
    f.icon("scale", vx + 22, vy + 63, 28, JUDGE, WHITE)
    f.text(vx + 58, vy + 77, t["full"], H2, 700, JUDGE, "start")
    used = vx + vw - 24 - 2 * 26 - 6
    f.text(used - 8, vy + 77, t["full_sub"], BODY, 400, SOFT, "end")
    badge(f, used, vy + 64, 1)
    badge(f, used + 32, vy + 64, 2)
    f.rect(vx + 12, vy + 104, vw - 24, 52, 10, WHITE, MID, 1.4)
    f.text(vx + 24, vy + 119, t["filter"], H2, 700, INK, "start")
    end = tags(f, vx + 24 + width(t["filter"], H2, 700) + 10, vy + 119, ("TRUE",))
    assert end <= vx + vw - 18, (lang, "filter tag")
    f.text(vx + 24, vy + 142, t["filter_sub"], BODY, 400, INK, "start")
    f.path([(vx + vw / 2, vy + 164), (vx + vw / 2, vy + 174)], MID, 1.8)
    out_bottom = pill_rows(f, vx, vy + 178, vw, t["actions"])
    f.text(vx + 2, out_bottom + 16, t["infer_note"], BODY, 400, SOFT, "start")
    main_y = frame_bottom + 18                                 # two lines, left of the dashed line into "ours"
    ph = max(out_bottom + 28, main_y + 22 + 12) + 10 - py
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
    heights = (70, 50, 50, 70)
    r0 = ty + 46
    gap = (ty + th - 10 - r0 - sum(heights)) / 3
    assert gap >= 8, (lang, gap)
    ys = [r0 + sum(heights[:k]) + gap * k for k in range(4)]
    centre = [ys[k] + heights[k] / 2 for k in range(4)]
    # offline targets, read downwards
    pool = card(f, tg_x, ys[0], tg_w, heights[0], None, t["pool"], t["pool_sub"], badges=(1, 2))
    compose = card(f, tg_x, ys[1], tg_w, heights[1], "robot", t["compose"], (t["compose_sub"],))
    check = card(f, tg_x, ys[2], tg_w, heights[2], "scale", t["check"], (t["check_sub"],), JUDGE, JUDGE_BG, JUDGE,
                 icon_color=JUDGE, badges=(1, 2))
    yt = ys[3]
    target = f.rect(tg_x, yt, tg_w, heights[3], 12, WHITE, MID, 1.6)
    f.icon("target", tg_x + 12, yt + 7, 26, MID)
    f.text(tg_x + 46, yt + 20, "y*", H2, 700, INK, "start")
    x = tg_x + 76
    for pieces, color in (([("c", BODY, 400, 0), ("1", SUB, 400, 5), (" [4].  ", BODY, 400, 0)], ASSERT),
                          ([("c", BODY, 400, 0), ("2", SUB, 400, 5), (" (uncertain) [2].", BODY, 400, 0)], HEDGE)):
        f.text(x, yt + 20, pieces, BODY, 400, color, "start")
        x += sum(width(p[0], p[1], p[2]) for p in pieces)
    assert x <= tg_x + tg_w - 10, (lang, "y* example")
    form_x = tg_x + 12
    for text, color, fill, dash in t["forms"]:
        _, w = pill(f, form_x, yt + 38, text, color, fill, 26, dash=dash, pad=9)
        form_x += w + 8
    assert form_x - 8 <= tg_x + tg_w - 8, (lang, "forms of y*")
    mid_t = tg_x + tg_w / 2
    for a, b, k in ((pool, compose, 0), (compose, check, 1), (check, target, 2)):
        f.path([(mid_t, ys[k] + heights[k]), (mid_t, ys[k + 1] - 2)], MID, THICK, src=a, dst=b)
    # training, read upwards: SFT, sampling from pi_SFT, the same gates pick the pairs, DPO
    sft = f.rect(tr_x, ys[3], tr_w, heights[3], 12, MODEL_BG, MODEL, 1.8)
    f.icon("net", tr_x + 12, centre[3] - 13, 26, MODEL)
    f.text(tr_x + 46, centre[3] - 11, "SFT", H2, 700, MODEL, "start")
    f.text(tr_x + 46, centre[3] + 12, t["sft_sub"], BODY, 400, INK, "start")
    model_text(f, tr_x + tr_w - 12, centre[3] - 11, "→ π", "SFT", 19, MODEL, "end")
    sample = f.rect(tr_x, ys[2], tr_w, heights[2], 12, WHITE, MODEL, 1.4)
    f.icon("dice", tr_x + 12, centre[2] - 13, 26, MODEL)
    model_text(f, tr_x + 46, centre[2], "π", "SFT")
    f.text(tr_x + tr_w - 12, centre[2], t["sample"], BODY, 400, INK, "end")
    judge = card(f, tr_x, ys[1], tr_w, heights[1], "scale", t["judge"], (t["judge_sub"],), JUDGE, JUDGE_BG, JUDGE,
                 icon_color=JUDGE, badges=(1, 2))
    dpo = f.rect(tr_x, ys[0], tr_w, heights[0], 12, MODEL_BG, MODEL, 1.6, dash="7 5")
    f.icon("net", tr_x + 12, centre[0] - 13, 26, MODEL)
    f.text(tr_x + 46, centre[0], "DPO", H2, 700, MODEL, "start")
    model_text(f, tr_x + tr_w - 12, centre[0], "→ π", "DPO", 19, MODEL, "end")
    mid_s = tr_x + tr_w / 2
    for a, b, k, color in ((sft, sample, 3, MODEL), (sample, judge, 2, MODEL), (judge, dpo, 1, JUDGE)):
        f.path([(mid_s, ys[k]), (mid_s, ys[k - 1] + heights[k - 1] + 2)], color, THICK, src=a, dst=b)
    # where the columns meet: y* is the SFT target and the chosen side of every pair
    ch = tr_x + tr_w + channel / 2
    f.path([(tg_x, centre[3] + 12), (tr_x + tr_w + 2, centre[3] + 12)], MID, THICK, src=target, dst=sft)
    f.text(ch, centre[3] - 2, t["as_target"], BODY, 400, MID)
    f.path([(tg_x, centre[3] - 16), (ch + 18, centre[3] - 16), (ch + 18, centre[1]), (tr_x + tr_w + 2, centre[1])],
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

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="a folder holding Noto Sans CJK SC, when it is not installed")
    parser.add_argument("--out-dir", default=None, help=f"default {DRAFTS}, or {PAPER} with --paper")
    parser.add_argument("--paper", action="store_true", help="the paper's names: architecture_v7 (English), architecture_v7_zh")
    parser.add_argument("--lang", nargs="*", choices=sorted(TEXT), default=sorted(TEXT))
    parser.add_argument("--png-dir", help="also draw PNG previews here (never into the repository)")
    parser.add_argument("--force", action="store_true", help="overwrite this version's files")
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir or (PAPER if args.paper else DRAFTS)
    if args.font_dir:
        use_fonts(args.font_dir)
    with figure_fonts():
        return write(args)


def stem_name(lang, paper):
    """The file name of one language: the paper's convention leaves English without a suffix."""
    return f"architecture_{VERSION}" + ("" if paper and lang == "en" else f"_{lang}")


def write(args):
    os.makedirs(args.out_dir, exist_ok=True)
    stems = {lang: os.path.join(args.out_dir, stem_name(lang, args.paper)) for lang in args.lang}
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
