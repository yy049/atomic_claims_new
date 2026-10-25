"""Three candidate method figures (v4), drawn with the engine of architecture.py.

    python docs/figures/architecture_v4.py [--out-dir docs] [--only A] [--png-dir DIR] [--force]

Writes <out-dir>/atomic_claims_架构图_v4<option>.svg and .drawio for each option, and refuses to
overwrite them without --force, as architecture.py does; a later version of an option gets a new
VERSION. The options (10-25, the user asked for three to choose from, not bound to v3's style):

    A  the pipeline: decompose, three gates, decide and write, learn (SFT, then DPO with on-policy
       negatives judged by the same gates), inference;
    B  one judge, three uses: the training lifecycle on top, the shared judge below, tapped for the
       targets, for the DPO negatives and for evaluation;
    C  one real training record (align/train/13741) from input to target and preference pair.

All three show the decision of a claim as assert / hedge / omit (the three-way decision of the
summary's section 1.5.2) and use the same colours for it: teal, amber, grey, violet for a gap.
The canvases are about 1300 px wide with text of 15 px or more, so the text stays near 6 pt when
the figure is printed 7 inches wide.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import architecture  # noqa: E402
import svg_render  # noqa: E402
from architecture import Fig, width  # noqa: E402

VERSION = "v4"
OPTIONS = ("A", "B", "C")

INK, MID, SOFT, LINE = "#1E293B", "#475569", "#64748B", "#CBD5E1"
PANEL, WHITE, FAINT = "#F8FAFC", "#FFFFFF", "#F1F5F9"
ASSERT, ASSERT_BG = "#0F766E", "#DDF2EE"
HEDGE, HEDGE_BG = "#B45309", "#FCEFD6"
GAP, GAP_BG = "#6D28D9", "#EEE9FB"
OMIT = "#94A3B8"
CONTRA, CONTRA_BG = "#B91C1C", "#FBE4E4"
MODEL, MODEL_BG = "#1D4ED8", "#E3ECFD"
JUDGE, JUDGE_BG = "#334155", "#E9EEF4"

LABEL_STYLE = {"1": (ASSERT, ASSERT_BG), "4": (HEDGE, HEDGE_BG), "2": (OMIT, WHITE), "3": (OMIT, WHITE),
               "NE": (OMIT, WHITE)}
CIRCLED = {"1": "①", "2": "②", "3": "③", "4": "④", "NE": "NE"}


# ---------------------------------------------------------------- helpers

def header(f, x, y, number, icon, title, color=INK):
    """Number badge, icon and title of a panel whose top-left corner is (x, y)."""
    f.rect(x + 14, y + 14, 30, 30, 7, color, color, 1, label=(str(number), 18, 700, WHITE))
    f.icon(icon, x + 52, y + 13, 32, MID, FAINT)
    f.text(x + 92, y + 29, title, 20, 700, INK, "start")


def pill(f, x, y, text, color, fill, size=15, h=26, weight=400, dash=None, pad=12):
    """A rounded label; returns (id, width)."""
    w = width(text, size, weight) + 2 * pad
    return f.rect(x, y, w, h, h / 2, fill, color, 1.3, dash=dash, label=(text, size, weight, color)), w


def runs_line(f, x, y, pieces, size=16):
    """One line made of differently coloured pieces [(text, color, weight)], from x; returns the end."""
    for text, color, weight in pieces:
        f.text(x, y, text, size, weight, color, "start")
        x += width(text, size, weight)
    return x


def wrap(text, size, max_w, weight=400):
    """Greedy word wrap by measured width."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and width(trial, size, weight) > max_w:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


def claim_chip(f, x, y, name, w=88):
    id = f.rect(x, y, w, 26, 8, WHITE, MID, 1.3)
    f.text(x + 12, y + 13, name, 15, 400, INK, "start")
    f.path([(x + 40, y + 9), (x + w - 12, y + 9)], LINE, 1.6, arrow=False)
    f.path([(x + 40, y + 17), (x + w - 26, y + 17)], LINE, 1.6, arrow=False)
    return id


def evidence_grid(f, x, y, marks, rows=5, cols=5, cell=20, step=24):
    """Claims c1.. down, documents d1.. across from (x, y), the top-left cell; marks {(row, col): '+?-'}."""
    for j in range(cols):
        f.text(x + step * j + cell / 2, y - 12, f"d{j + 1}", 14, 400, SOFT)
    for i in range(rows):
        f.text(x - 16, y + step * i + cell / 2, f"c{i + 1}", 14, 700, INK)
        for j in range(cols):
            symbol = marks.get((i, j))
            color, fill = {"+": (ASSERT, ASSERT_BG), "?": (HEDGE, HEDGE_BG), "−": (CONTRA, CONTRA_BG)}.get(
                symbol, (LINE, WHITE))
            f.rect(x + step * j, y + step * i, cell, cell, 4, fill, color, 1.1,
                   label=(symbol, 15, 700, color) if symbol else None)


def decision_bar(f, x, y, w, h=32, above=None, caption="support for the claim in D"):
    """The three-way decision on one claim: omit | hedge | assert along the support for it in D,
    split at beta and alpha; above: {region: text} written over the regions."""
    cuts = (0.0, 0.3, 0.7, 1.0)
    regions = (("omit", OMIT, FAINT), ("hedge", HEDGE, HEDGE_BG), ("assert", ASSERT, ASSERT_BG))
    for k, (name, color, fill) in enumerate(regions):
        x0, x1 = x + w * cuts[k], x + w * cuts[k + 1]
        f.rect(x0, y, x1 - x0, h, 0, fill, color, 1.2, label=(name, 16, 700, color))
        if above and name in above:
            f.text((x0 + x1) / 2, y - 14, above[name], 15, 400, color if name != "omit" else SOFT)
    for k, name in ((1, "β"), (2, "α")):
        tick = x + w * cuts[k]
        f.path([(tick, y + h), (tick, y + h + 7)], MID, 1.4, arrow=False)
        f.text(tick, y + h + 18, name, 16, 400, MID)
    f.path([(x, y + h + 36), (x + w, y + h + 36)], SOFT, 1.3)
    f.text(x + w / 2, y + h + 52, caption, 15, 400, SOFT, bg=WHITE)


OUTPUT_KINDS = (("cited [i]", ASSERT, ASSERT_BG, None), ("(uncertain)", HEDGE, HEDGE_BG, None),
                ("No answer … for: aspect", GAP, GAP_BG, None), ("refusal", SOFT, WHITE, "5 4"))


def output_pills(f, x, y, size=15, gap=12, kinds=OUTPUT_KINDS):
    """The four kinds of sentence the tuned model writes, in a row from (x, y); returns the end."""
    for text, color, fill, dash in kinds:
        _, w = pill(f, x, y, text, color, fill, size, 30, dash=dash)
        x += w + gap
    return x - gap


def model_text(f, x, y, name, sub, size=17, color=MODEL, anchor="start"):
    """π with a subscript, e.g. π_SFT."""
    f.text(x, y, [(name, size, 700, 0), (sub, 13, 400, 5)], size, 700, color, anchor)


# ---------------------------------------------------------------- option A: the pipeline

def build_a():
    """Four steps left to right, inference below. Schematic record: claims c1-c5, aspects a1-a3;
    c1 is a 1 (clear support in d4, answers a1), c2 a 4 (unclear support in d2, answers a2), c3 a 3,
    c4 a 2 (supported, answers no aspect), c5 has no evidence; a3 has no fact, so the target names it."""
    f = Fig(1300, 610)
    top, h = 46, 424
    x1, x2, x3, x4 = 16, 256, 642, 1038
    bridges = []
    f.path([(x1 + 14, 34), (x1 + 14, 24), (x3 + 368, 24), (x3 + 368, 34)], LINE, 1.4, arrow=False)
    f.text((x1 + x3 + 382) / 2, 24, "offline: Qwen2.5-32B + two NLI models (TRUE, DeBERTa-v3)", 15, 400,
           SOFT, bg=WHITE)

    # 1 Decompose
    f.rect(x1, top, 226, h, 18, PANEL, LINE, 1.4)
    header(f, x1, top, 1, "split", "Decompose")
    q = f.rect(x1 + 14, top + 62, 70, 40, 9, WHITE, MID, 1.5, label=("q", 20, 700, INK))
    f.text(x1 + 160, top + 54, "Aspects", 16, 700, INK)
    aspects = [f.ellipse(x1 + 126 + 34 * i, top + 82, 15, WHITE, MID, 1.4, label=(f"a{i + 1}", 14, 400, INK))
               for i in range(3)]
    f.path([(x1 + 84, top + 82), (x1 + 109, top + 82)], MID, 1.8, src=q, dst=aspects[0])
    f.text(x1 + 160, top + 112, "from q only", 15, 400, SOFT)
    for dx in (12, 6, 0):
        f.rect(x1 + 14 + dx, top + 142 - dx, 58, 64, 7, WHITE, MID, 1.4)
    f.text(x1 + 43, top + 174, "D", 20, 700, INK)
    refs = f.rect(x1 + 14, top + 242, 70, 58, 9, WHITE, MID, 1.5)
    f.text(x1 + 49, top + 260, [("y", 18, 700, 0), ("ref", 13, 400, 5)], 18, 700, INK)
    f.text(x1 + 49, top + 284, "y⁺", 18, 700, INK)
    f.text(x1 + 162, top + 148, "Claims", 16, 700, INK)
    chips = [claim_chip(f, x1 + 116, top + 166 + 34 * i, f"c{i + 1}", 92) for i in range(5)]
    f.path([(x1 + 84, top + 279), (x1 + 114, top + 279)], MID, 1.8, src=refs, dst=chips[3])
    bridges.append([(x2 - 14, top + 220), (x2 - 2, top + 220)])

    # 2 Three gates
    f.rect(x2, top, 372, h, 18, PANEL, LINE, 1.4)
    header(f, x2, top, 2, "scale", "Three gates")
    cx = x2 + 14                       # the gate cards
    f.rect(cx, top + 52, 268, 172, 12, WHITE, LINE, 1.3)
    f.text(cx + 14, top + 72, "Evidence support", 17, 700, INK, "start")
    for k, note in enumerate(("per claim", "× document:", "2 NLI models", "+ LLM arbiter")):
        f.text(cx + 14, top + 102 + 22 * k, note, 15, 400, SOFT, "start")
    evidence_grid(f, cx + 144, top + 102, {(0, 3): "+", (1, 1): "?", (2, 0): "−", (3, 4): "+"})
    f.rect(cx, top + 234, 268, 80, 12, WHITE, LINE, 1.3)
    f.text(cx + 14, top + 254, "Alignment", 17, 700, INK, "start")
    f.text(cx + 14, top + 282, "claim → aspect", 15, 400, SOFT, "start")
    for k, (name, hit) in enumerate((("c1", "a1"), ("c2", "a2"), ("c4", None))):
        yy = top + 250 + 24 * k
        f.text(cx + 168, yy, name, 14, 700, INK if hit else SOFT)
        if hit:
            f.path([(cx + 180, yy), (cx + 230, yy)], MID, 1.4, arrow=False)
            f.ellipse(cx + 242, yy, 11, WHITE, MID, 1.2, label=(hit, 13, 400, INK))
        else:
            f.text(cx + 242, yy, "none", 14, 400, SOFT)
    f.rect(cx, top + 324, 268, 90, 12, WHITE, LINE, 1.3)
    f.text(cx + 14, top + 344, "Stability", 17, 700, INK, "start")
    f.text(cx + 14, top + 372, "reword q, shuffle D", 15, 400, SOFT, "start")
    f.text(cx + 14, top + 394, "(twice): hit kept?", 15, 400, SOFT, "start")
    for k, (qq, dd) in enumerate((("q′", "D′"), ("q″", "D″"))):
        f.rect(cx + 196 + 36 * k, top + 344, 30, 26, 6, WHITE, MID, 1.1, label=(qq, 15, 400, INK))
        f.rect(cx + 196 + 36 * k, top + 378, 30, 26, 6, WHITE, MID, 1.1, label=(dd, 15, 400, INK))
    for mid in (138, 274, 369):
        f.path([(cx + 268, top + mid), (cx + 280, top + mid)], MID, 1.4, arrow=False)
    f.path([(cx + 280, top + 138), (cx + 280, top + 369)], MID, 1.4, arrow=False)
    f.path([(cx + 280, top + 232), (cx + 290, top + 232)], MID, 1.8)
    f.text(x2 + 335, top + 114, "Labels", 16, 700, INK)
    for k, (name, label) in enumerate((("c1", "1"), ("c2", "4"), ("c3", "3"), ("c4", "2"), ("c5", "NE"))):
        color, fill = LABEL_STYLE[label]
        f.rect(x2 + 306, top + 136 + 36 * k, 58, 26, 13, fill, color, 1.3,
               label=(f"{name} {CIRCLED[label]}", 15, 700 if label in ("1", "4") else 400, color))
    bridges.append([(x3 - 14, top + 220), (x3 - 2, top + 220)])

    # 3 Decide and write
    f.rect(x3, top, 382, h, 18, PANEL, LINE, 1.4)
    header(f, x3, top, 3, "pencil", "Decide and write")
    f.text(x3 + 16, top + 64, "Each claim", 16, 700, INK, "start")
    decision_bar(f, x3 + 20, top + 104, 344, above={"omit": "c3 c4 c5", "hedge": "c2", "assert": "c1"})
    f.text(x3 + 16, top + 206, "Each aspect", 16, 700, INK, "start")
    for k, (a, fact, label) in enumerate((("a1", "c1", "1"), ("a2", "c2", "4"), ("a3", None, None))):
        yy = top + 236 + 30 * k
        f.ellipse(x3 + 30, yy, 12, WHITE, MID, 1.3, dash=None if fact else "4 3", label=(a, 14, 400, INK))
        f.path([(x3 + 42, yy), (x3 + 62, yy)], MID if fact else LINE, 1.3, arrow=False)
        if fact:
            color, fill = LABEL_STYLE[label]
            f.rect(x3 + 64, yy - 12, 44, 24, 8, fill, color, 1.3, label=(fact, 15, 400, color))
        else:
            pill(f, x3 + 64, yy - 12, "gap", GAP, GAP_BG, 15, 24)
    f.text(x3 + 16, top + 324, "no aspect has a fact → refuse", 15, 400, SOFT, "start")
    write = f.rect(x3 + 156, top + 224, 82, 44, 12, WHITE, MID, 1.6, label=("Write", 16, 700, INK))
    recheck = f.rect(x3 + 260, top + 224, 104, 44, 12, JUDGE_BG, JUDGE, 1.6, label=("Recheck", 16, 700, JUDGE))
    f.text(x3 + 197, top + 286, "from facts", 15, 400, SOFT)
    f.text(x3 + 312, top + 286, "3 gates", 15, 400, SOFT)
    f.path([(x3 + 120, top + 246), (x3 + 154, top + 246)], MID, 1.8, dst=write)
    f.path([(x3 + 238, top + 246), (x3 + 258, top + 246)], MID, 1.8, src=write, dst=recheck)
    target = f.rect(x3 + 16, top + 344, 350, 66, 12, WHITE, MID, 1.6)
    f.text(x3 + 30, top + 364, "Target y*", 16, 700, INK, "start")
    runs_line(f, x3 + 126, top + 364, [("c1 [4].  ", ASSERT, 400), ("c2 (uncertain) [2].", HEDGE, 400)], 15)
    f.text(x3 + 30, top + 390, "No answer was found … for: a3.", 15, 400, GAP, "start")
    f.path([(x3 + 312, top + 268), (x3 + 312, top + 342)], MID, 1.8, src=recheck, dst=target)

    # 4 Learn: SFT, then DPO on the model's own samples judged by the same gates
    f.rect(x4, top, 246, h, 18, PANEL, LINE, 1.4)
    header(f, x4, top, 4, "cap", "Learn")
    bx, bw = x4 + 16, 216
    sft = f.rect(bx, top + 54, bw, 46, 12, MODEL_BG, MODEL, 1.8)
    f.text(bx + 14, top + 77, "SFT", 18, 700, MODEL, "start")
    f.text(bx + bw - 14, top + 77, "(q, D) → y*", 16, 400, INK, "end")
    samples = f.rect(bx, top + 122, bw, 46, 12, WHITE, MODEL, 1.4)
    model_text(f, bx + 14, top + 145, "π", "SFT")
    f.text(bx + bw - 14, top + 145, "4 samples, T = 1", 15, 400, INK, "end")
    judge = f.rect(bx, top + 190, bw, 62, 12, JUDGE_BG, JUDGE, 1.6)
    f.icon("scale", bx + 10, top + 204, 32, JUDGE)
    f.text(bx + 50, top + 210, "same three gates", 16, 700, JUDGE, "start")
    f.text(bx + 50, top + 234, "worse than y*?", 15, 400, INK, "start")
    pairs = f.rect(bx, top + 274, bw, 46, 12, WHITE, MODEL, 1.4)
    f.text(bx + 14, top + 297, "y* ≻ y⁻", 18, 700, INK, "start")
    f.text(bx + bw - 14, top + 297, "worst sample", 15, 400, SOFT, "end")
    dpo = f.rect(bx, top + 342, bw, 66, 12, MODEL_BG, MODEL, 1.8)
    f.text(bx + 14, top + 364, "DPO", 18, 700, MODEL, "start")
    f.text(bx + bw - 14, top + 364, "β = 0.5", 15, 400, INK, "end")
    model_text(f, bx + 14, top + 390, "→ π", "DPO", 16, MODEL)
    mid = bx + bw / 2
    for a, b, y0, y1 in ((sft, samples, 100, 120), (samples, judge, 168, 188), (judge, pairs, 252, 272),
                         (pairs, dpo, 320, 340)):
        f.path([(mid, top + y0), (mid, top + y1)], JUDGE if a == judge else MODEL, 1.8, src=a, dst=b)
    f.path([(x3 + 366, top + 377), (x4 + 6, top + 377), (x4 + 6, top + 77), (bx - 2, top + 77)], MID, 1.6,
           src=target, dst=sft)
    f.path([(x4 + 6, top + 297), (bx - 2, top + 297)], MID, 1.6, dst=pairs)

    # Inference
    iy = top + h + 16
    f.rect(16, iy, 1268, 104, 18, PANEL, LINE, 1.4)
    f.icon("chat", 30, iy + 14, 30, MID)
    f.text(70, iy + 29, "Inference", 20, 700, INK, "start")
    new = f.rect(200, iy + 34, 150, 48, 10, WHITE, MID, 1.5, label=("New q + D", 18, 400, INK))
    tuned = f.rect(410, iy + 28, 190, 60, 16, MODEL_BG, MODEL, 1.8)
    model_text(f, 505, iy + 50, "π", "DPO", 20, MODEL, "middle")
    f.text(505, iy + 74, "Llama-3-8B, no judge", 15, 400, INK)
    answer = f.rect(660, iy + 28, 608, 60, 14, WHITE, LINE, 1.4)
    output_pills(f, 676, iy + 43)
    f.path([(350, iy + 58), (408, iy + 58)], MID, 2, src=new, dst=tuned)
    f.path([(600, iy + 58), (658, iy + 58)], MID, 2, src=tuned, dst=answer)
    f.path([(mid, top + 408), (mid, iy - 8), (505, iy - 8), (505, iy + 26)], MODEL, 1.6, dash="8 6",
           src=dpo, dst=tuned)

    for pts in bridges:
        f.path(pts, MID, 2.4)
    return f


def build_b():
    """The training lifecycle on top; the judge below, shared by its three uses: writing the targets,
    picking the DPO negatives, evaluating the outputs (grey: not part of training)."""
    f = Fig(1300, 600)
    f.text(16, 20, "Training lifecycle", 16, 700, SOFT, "start")
    ly, lh = 36, 118                       # the lifecycle row
    boxes = {}

    def box(key, x, w, fill=WHITE, stroke=MID, sw=1.5, dash=None):
        boxes[key] = (f.rect(x, ly, w, lh, 14, fill, stroke, sw, dash=dash), x, w)
        return x, w

    x, w = box("data", 16, 150)
    f.text(x + w / 2, ly + 26, "Training records", 16, 700, INK)
    f.text(x + w / 2, ly + 58, "q, D", 18, 400, INK)
    f.text(x + w / 2, ly + 88, [("y", 18, 400, 0), ("ref", 13, 400, 5), (", y⁺", 18, 400, 0)], 18, 400, INK)
    x, w = box("target", 214, 200)
    f.text(x + 16, ly + 26, "Targets y*", 16, 700, INK, "start")
    f.text(x + 16, ly + 52, "c1 [4].", 15, 400, ASSERT, "start")
    f.text(x + 16, ly + 74, "c2 (uncertain) [2].", 15, 400, HEDGE, "start")
    f.text(x + 16, ly + 96, "No answer … for: a3.", 15, 400, GAP, "start")
    x, w = box("sft", 462, 112, MODEL_BG, MODEL, 1.8)
    f.text(x + w / 2, ly + 44, "SFT", 20, 700, MODEL)
    f.text(x + w / 2, ly + 78, "(q, D) → y*", 15, 400, INK)
    x, w = box("samples", 622, 150, WHITE, MODEL, 1.5)
    model_text(f, x + w / 2, ly + 30, "π", "SFT", 18, MODEL, "middle")
    f.text(x + w / 2, ly + 62, "4 samples", 15, 400, INK)
    f.text(x + w / 2, ly + 86, "per record, T = 1", 15, 400, INK)
    x, w = box("pairs", 820, 130, WHITE, MODEL, 1.5)
    f.text(x + w / 2, ly + 44, "y* ≻ y⁻", 20, 700, INK)
    f.text(x + w / 2, ly + 78, "worst sample", 15, 400, SOFT)
    x, w = box("dpo", 998, 112, MODEL_BG, MODEL, 1.8)
    f.text(x + w / 2, ly + 40, "DPO", 20, 700, MODEL)
    model_text(f, x + w / 2, ly + 76, "→ π", "DPO", 17, MODEL, "middle")
    x, w = box("eval", 1158, 126, FAINT, OMIT, 1.4, "6 4")
    f.text(x + w / 2, ly + 30, "Evaluation", 16, 700, SOFT)
    f.text(x + w / 2, ly + 60, "test outputs", 15, 400, SOFT)
    f.text(x + w / 2, ly + 84, "(Section 5)", 15, 400, SOFT)
    order = ("data", "target", "sft", "samples", "pairs", "dpo", "eval")
    for a, b in zip(order, order[1:]):
        (ida, xa, wa), (idb, xb, _) = boxes[a], boxes[b]
        f.path([(xa + wa, ly + lh / 2), (xb - 2, ly + lh / 2)], OMIT if b == "eval" else MID, 2,
               dash="6 4" if b == "eval" else None, src=ida, dst=idb)

    # the judge
    jy, jh = 316, 268
    judge = f.rect(16, jy, 1268, jh, 18, JUDGE_BG, JUDGE, 1.8)
    f.icon("scale", 32, jy + 12, 32, JUDGE)
    f.text(74, jy + 28, "Shared judge", 20, 700, JUDGE, "start")
    f.text(74 + width("Shared judge", 20, 700) + 14, jy + 28,
           "offline: Qwen2.5-32B + two NLI models (TRUE, DeBERTa-v3)", 15, 400, SOFT, "start")

    # the three taps, each into the judge and back
    tap_y0, tap_y1 = ly + lh, jy
    for n, (into, out, text_in, text_out, use, grey) in enumerate((
            ("data", "target", [("claims of y", 15, 400, 0), ("ref", 12, 400, 4), (", y⁺", 15, 400, 0)],
             "labels → y*", "build targets", False),
            ("samples", "pairs", "samples", "worse than y*?", "pick negatives", False),
            ("dpo", "eval", "test outputs", "scores", "evaluate", True))):
        color = OMIT if grey else JUDGE
        _, xi, wi = boxes[into]
        _, xo, wo = boxes[out]
        a, b = xi + wi / 2, xo + wo / 2
        dash = "6 4" if grey else None
        f.path([(a, tap_y0), (a, tap_y1 - 2)], color, 1.8, dash=dash, src=boxes[into][0], dst=judge)
        f.path([(b, tap_y1), (b, tap_y0 + 2)], color, 1.8, dash=dash, src=judge, dst=boxes[out][0])
        f.text(a + 8, tap_y0 + 24, text_in, 15, 400, SOFT if grey else INK, "start")
        f.text(b - 8, tap_y1 - 24, text_out, 15, 400, SOFT if grey else INK, "end")
        f.rect((a + b) / 2 - 70, (tap_y0 + tap_y1) / 2 - 15, 140, 30, 15, WHITE, color, 1.5,
               label=(f"{n + 1}  {use}", 15, 700, SOFT if grey else JUDGE))

    # inside the judge: decompose, three gates, labels, decision
    cy, ch = jy + 52, 200
    cards = []

    def card(x, w, title):
        cards.append((f.rect(x, cy, w, ch, 12, WHITE, LINE, 1.3), x, w))
        f.text(x + 14, cy + 22, title, 17, 700, INK, "start")
        return x

    x = card(32, 176, "Decompose")
    f.text(x + 14, cy + 50, "text → claims", 15, 400, SOFT, "start")
    f.text(x + 14, cy + 72, "q → aspects", 15, 400, SOFT, "start")
    for i in range(3):
        claim_chip(f, x + 14, cy + 92 + 31 * i, f"c{i + 1}", 82)
    for i in range(2):
        f.ellipse(x + 126 + 30 * i, cy + 128, 13, WHITE, MID, 1.3, label=(f"a{i + 1}", 13, 400, INK))
    x = card(228, 240, "Evidence support")
    f.text(x + 14, cy + 50, "claim × document,", 15, 400, SOFT, "start")
    f.text(x + 14, cy + 72, "2 NLI + LLM arbiter", 15, 400, SOFT, "start")
    evidence_grid(f, x + 64, cy + 112, {(0, 3): "+", (1, 1): "?", (2, 0): "−"}, rows=3, step=30)
    x = card(488, 176, "Alignment")
    f.text(x + 14, cy + 50, "claim → aspect", 15, 400, SOFT, "start")
    for k, (name, hit) in enumerate((("c1", "a1"), ("c2", "a2"), ("c3", "a1"))):
        yy = cy + 92 + 32 * k
        f.text(x + 30, yy, name, 14, 700, INK)
        f.path([(x + 44, yy), (x + 120, yy)], MID, 1.4, arrow=False)
        f.ellipse(x + 134, yy, 12, WHITE, MID, 1.2, label=(hit, 13, 400, INK))
    x = card(684, 176, "Stability")
    f.text(x + 14, cy + 50, "reword q, shuffle D:", 15, 400, SOFT, "start")
    f.text(x + 14, cy + 72, "hit kept?", 15, 400, SOFT, "start")
    for k, (qq, dd) in enumerate((("q′", "D′"), ("q″", "D″"))):
        f.rect(x + 46 + 46 * k, cy + 96, 34, 28, 6, WHITE, MID, 1.1, label=(qq, 15, 400, INK))
        f.rect(x + 46 + 46 * k, cy + 136, 34, 28, 6, WHITE, MID, 1.1, label=(dd, 15, 400, INK))
    x = card(880, 110, "Labels")
    for k, (name, label) in enumerate((("c1", "1"), ("c2", "4"), ("c3", "3"))):
        color, fill = LABEL_STYLE[label]
        f.rect(x + 22, cy + 46 + 36 * k, 66, 26, 13, fill, color, 1.3,
               label=(f"{name} {CIRCLED[label]}", 15, 700 if label in ("1", "4") else 400, color))
    f.text(x + 55, cy + 162, "also ②, NE", 15, 400, SOFT)
    x = card(1010, 258, "Decide")
    decision_bar(f, x + 14, cy + 58, 230, 28, above={"omit": "c3", "hedge": "c2", "assert": "c1"},
                 caption="support in D")
    f.text(x + 14, cy + 164, "aspect without a fact → gap", 15, 400, GAP, "start")
    f.text(x + 14, cy + 186, "all aspects empty → refuse", 15, 400, SOFT, "start")
    for (ida, xa, wa), (idb, xb, _) in zip(cards, cards[1:]):
        f.path([(xa + wa, cy + ch / 2), (xb - 2, cy + ch / 2)], MID, 1.8, src=ida, dst=idb)
    return f


# The record of option C, as labelled in outputs_label_full (align/train/13741): the gold claims shown
# are four of ten; c1 is clearly supported by d4 (TRUE 0.94, DeBERTa 0.89), c2 by d2 and d5 only after
# the LLM arbiter (TRUE 0.11, DeBERTa 1.00 on d2), the other eight have no evidence; a2 has no fact.
EXAMPLE_Q = ("What is a socialist economy and what is the difference between a socialist economy "
             "and a capital economy?")
EXAMPLE_ASPECTS = ("What is a socialist economy?",
                   "What is the difference between a socialist economy and a capitalist economy?")
EXAMPLE_CLAIMS = (  # (text as shown, documents {index: mark}, aspect, label)
    ("In a socialist economy, the means of production are owned by the people.", {3: "+"}, "a1", "1"),
    ("Socialist economies can also be planned economies.", {1: "?", 4: "?"}, "a1", "4"),
    ("In a capitalist economy, the means of production … are owned by capitalists.", {}, "a2", "NE"),
    ("In a capitalist economy, laborers sell their labor to capitalists for a wage.", {}, "a2", "NE"))
EXAMPLE_TARGET = (("In a socialist economy, the means of production are owned by the people [4].", ASSERT),
                  ("Socialist economies can also be planned economies (uncertain) [2].", HEDGE),
                  ("No answer was found in the search results for: What is the difference between a "
                   "socialist economy and a capitalist economy?", GAP))
EXAMPLE_ALIGN = ("A socialist economy is characterized by the collective ownership of the means of "
                 "production, where the resources and industries are owned and managed by the people [4].")
REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."


def text_block(f, x, y, text, size, max_w, color=INK, weight=400, line=None):
    """Wrapped text from (x, y), the middle of its first line; returns the y after the last line."""
    line = line or round(size * 1.3)
    for k, piece in enumerate(wrap(text, size, max_w, weight)):
        f.text(x, y + line * k, piece, size, weight, color, "start")
    return y + line * len(wrap(text, size, max_w, weight))


def build_c():
    """One training record from question to target and preference pair."""
    f = Fig(1300, 790)
    top, h = 16, 566

    # 1 the record, decomposed
    x1, w1 = 16, 270
    f.rect(x1, top, w1, h, 18, PANEL, LINE, 1.4)
    header(f, x1, top, 1, "split", "Decompose")
    f.text(x1 + 16, top + 70, "q", 17, 700, INK, "start")
    y = text_block(f, x1 + 38, top + 70, EXAMPLE_Q, 15, w1 - 52)
    f.text(x1 + 16, y + 14, "Aspects, from q only", 15, 700, SOFT, "start")
    y += 42
    for k, aspect in enumerate(EXAMPLE_ASPECTS):
        f.ellipse(x1 + 28, y, 12, WHITE, MID, 1.3, label=(f"a{k + 1}", 13, 400, INK))
        y = text_block(f, x1 + 48, y, aspect, 15, w1 - 62) + 8
    f.text(x1 + 16, y + 10, "Documents D", 15, 700, SOFT, "start")
    for j in range(5):
        f.icon("doc", x1 + 16 + 48 * j, y + 26, 30, MID)
        f.text(x1 + 31 + 48 * j, y + 70, f"d{j + 1}", 14, 400, SOFT)
    y += 100
    f.text(x1 + 16, y, "Claims", 15, 700, SOFT, "start")
    f.text(x1 + 16, y + 24, [("y", 15, 400, 0), ("ref", 12, 400, 4), (": 10 claims", 15, 400, 0)], 15, 400, INK,
           "start")
    f.text(x1 + 16, y + 46, "y⁺: 3 claims; two of them", 15, 400, INK, "start")
    f.text(x1 + 16, y + 66, "merge into c1's fact", 15, 400, INK, "start")

    # 2 the three gates, claim by claim
    x2, w2 = 300, 600
    f.rect(x2, top, w2, h, 18, PANEL, LINE, 1.4)
    header(f, x2, top, 2, "scale", "Three gates, per claim")
    tx, tw = x2 + 16, 330                  # claim id and text
    dx = tx + tw + 10                      # first document column
    ax, lx = dx + 156, dx + 214
    hy = top + 66
    f.text(tx, hy, "claim", 15, 700, SOFT, "start")
    for j in range(5):
        f.text(dx + 26 * j + 10, hy, f"d{j + 1}", 14, 400, SOFT)
    f.text(ax, hy, "aspect", 15, 700, SOFT)
    f.text(lx, hy, "label", 15, 700, SOFT)
    f.path([(tx, hy + 14), (x2 + w2 - 16, hy + 14)], LINE, 1.2, arrow=False)
    y = hy + 36
    for k, (text, marks, aspect, label) in enumerate(EXAMPLE_CLAIMS):
        lines = wrap(text, 15, tw - 28)
        mid = y + 10 * (len(lines) - 1)
        f.text(tx, y, f"c{k + 1}", 15, 700, INK, "start")
        for n, piece in enumerate(lines):
            f.text(tx + 28, y + 20 * n, piece, 15, 400, INK, "start")
        for j in range(5):
            symbol = marks.get(j)
            color, fill = {"+": (ASSERT, ASSERT_BG), "?": (HEDGE, HEDGE_BG)}.get(symbol, (LINE, WHITE))
            f.rect(dx + 26 * j, mid - 10, 20, 20, 4, fill, color, 1.1,
                   label=(symbol, 15, 700, color) if symbol else None)
        f.ellipse(ax, mid, 12, WHITE, MID, 1.3, label=(aspect, 13, 400, INK))
        color, fill = LABEL_STYLE[label]
        f.rect(lx - 24, mid - 13, 48, 26, 13, fill, color, 1.3,
               label=(CIRCLED[label], 15, 700 if label in ("1", "4") else 400, color))
        y += 20 * len(lines) + 20
    f.text(tx, y - 4, [("6 more claims of y", 15, 400, 0), ("ref", 12, 400, 4), (": no evidence (NE)", 15, 400, 0)],
           15, 400, SOFT, "start")
    f.path([(tx, y + 14), (x2 + w2 - 16, y + 14)], LINE, 1.2, arrow=False)
    y += 40
    f.text(tx, y, "Why c2 is ④ (kept with its label)", 15, 700, SOFT, "start")
    f.text(tx, y + 24, "d2: TRUE 0.11, DeBERTa 1.00 → the two NLI models disagree", 15, 400, INK, "start")
    f.text(tx, y + 46, "→ LLM arbiter: supported → support unclear", 15, 400, INK, "start")
    f.path([(tx, y + 66), (x2 + w2 - 16, y + 66)], LINE, 1.2, arrow=False)
    y += 92
    f.text(tx, y, "Each aspect", 15, 700, SOFT, "start")
    f.ellipse(tx + 12, y + 30, 12, WHITE, MID, 1.3, label=("a1", 13, 400, INK))
    runs_line(f, tx + 32, y + 30, [("c1 ①, c2 ④", INK, 400), ("  → answer", ASSERT, 700)], 15)
    f.ellipse(tx + 12, y + 60, 12, WHITE, MID, 1.3, dash="4 3", label=("a2", 13, 400, INK))
    runs_line(f, tx + 32, y + 60, [("no fact", INK, 400), ("  → gap", GAP, 700)], 15)
    f.path([(tx + 220, y + 30), (tx + 240, y + 30), (tx + 240, y + 60), (tx + 220, y + 60)], MID, 1.4, arrow=False)
    f.path([(tx + 240, y + 45), (tx + 262, y + 45)], MID, 1.6)
    f.text(tx + 268, y + 45, "partial answer", 16, 700, INK, "start")

    # 3 decide and write
    x3, w3 = 914, 370
    f.rect(x3, top, w3, h, 18, PANEL, LINE, 1.4)
    header(f, x3, top, 3, "pencil", "Decide and write")
    for k, (text, color, fill) in enumerate((("c1 ① → assert", ASSERT, ASSERT_BG), ("c2 ④ → hedge", HEDGE, HEDGE_BG),
                                             ("NE → omit", SOFT, FAINT), ("a2 → gap", GAP, GAP_BG))):
        pill(f, x3 + 16 + 172 * (k % 2), top + 62 + 36 * (k // 2), text, color, fill, 15, 28,
             700 if k != 2 else 400)
    box_top, pad = top + 136, 14
    blocks = [(text, color, wrap(text, 15, w3 - 2 * 16 - 2 * pad)) for text, color in EXAMPLE_TARGET]
    box_h = 30 + sum(20 * len(lines) + 6 for _, _, lines in blocks) + 10
    f.rect(x3 + 16, box_top, w3 - 32, box_h, 12, WHITE, MID, 1.6)
    f.text(x3 + 16 + pad, box_top + 20, "Target y*", 16, 700, INK, "start")
    y = box_top + 46
    for _, color, lines in blocks:
        for n, piece in enumerate(lines):
            f.text(x3 + 16 + pad, y + 20 * n, piece, 15, 400, color, "start")
        y += 20 * len(lines) + 6
    y = box_top + box_h + 28
    f.text(x3 + 16, y, "Trust-Align's positive, same record", 15, 700, SOFT, "start")
    y = text_block(f, x3 + 16, y + 26, EXAMPLE_ALIGN, 15, w3 - 32, SOFT, line=20) + 6
    f.text(x3 + 16, y, "✗ says nothing about a2", 15, 400, CONTRA, "start")
    f.text(x3 + 16, y + 22, "✗ \"industries … owned by the people\": NE", 15, 400, CONTRA, "start")

    # 4 learn
    ly = top + h + 16
    f.rect(16, ly, 1268, 176, 18, PANEL, LINE, 1.4)
    header(f, 16, ly, 4, "cap", "Learn")
    f.text(196, ly + 29, "(the sample below is illustrative)", 15, 400, SOFT, "start")
    by, bh = ly + 60, 100
    sft = f.rect(32, by, 170, bh, 12, MODEL_BG, MODEL, 1.8)
    f.text(117, by + 34, "SFT", 20, 700, MODEL)
    f.text(117, by + 66, "(q, D) → y*", 16, 400, INK)
    sample = f.rect(250, by, 330, bh, 12, WHITE, MODEL, 1.4)
    model_text(f, 266, by + 22, "π", "SFT", 16)
    f.text(266 + 46, by + 22, "sample (1 of 4, T = 1)", 15, 400, SOFT, "start")
    text_block(f, 266, by + 50, f"\"{REFUSAL}\"", 15, 300, INK, line=20)
    judge = f.rect(628, by, 250, bh, 12, JUDGE_BG, JUDGE, 1.6)
    f.icon("scale", 642, by + 12, 30, JUDGE)
    f.text(680, by + 26, "same three gates", 16, 700, JUDGE, "start")
    f.text(644, by + 58, "refuses, yet a1 is answerable", 15, 400, INK, "start")
    f.text(644, by + 80, "→ wrong refusal", 15, 700, CONTRA, "start")
    pair = f.rect(926, by, 150, bh, 12, WHITE, MODEL, 1.4)
    f.text(1001, by + 36, "y* ≻ sample", 17, 700, INK)
    f.text(1001, by + 68, "preference pair", 15, 400, SOFT)
    dpo = f.rect(1124, by, 144, bh, 12, MODEL_BG, MODEL, 1.8)
    f.text(1196, by + 34, "DPO", 20, 700, MODEL)
    model_text(f, 1196, by + 66, "→ π", "DPO", 17, MODEL, "middle")
    for (a, xa), (b, xb) in zip(((sft, 202), (sample, 580), (judge, 878), (pair, 1076)),
                                ((sample, 248), (judge, 626), (pair, 924), (dpo, 1122))):
        f.path([(xa, by + bh / 2), (xb, by + bh / 2)], MID, 2, src=a, dst=b)

    f.path([(x1 + w1, top + 280), (x2 - 2, top + 280)], MID, 2.4)
    f.path([(x2 + w2, top + 280), (x3 - 2, top + 280)], MID, 2.4)
    return f


BUILDERS = {"A": build_a, "B": build_b, "C": build_c}


def write_figures(argv, builders, version, description):
    """The command line shared by the figure scripts: each builder writes
    <out-dir>/atomic_claims_架构图_<version><key>.svg and .drawio, never over existing files unless --force."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", default=os.path.relpath(os.path.join(HERE, "..")), help="default: docs/")
    if len(builders) > 1:
        parser.add_argument("--only", choices=list(builders), nargs="+", help="these options only (default: all)")
    parser.add_argument("--png-dir", help="also draw PNG previews into this directory (svg_render.py)")
    parser.add_argument("--force", action="store_true", help="overwrite this version's files")
    args = parser.parse_args(argv)
    only = getattr(args, "only", None)
    options = [o for o in builders if not only or o in only]
    stems = {o: os.path.join(args.out_dir, f"{architecture.NAME}_{version}{o}") for o in options}
    existing = [stem + ext for stem in stems.values() for ext in (".svg", ".drawio")
                if os.path.exists(stem + ext)]
    if existing and not args.force:
        for path in existing:
            print(f"ERROR: {path} 已经存在；改了图就把 VERSION 加一，确实要覆盖这一版就加 --force", file=sys.stderr)
        return 1
    for option, stem in stems.items():
        fig = builders[option]()
        texts = (architecture.to_svg(fig), architecture.to_drawio(fig, f"architecture {version}{option}"))
        for path, text in zip((stem + ".svg", stem + ".drawio"), texts):
            with open(path + ".tmp", "w", encoding="utf-8") as out:
                out.write(text)
            os.replace(path + ".tmp", path)
            print(f"写好 {path}")
        for a, b in architecture.overlaps(fig):
            print(f"WARNING: {version}{option} 文字重叠：{a!r} 和 {b!r}", file=sys.stderr)
        if args.png_dir:
            png = os.path.join(args.png_dir, os.path.basename(stem) + ".png")
            svg_render.render(stem + ".svg", png)
            print(f"预览 {png}")
    return 0


def main(argv=None):
    return write_figures(argv, BUILDERS, VERSION, __doc__.splitlines()[0])


if __name__ == "__main__":
    sys.exit(main())
