"""The method figure, v5: option A of v4, chosen as the main figure (10-25), with fewer words.

    python docs/figures/architecture_v5.py [--out-dir docs] [--png-dir DIR] [--force]

Writes <out-dir>/atomic_claims_架构图_v5.svg and .drawio; refuses to overwrite them without --force.
Changes from v4A, asked for by the user: icons stand in for most of the explanatory notes (an LLM
writes, a die samples, a network is a trained model, a balance is the three gates, a target is y*),
the gate symbols get a legend, and the wording is that of a paper. What the notes said goes into
the caption (summary section 8.8).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from architecture import Fig  # noqa: E402
from architecture_v4 import (ASSERT, ASSERT_BG, CIRCLED, CONTRA, CONTRA_BG, FAINT, GAP, GAP_BG,  # noqa: E402
                             HEDGE, HEDGE_BG, INK, JUDGE, JUDGE_BG, LABEL_STYLE, LINE, MID, MODEL,
                             MODEL_BG, PANEL, SOFT, WHITE, claim_chip, decision_bar, evidence_grid,
                             header, model_text, output_pills, pill, runs_line, write_figures)

VERSION = "v5"
OUTPUTS = (("Asserted [i]", ASSERT, ASSERT_BG, None), ("Hedged (uncertain)", HEDGE, HEDGE_BG, None),
           ("Gap statement", GAP, GAP_BG, None), ("Refusal", SOFT, WHITE, "5 4"))


def icon_box(f, x, y, w, h, icon, text, color, fill, stroke, size=16, sw=1.6, icon_size=26):
    """A box with an icon at its left and a bold word after it; returns the box id."""
    id = f.rect(x, y, w, h, 12, fill, stroke, sw)
    f.icon(icon, x + 10, y + (h - icon_size) / 2, icon_size, color, WHITE)
    f.text(x + 18 + icon_size, y + h / 2, text, size, 700, color, "start")
    return id


def build():
    """Schematic record as in v4A: claims c1-c5, aspects a1-a3; c1 is a 1 (clear support in d4,
    answers a1), c2 a 4 (uncertain support in d2, answers a2), c3 a 3, c4 a 2 (supported, answers no
    aspect), c5 has no evidence; a3 has no fact, so the target states the gap."""
    f = Fig(1300, 610)
    top, h = 46, 424
    (x1, w1), (x2, w2), (x3, w3), (x4, w4) = (16, 272), (302, 372), (688, 358), (1060, 224)
    bridges = []
    f.path([(x1 + 14, 34), (x1 + 14, 24), (x3 + w3 - 14, 24), (x3 + w3 - 14, 34)], LINE, 1.4, arrow=False)
    f.text((x1 + x3 + w3) / 2, 24, "Offline labeling: Qwen2.5-32B-Instruct, TRUE (T5-11B), DeBERTa-v3-large",
           15, 400, SOFT, bg=WHITE)

    # 1 Decomposition: aspects from the question alone, claims from y_ref and y+
    f.rect(x1, top, w1, h, 18, PANEL, LINE, 1.4)
    header(f, x1, top, 1, "split", "Decomposition")
    q = f.rect(x1 + 14, top + 66, 76, 40, 9, WHITE, MID, 1.5, label=("q", 20, 700, INK))
    f.text(x1 + 184, top + 58, "Aspects", 16, 700, INK)
    aspects = [f.ellipse(x1 + 150 + 34 * i, top + 86, 15, WHITE, MID, 1.4, label=(f"a{i + 1}", 14, 400, INK))
               for i in range(3)]
    f.path([(x1 + 90, top + 86), (x1 + 133, top + 86)], MID, 1.8, src=q, dst=aspects[0])
    for k in range(3):
        f.icon("doc", x1 + 14 + 9 * k, top + 132 + 9 * k, 46, MID)
    f.text(x1 + 100, top + 176, "D", 18, 700, INK)
    refs = f.rect(x1 + 14, top + 254, 76, 58, 9, WHITE, MID, 1.5)
    f.text(x1 + 52, top + 272, [("y", 18, 700, 0), ("ref", 13, 400, 5)], 18, 700, INK)
    f.text(x1 + 52, top + 296, "y⁺", 18, 700, INK)
    f.text(x1 + 192, top + 148, "Claims", 16, 700, INK)
    chips = [claim_chip(f, x1 + 140, top + 166 + 34 * i, f"c{i + 1}", 104) for i in range(5)]
    f.path([(x1 + 90, top + 283), (x1 + 138, top + 283)], MID, 1.8, src=refs, dst=chips[3])
    bridges.append([(x2 - 14, top + 220), (x2 - 2, top + 220)])

    # 2 Three-gate judgment
    f.rect(x2, top, w2, h, 18, PANEL, LINE, 1.4)
    header(f, x2, top, 2, "scale", "Three-gate judgment")
    cx = x2 + 14
    f.rect(cx, top + 52, 268, 172, 12, WHITE, LINE, 1.3)
    f.text(cx + 14, top + 72, "Evidence support", 17, 700, INK, "start")
    for k, (symbol, word, color, fill) in enumerate((("+", "supported", ASSERT, ASSERT_BG),
                                                     ("?", "uncertain", HEDGE, HEDGE_BG),
                                                     ("−", "contradicted", CONTRA, CONTRA_BG))):
        yy = top + 110 + 26 * k
        f.rect(cx + 12, yy - 9, 18, 18, 4, fill, color, 1.1, label=(symbol, 14, 700, color))
        f.text(cx + 35, yy, word, 15, 400, color, "start")
    evidence_grid(f, cx + 160, top + 104, {(0, 3): "+", (1, 1): "?", (2, 0): "−", (3, 4): "+"},
                  cell=18, step=22)
    f.rect(cx, top + 234, 268, 80, 12, WHITE, LINE, 1.3)
    f.text(cx + 14, top + 274, "Alignment", 17, 700, INK, "start")
    for k, (name, hit) in enumerate((("c1", "a1"), ("c2", "a2"), ("c4", None))):
        yy = top + 250 + 24 * k
        f.text(cx + 168, yy, name, 14, 700, INK if hit else SOFT)
        f.path([(cx + 180, yy), (cx + 230, yy)], MID if hit else LINE, 1.4, arrow=False)
        f.ellipse(cx + 242, yy, 11, WHITE, MID if hit else LINE, 1.2, dash=None if hit else "3 3",
                  label=(hit or "∅", 13, 400, INK if hit else SOFT))
    f.rect(cx, top + 324, 268, 90, 12, WHITE, LINE, 1.3)
    f.text(cx + 14, top + 352, "Stability", 17, 700, INK, "start")
    f.icon("shuffle", cx + 18, top + 368, 30, MID)
    for k, (qq, dd) in enumerate((("q′", "D′"), ("q″", "D″"))):
        f.rect(cx + 128 + 40 * k, top + 340, 32, 26, 6, WHITE, MID, 1.1, label=(qq, 15, 400, INK))
        f.rect(cx + 128 + 40 * k, top + 374, 32, 26, 6, WHITE, MID, 1.1, label=(dd, 15, 400, INK))
    f.path([(cx + 64, top + 383), (cx + 120, top + 383)], MID, 1.4)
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

    # 3 Target construction
    f.rect(x3, top, w3, h, 18, PANEL, LINE, 1.4)
    header(f, x3, top, 3, "pencil", "Target construction")
    f.text(x3 + 16, top + 64, "Claim level", 16, 700, INK, "start")
    # only claims that address an aspect go on the axis: c4 (label 2) is supported but answers nothing
    decision_bar(f, x3 + 20, top + 104, w3 - 40, above={"omit": "c3 c5", "hedge": "c2", "assert": "c1"},
                 caption="evidential support in D")
    f.text(x3 + 16, top + 206, "Aspect level", 16, 700, INK, "start")
    for k, (a, fact, label) in enumerate((("a1", "c1", "1"), ("a2", "c2", "4"), ("a3", None, None))):
        yy = top + 236 + 30 * k
        f.ellipse(x3 + 30, yy, 12, WHITE, MID, 1.3, dash=None if fact else "4 3", label=(a, 14, 400, INK))
        f.path([(x3 + 42, yy), (x3 + 62, yy)], MID if fact else LINE, 1.3, arrow=False)
        if fact:
            color, fill = LABEL_STYLE[label]
            f.rect(x3 + 64, yy - 12, 44, 24, 8, fill, color, 1.3, label=(fact, 15, 400, color))
        else:
            pill(f, x3 + 64, yy - 12, "gap", GAP, GAP_BG, 15, 24)
    f.text(x3 + 16, top + 324, "All aspects ∅ → refusal", 15, 400, SOFT, "start")
    compose = icon_box(f, x3 + 118, top + 224, 124, 46, "robot", "Compose", INK, WHITE, MID, 15, icon_size=22)
    verify = icon_box(f, x3 + 252, top + 224, 96, 46, "scale", "Verify", JUDGE, JUDGE_BG, JUDGE, 15, icon_size=22)
    f.path([(x3 + 110, top + 247), (x3 + 116, top + 247)], MID, 1.8, dst=compose)
    f.path([(x3 + 242, top + 247), (x3 + 250, top + 247)], MID, 1.8, src=compose, dst=verify)
    target = f.rect(x3 + 16, top + 344, w3 - 32, 66, 12, WHITE, MID, 1.6)
    f.icon("target", x3 + 28, top + 351, 24, MID)
    f.text(x3 + 60, top + 364, "y*", 17, 700, INK, "start")
    runs_line(f, x3 + 88, top + 364, [("c1 [4].  ", ASSERT, 400), ("c2 (uncertain) [2].", HEDGE, 400)], 15)
    f.text(x3 + 30, top + 390, "No answer was found … for: a3.", 15, 400, GAP, "start")
    f.path([(x3 + 298, top + 270), (x3 + 298, top + 342)], MID, 1.8, src=verify, dst=target)

    # 4 Training: SFT, then DPO on the model's own samples, judged by the gates of step 2
    f.rect(x4, top, w4, h, 18, PANEL, LINE, 1.4)
    header(f, x4, top, 4, "cap", "Training")
    bx, bw = x4 + 16, w4 - 32
    sft = icon_box(f, bx, top + 54, bw, 46, "net", "SFT", MODEL, MODEL_BG, MODEL, 18, 1.8)
    f.text(bx + bw - 12, top + 77, "(q, D) → y*", 16, 400, INK, "end")
    samples = f.rect(bx, top + 122, bw, 46, 12, WHITE, MODEL, 1.4)
    f.icon("dice", bx + 10, top + 132, 26, MODEL)
    model_text(f, bx + 44, top + 145, "π", "SFT")
    f.text(bx + bw - 12, top + 145, "k = 4", 16, 400, INK, "end")
    judge = f.rect(bx, top + 190, bw, 62, 12, JUDGE_BG, JUDGE, 1.6)
    f.icon("scale", bx + 8, top + 204, 32, JUDGE)
    f.rect(bx + 46, top + 199, 22, 22, 5, INK, INK, 1, label=("2", 14, 700, WHITE))
    f.text(bx + 74, top + 210, "Same gates", 16, 700, JUDGE, "start")
    f.text(bx + 46, top + 236, "select y⁻ ≺ y*", 15, 400, INK, "start")
    pairs = f.rect(bx, top + 274, bw, 46, 12, WHITE, MODEL, 1.4, label=("y* ≻ y⁻", 18, 700, INK))
    dpo = icon_box(f, bx, top + 342, bw, 66, "net", "DPO", MODEL, MODEL_BG, MODEL, 18, 1.8)
    model_text(f, bx + bw - 12, top + 375, "→ π", "DPO", 16, MODEL, "end")
    mid = bx + bw / 2
    for a, b, y0, y1 in ((sft, samples, 100, 120), (samples, judge, 168, 188), (judge, pairs, 252, 272),
                         (pairs, dpo, 320, 340)):
        f.path([(mid, top + y0), (mid, top + y1)], JUDGE if a == judge else MODEL, 1.8, src=a, dst=b)
    f.path([(x3 + w3 - 16, top + 377), (x4 + 6, top + 377), (x4 + 6, top + 77), (bx - 2, top + 77)], MID, 1.6,
           src=target, dst=sft)
    f.path([(x4 + 6, top + 297), (bx - 2, top + 297)], MID, 1.6, dst=pairs)

    # Inference: the tuned model alone
    iy = top + h + 16
    f.rect(16, iy, 1268, 104, 18, PANEL, LINE, 1.4)
    f.icon("chat", 30, iy + 14, 30, MID)
    f.text(70, iy + 29, "Inference", 20, 700, INK, "start")
    new = f.rect(200, iy + 34, 150, 48, 10, WHITE, MID, 1.5)
    f.icon("doc", 214, iy + 44, 28, MID)
    f.text(252, iy + 58, "(q, D)", 18, 400, INK, "start")
    tuned = f.rect(410, iy + 28, 190, 60, 16, MODEL_BG, MODEL, 1.8)
    f.icon("net", 424, iy + 43, 30, MODEL)
    model_text(f, 464, iy + 49, "π", "DPO", 20, MODEL)
    f.text(464, iy + 73, "Llama-3-8B", 15, 400, INK, "start")
    answer = f.rect(660, iy + 28, 608, 60, 14, WHITE, LINE, 1.4)
    output_pills(f, 676, iy + 43, kinds=OUTPUTS)
    f.path([(350, iy + 58), (408, iy + 58)], MID, 2, src=new, dst=tuned)
    f.path([(600, iy + 58), (658, iy + 58)], MID, 2, src=tuned, dst=answer)
    f.path([(mid, top + 408), (mid, iy - 8), (505, iy - 8), (505, iy + 26)], MODEL, 1.6, dash="8 6",
           src=dpo, dst=tuned)

    for pts in bridges:
        f.path(pts, MID, 2.4)
    return f


BUILDERS = {"": build}


def main(argv=None):
    return write_figures(argv, BUILDERS, VERSION, __doc__.splitlines()[0])


if __name__ == "__main__":
    sys.exit(main())
