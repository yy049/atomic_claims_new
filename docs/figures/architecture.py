"""The method's architecture figure, written from one description as SVG and as draw.io.

    python docs/figures/architecture.py [--out-dir docs] [--png preview.png] [--force]

Writes <out-dir>/atomic_claims_架构图_<VERSION>.svg and .drawio, and refuses to overwrite them
without --force: a new version of the figure bumps VERSION. Text widths come from pango (DejaVu Sans,
svg_render.py), so the draw.io text boxes fit the same strings. Icons go into the draw.io file as
SVG images; boxes, texts and arrows stay editable there, and the main arrows are attached to their boxes.

Decided with the user (10-24): the three gates are called Evidence support / Alignment / Stability
in the figure and in the paper; the steps are numbered 1-4 with an icon each; evaluation is not in
the main figure; DPO is added to step 4 once the DPO stage is done.
"""
import argparse
import base64
import math
import os
import sys
from xml.sax.saxutils import escape, quoteattr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import svg_render  # noqa: E402

VERSION = "v3"
NAME = "atomic_claims_架构图"
FONT = "DejaVu Sans,Arial,sans-serif"
W, H = 2200, 740

INK, MID, SOFT, LINE = "#49362F", "#8D7365", "#927A6D", "#D7C3B5"
PANEL = "#FBF7F3"
RED, RED_BG = "#B76743", "#F8E8DC"          # label 1
AMB, AMB_BG = "#B88830", "#FCF1D9"          # label 4
ROSE, ROSE_BG = "#B2655C", "#F9E7E1"        # contradicted
MODEL, MODEL_BG = "#96634F", "#F4E2D7"
CHECK, CHECK_BG = "#8F674E", "#F1E4D7"


def width(text, size, weight=400):
    return svg_render.text_width(text, size, weight)


# ---------------------------------------------------------------- the description

class Fig:
    """Shapes in drawing order: dicts with a "kind" of rect, ellipse, text, path or icon, on a
    canvas of w x h."""

    def __init__(self, w=W, h=H):
        self.items = []
        self.n = 0
        self.w, self.h = w, h

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def rect(self, x, y, w, h, rx=0, fill="none", stroke="none", sw=1.0, dash=None, label=None):
        """label: (text, size, weight, color), centred in the box. Returns the box id."""
        item = dict(kind="rect", id=self._id(), x=x, y=y, w=w, h=h, rx=rx, fill=fill, stroke=stroke,
                    sw=sw, dash=dash, label=label)
        self.items.append(item)
        return item["id"]

    def ellipse(self, cx, cy, r, fill="none", stroke="none", sw=1.0, dash=None, label=None):
        item = dict(kind="ellipse", id=self._id(), x=cx - r, y=cy - r, w=2 * r, h=2 * r, fill=fill,
                    stroke=stroke, sw=sw, dash=dash, label=label)
        self.items.append(item)
        return item["id"]

    def text(self, x, y, runs, size=16, weight=400, color=INK, anchor="middle", bg=None):
        """One line centred vertically on y. runs: a string, or [(text, size, weight, dy)] where a
        positive dy makes a subscript."""
        if isinstance(runs, str):
            runs = [(runs, size, weight, 0)]
        total = sum(width(t, s, wt) for t, s, wt, _ in runs)
        left = x - (total / 2 if anchor == "middle" else total if anchor == "end" else 0)
        self.items.append(dict(kind="text", id=self._id(), runs=runs, left=left, y=y, total=total,
                               size=size, weight=weight, color=color, bg=bg))

    def path(self, pts, stroke=MID, sw=2.0, arrow=True, dash=None, src=None, dst=None):
        """A polyline, with an arrowhead at its last point; src / dst: ids of the boxes it joins."""
        self.items.append(dict(kind="path", id=self._id(), pts=pts, stroke=stroke, sw=sw, arrow=arrow,
                               dash=dash, src=src, dst=dst))

    def icon(self, name, x, y, s=34, color=MID, light="#F3ECE5"):
        """color: the strokes and solid parts; light: the fills of the pencil and the cap."""
        self.items.append(dict(kind="icon", id=self._id(), name=name, x=x, y=y, s=s, color=color, light=light))

    def find(self, id):
        return next(item for item in self.items if item["id"] == id)


def text_boxes(fig):
    """(text, x0, y0, x1, y1) of every text and box label."""
    boxes = []
    for item in fig.items:
        if item["kind"] == "text":
            half = item["size"] / 2
            boxes.append(("".join(r[0] for r in item["runs"]), item["left"], item["y"] - half,
                          item["left"] + item["total"], item["y"] + half))
        elif item["kind"] in ("rect", "ellipse") and item.get("label"):
            text, size, weight, _ = item["label"]
            cx, cy, w = item["x"] + item["w"] / 2, item["y"] + item["h"] / 2, width(text, size, weight)
            boxes.append((text, cx - w / 2, cy - size / 2, cx + w / 2, cy + size / 2))
    return boxes


def overlaps(fig):
    """Pairs of texts whose boxes overlap, and texts that leave the canvas."""
    boxes = text_boxes(fig)
    found = [(a[0], b[0]) for i, a in enumerate(boxes) for b in boxes[i + 1:]
             if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]]
    found += [(box[0], "画布边缘") for box in boxes
              if box[1] < 0 or box[2] < 0 or box[3] > fig.w or box[4] > fig.h]
    return found


# ---------------------------------------------------------------- icons (34 x 34, local coordinates)

def icon_shapes(name, color=MID, light="#F3ECE5"):
    """[(tag, attributes)] in a 34-unit box."""
    stroke = lambda w, **extra: {"fill": "none", "stroke": color, "stroke-width": w, **extra}   # noqa: E731
    if name == "split":                 # step 1: one text into several claims
        return ([("polyline", dict(points=points, **stroke(2.6)))
                 for points in ("3,17 14,17", "14,17 26,7", "14,17 26,17", "14,17 26,27")]
                + [("ellipse", dict(cx=28.5, cy=cy, rx=3.5, ry=3.5, fill=color)) for cy in (6, 17, 28)])
    if name == "magnifier":             # step 2: checking
        return [("polyline", dict(points="21,21 30.5,30.5", **stroke(5, **{"stroke-linecap": "round"}))),
                ("ellipse", dict(cx=14, cy=14, rx=10, ry=10, fill="#FFFFFF", stroke=color, **{"stroke-width": 3.2})),
                ("polyline", dict(points="9,14 12.5,17.5 19,10.5", **stroke(2.4, **{"stroke-linecap": "round"})))]
    if name == "pencil":                # step 3: writing the target
        u, n = (1 / math.sqrt(2), -1 / math.sqrt(2)), (1 / math.sqrt(2), 1 / math.sqrt(2))

        def at(t, k):
            return f"{4 + t * u[0] + k * n[0]:.2f},{30 + t * u[1] + k * n[1]:.2f}"
        return [("polygon", dict(points=" ".join(at(t, k) for t, k in ((0, 0), (8, 4.5), (36, 4.5), (36, -4.5), (8, -4.5))),
                                 fill=light, stroke=color, **{"stroke-width": 2.2})),
                ("polygon", dict(points=" ".join(at(t, k) for t, k in ((0, 0), (3.2, 1.8), (3.2, -1.8))), fill=color)),
                ("polyline", dict(points=f"{at(30, 4.5)} {at(30, -4.5)}", **stroke(2.2))),
                ("polyline", dict(points=f"{at(8, 4.5)} {at(8, -4.5)}", **stroke(1.6)))]
    if name == "cap":                   # step 4: learning
        return [("polygon", dict(points="8,15 26,15 26,24 17,28 8,24", fill=light, stroke=color,
                                 **{"stroke-width": 2})),
                ("polygon", dict(points="17,5 33,12 17,19 1,12", fill=color)),
                ("polyline", dict(points="29.5,13.5 29.5,24", **stroke(1.8))),
                ("ellipse", dict(cx=29.5, cy=25.5, rx=2.2, ry=2.2, fill=color))]
    if name == "chat":                  # inference: the answer
        return ([("rect", dict(x=2, y=3, width=30, height=21, rx=6, fill=color)),
                 ("polygon", dict(points="8,23 16,23 7,31", fill=color))]
                + [("ellipse", dict(cx=cx, cy=13.5, rx=2.2, ry=2.2, fill="#FFFFFF")) for cx in (10, 17, 24)])
    if name == "scale":                 # the judge
        pans = [("polygon", dict(points=f"{x - 6},20 {x + 6},20 {x + 4},24 {x - 4},24", fill=color))
                for x in (7, 27)]
        strings = [("polyline", dict(points=f"{x - 5},20 {x},9 {x + 5},20", **stroke(1.4))) for x in (7, 27)]
        return ([("polyline", dict(points="17,6 17,29", **stroke(2.6))),
                 ("polyline", dict(points="9,30.5 25,30.5", **stroke(3, **{"stroke-linecap": "round"}))),
                 ("polyline", dict(points="4,9 30,9", **stroke(2.4, **{"stroke-linecap": "round"}))),
                 ("ellipse", dict(cx=17, cy=5, rx=2.6, ry=2.6, fill=color))] + strings + pans)
    if name == "doc":                   # a document
        return ([("polygon", dict(points="7,3 21,3 27,9 27,31 7,31", fill="#FFFFFF", stroke=color,
                                  **{"stroke-width": 2})),
                 ("polyline", dict(points="21,3 21,9 27,9", **stroke(1.6)))]
                + [("polyline", dict(points=f"11,{y} 23,{y}", **stroke(1.6))) for y in (15, 20, 25)])
    if name == "robot":                 # an LLM
        return [("polyline", dict(points="17,3 17,8", **stroke(2))),
                ("ellipse", dict(cx=17, cy=3, rx=2.2, ry=2.2, fill=color)),
                ("rect", dict(x=6, y=8, width=22, height=18, rx=5, fill="#FFFFFF", stroke=color, **{"stroke-width": 2.2})),
                ("ellipse", dict(cx=12.5, cy=16, rx=2.4, ry=2.4, fill=color)),
                ("ellipse", dict(cx=21.5, cy=16, rx=2.4, ry=2.4, fill=color)),
                ("polyline", dict(points="13,21.5 21,21.5", **stroke(1.8))),
                ("rect", dict(x=2, y=13, width=3, height=8, rx=1, fill=color)),
                ("rect", dict(x=29, y=13, width=3, height=8, rx=1, fill=color)),
                ("rect", dict(x=11, y=27, width=12, height=5, rx=2, fill=color))]
    if name == "dice":                  # sampling
        return ([("rect", dict(x=4, y=4, width=26, height=26, rx=6, fill="#FFFFFF", stroke=color,
                               **{"stroke-width": 2.2}))]
                + [("ellipse", dict(cx=cx, cy=cy, rx=2.4, ry=2.4, fill=color))
                   for cx, cy in ((11, 11), (23, 11), (17, 17), (11, 23), (23, 23))])
    if name == "shuffle":               # reordering
        return [("polyline", dict(points="3,10 11,10 21,24 26,24", **stroke(2.4))),
                ("polyline", dict(points="3,24 11,24 21,10 26,10", **stroke(2.4))),
                ("polygon", dict(points="25,5.5 32,10 25,14.5", fill=color)),
                ("polygon", dict(points="25,19.5 32,24 25,28.5", fill=color))]
    if name == "net":                   # a trained model
        layers = (((6, 9), (6, 25)), ((17, 6), (17, 17), (17, 28)), ((28, 17),))
        lines = [("polyline", dict(points=f"{a[0]},{a[1]} {b[0]},{b[1]}", **stroke(1.3)))
                 for left, right in zip(layers, layers[1:]) for a in left for b in right]
        return lines + [("ellipse", dict(cx=x, cy=y, rx=3.4, ry=3.4, fill=color)) for layer in layers for x, y in layer]
    if name == "target":                # the target answer
        return [("ellipse", dict(cx=17, cy=17, rx=14, ry=14, fill="#FFFFFF", stroke=color, **{"stroke-width": 2.2})),
                ("ellipse", dict(cx=17, cy=17, rx=8.5, ry=8.5, fill="#FFFFFF", stroke=color, **{"stroke-width": 2.2})),
                ("ellipse", dict(cx=17, cy=17, rx=3.5, ry=3.5, fill=color))]
    if name == "chart":                 # evaluation
        return ([("rect", dict(x=x, y=y, width=6, height=30 - y, rx=1, fill=color))
                 for x, y in ((6, 18), (14, 11), (22, 5))]
                + [("polyline", dict(points="3,31 31,31", **stroke(2)))])
    raise KeyError(name)


def shape_svg(tag, attrs, dx=0.0, dy=0.0, scale=1.0):
    out = dict(attrs)
    if tag in ("polyline", "polygon"):
        nums = [float(v) for v in out["points"].replace(",", " ").split()]
        out["points"] = " ".join(f"{dx + nums[i] * scale:.2f},{dy + nums[i + 1] * scale:.2f}"
                                 for i in range(0, len(nums), 2))
    elif tag == "ellipse":
        out.update(cx=dx + attrs["cx"] * scale, cy=dy + attrs["cy"] * scale, rx=attrs["rx"] * scale,
                   ry=attrs["ry"] * scale)
    elif tag == "rect":
        out.update(x=dx + attrs["x"] * scale, y=dy + attrs["y"] * scale, width=attrs["width"] * scale,
                   height=attrs["height"] * scale, rx=attrs["rx"] * scale)
    if "stroke-width" in out:
        out["stroke-width"] = round(out["stroke-width"] * scale, 2)
    return f"<{tag} " + " ".join(f'{k}="{v}"' for k, v in out.items()) + "/>"


# ---------------------------------------------------------------- SVG

def arrowhead(x0, y0, x1, y1, sw):
    """(head polygon, where the line should stop) for an arrow from (x0, y0) to (x1, y1)."""
    length, half = 7 + 1.6 * sw, 3 + 0.9 * sw
    d = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    bx, by = x1 - ux * length, y1 - uy * length
    return [(x1, y1), (bx - uy * half, by + ux * half), (bx + uy * half, by - ux * half)], (bx, by)


def svg_runs(left, y, runs, color):
    out, x = [], left
    for text, size, weight, dy in runs:
        out.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" dominant-baseline="central" text-anchor="start" '
                   f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(text)}</text>')
        x += width(text, size, weight)
    return out


def to_svg(fig):
    w, h = fig.w, fig.h
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<rect width="{w}" height="{h}" fill="white"/>']
    for item in fig.items:
        kind = item["kind"]
        dash = f' stroke-dasharray="{item["dash"]}"' if item.get("dash") else ""
        if kind == "rect":
            out.append(f'<rect x="{item["x"]}" y="{item["y"]}" width="{item["w"]}" height="{item["h"]}" '
                       f'rx="{item["rx"]}" fill="{item["fill"]}" stroke="{item["stroke"]}" '
                       f'stroke-width="{item["sw"]}"{dash}/>')
        elif kind == "ellipse":
            r = item["w"] / 2
            out.append(f'<ellipse cx="{item["x"] + r}" cy="{item["y"] + r}" rx="{r}" ry="{r}" fill="{item["fill"]}" '
                       f'stroke="{item["stroke"]}" stroke-width="{item["sw"]}"{dash}/>')
        if kind in ("rect", "ellipse") and item.get("label"):
            text, size, weight, color = item["label"]
            cx, cy = item["x"] + item["w"] / 2, item["y"] + item["h"] / 2
            out += svg_runs(cx - width(text, size, weight) / 2, cy, [(text, size, weight, 0)], color)
        elif kind == "text":
            if item["bg"]:
                out.append(f'<rect x="{item["left"] - 8:.1f}" y="{item["y"] - item["size"] * 0.75:.1f}" '
                           f'width="{item["total"] + 16:.1f}" height="{item["size"] * 1.5:.1f}" fill="{item["bg"]}"/>')
            out += svg_runs(item["left"], item["y"], item["runs"], item["color"])
        elif kind == "path":
            pts = list(item["pts"])
            if item["arrow"]:
                head, pts[-1] = arrowhead(*pts[-2], *pts[-1], item["sw"])
            out.append(f'<polyline points="{" ".join(f"{x:g},{y:g}" for x, y in pts)}" fill="none" '
                       f'stroke="{item["stroke"]}" stroke-width="{item["sw"]}" stroke-linejoin="round"{dash}/>')
            if item["arrow"]:
                out.append(f'<polygon points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in head)}" fill="{item["stroke"]}"/>')
        elif kind == "icon":
            scale = item["s"] / 34
            out += [shape_svg(tag, attrs, item["x"], item["y"], scale)
                    for tag, attrs in icon_shapes(item["name"], item["color"], item["light"])]
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- draw.io

def style(**kw):
    return "".join(f"{k}={v};" for k, v in kw.items())


def font_style(size, weight, color, align="center"):
    return style(fontFamily=FONT, fontSize=size, fontStyle=1 if weight >= 700 else 0, fontColor=color,
                 align=align, verticalAlign="middle", spacing=0)


def vertex(id, value, st, x, y, w, h):
    return (f'<mxCell id="{id}" value={quoteattr(value)} style={quoteattr(st)} vertex="1" parent="1">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')


def to_drawio(fig, name=None):
    """name: the diagram's name in draw.io, "architecture <VERSION>" by default."""
    name = name or f"architecture {VERSION}"
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for item in fig.items:
        kind, id = item["kind"], item["id"]
        dash = style(dashed=1, dashPattern=item["dash"]) if item.get("dash") else ""
        if kind in ("rect", "ellipse"):
            shape = "ellipse;" if kind == "ellipse" else (
                style(rounded=1, absoluteArcSize=1, arcSize=2 * item["rx"]) if item["rx"] else style(rounded=0))
            value, label = "", ""
            if item.get("label"):
                text, size, weight, color = item["label"]
                value, label = escape(text), font_style(size, weight, color)
            st = shape + style(whiteSpace="wrap", html=1, fillColor=item["fill"], strokeColor=item["stroke"],
                               strokeWidth=item["sw"]) + dash + label
            cells.append(vertex(id, value, st, item["x"], item["y"], item["w"], item["h"]))
        elif kind == "text":
            html = ""
            for text, size, weight, dy in item["runs"]:
                piece = escape(text)
                if dy > 0:
                    piece = f'<sub style="font-size:{size}px;font-weight:{weight}">{piece}</sub>'
                elif size != item["size"] or weight != item["weight"]:
                    piece = f'<span style="font-size:{size}px;font-weight:{weight}">{piece}</span>'
                html += piece
            h = item["size"] * 1.6
            st = "text;html=1;whiteSpace=nowrap;" + style(strokeColor="none", fillColor="none") + \
                font_style(item["size"], item["weight"], item["color"], "left")
            if item["bg"]:
                st += style(labelBackgroundColor=item["bg"])
            cells.append(vertex(id, html, st, item["left"] - 2, item["y"] - h / 2, item["total"] + 8, h))
        elif kind == "path":
            pts = item["pts"]
            st = style(html=1, rounded=0, endArrow="block" if item["arrow"] else "none", endFill=1,
                       endSize=6 + item["sw"], strokeColor=item["stroke"], strokeWidth=item["sw"]) + dash
            ends = ""
            for end, ref, (px, py) in (("exit", item["src"], pts[0]), ("entry", item["dst"], pts[-1])):
                if ref:                 # attached: draw.io keeps the arrow on the box when it moves
                    box = fig.find(ref)
                    st += style(**{f"{end}X": round((px - box["x"]) / box["w"], 4),
                                   f"{end}Y": round((py - box["y"]) / box["h"], 4),
                                   f"{end}Dx": 0, f"{end}Dy": 0, f"{end}Perimeter": 0})
                    ends += f' {"source" if end == "exit" else "target"}="{ref}"'
            inner = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
            cells.append(f'<mxCell id="{id}" style={quoteattr(st)} edge="1" parent="1"{ends}>'
                         f'<mxGeometry relative="1" as="geometry">'
                         f'<mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/>'
                         f'<mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>'
                         + (f'<Array as="points">{inner}</Array>' if inner else "")
                         + '</mxGeometry></mxCell>')
        elif kind == "icon":
            svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="34" height="34" viewBox="0 0 34 34">'
                   + "".join(shape_svg(tag, attrs)
                             for tag, attrs in icon_shapes(item["name"], item["color"], item["light"]))
                   + "</svg>")
            data = base64.b64encode(svg.encode()).decode()
            st = style(shape="image", html=1, imageAspect=0, aspect="fixed", image=f"data:image/svg+xml,{data}")
            cells.append(vertex(id, "", st, item["x"], item["y"], item["s"], item["s"]))
    model = (f'<mxGraphModel dx="{fig.w}" dy="{fig.h}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
             f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{fig.w}" pageHeight="{fig.h}" math="0" shadow="0" '
             f'background="#FFFFFF"><root>' + "".join(cells) + "</root></mxGraphModel>")
    return ('<mxfile host="app.diagrams.net" type="device">'
            f'<diagram id="{name.replace(" ", "-")}" name="{name}">{model}</diagram></mxfile>\n')


# ---------------------------------------------------------------- the figure

def panel(f, x, w, number, icon, title, y=70, h=454):
    f.rect(x, y, w, h, 22, PANEL, LINE, 1.5)
    f.rect(x + 18, y + 16, 34, 34, 8, INK, INK, 1, label=(str(number), 21, 700, "#FFFFFF"))
    f.icon(icon, x + 62, y + 16)
    f.text(x + 108, y + 33, title, 25, 700, INK, "start")


def claim_chip(f, x, y, name, color=MID, fill="#FFFFFF", w=120):
    id = f.rect(x, y, w, 28, 9, fill, color, 1.5)
    f.text(x + 14, y + 14, name, 17, 400, color, "start")
    f.path([(x + 46, y + 10), (x + w - 14, y + 10)], color, 1.6, arrow=False)
    f.path([(x + 46, y + 19), (x + w - 34, y + 19)], color, 1.2, arrow=False)
    return id


def build():
    """The figure. The example is one record: claims c1-c5, aspects a1-a3; c1 is a "1" (clear
    support in d2, answers a1), c2 a "4" (unclear support in d4, answers a2), c3 a "3", c4 a "2"
    (supported, answers no aspect), c5 has no evidence; a3 has no fact, so the target names it."""
    f = Fig()
    bridges = []        # arrows between steps, drawn last so no panel covers them
    f.path([(30, 58), (30, 46), (1810, 46), (1810, 58)], LINE, 1.5, arrow=False)
    f.text(920, 46, "Offline labelling: Qwen2.5-32B + NLI (TRUE, DeBERTa-v3)", 16, 400, SOFT, bg="#FFFFFF")

    # 1 Decompose: claims from the reference answer and the positive response, aspects from q alone
    panel(f, 30, 340, 1, "split", "Decompose")
    f.rect(46, 142, 120, 282, 14, "#F5EEE7", "none", 1)
    q = f.rect(60, 156, 92, 50, 10, "#FFFFFF", MID, 1.6, label=("q", 24, 700, INK))
    for dx in (12, 6, 0):
        f.rect(60 + dx, 230 - dx, 86, 70, 8, "#FFFFFF", MID, 1.5)
    f.text(103, 265, "D", 24, 700, INK)
    y = f.rect(60, 338, 92, 68, 10, "#FFFFFF", MID, 1.6)
    f.text(106, 372, [("y", 20, 700, 0), ("ref", 13, 400, 6), (", y⁺", 20, 700, 0)], 20, 700, INK)
    f.text(290, 146, "Aspects", 20, 700, INK)
    aspects = [f.ellipse(248 + 42 * i, 181, 17, "#FFFFFF", MID, 1.5, label=(f"a{i + 1}", 15, 400, INK))
               for i in range(3)]
    f.path([(152, 181), (229, 181)], MID, 2, src=q, dst=aspects[0])
    f.text(290, 262, "Claims", 20, 700, INK)
    chips = [claim_chip(f, 230, 286 + 36 * i, f"c{i + 1}") for i in range(5)]
    f.path([(152, 372), (228, 372)], MID, 2, src=y, dst=chips[2])
    bridges.append([(372, 300), (408, 300)])

    # 2 Diagnose: three gates per claim, then a label
    panel(f, 410, 600, 2, "magnifier", "Diagnose")
    f.rect(428, 132, 372, 174, 14, "#FFFFFF", LINE, 1.4)
    f.text(446, 156, "Evidence support", 20, 700, INK, "start")
    f.text(446, 182, "claim × document", 15, 400, SOFT, "start")
    f.text(446, 220, "+  supported", 15, 700, RED, "start")
    f.text(446, 246, "?  unclear", 15, 700, AMB, "start")
    f.text(446, 272, "−  contradicted", 15, 700, ROSE, "start")
    marks = {(0, 1): ("+", RED, RED_BG), (1, 3): ("?", AMB, AMB_BG), (2, 0): ("−", ROSE, ROSE_BG),
             (3, 4): ("+", RED, RED_BG)}
    for i in range(5):
        f.text(666 + 26 * i, 150, f"d{i + 1}", 14, 400, SOFT)
        f.text(640, 176 + 26 * i, f"c{i + 1}", 14, 700, INK)
        for j in range(5):
            symbol, color, fill = marks.get((i, j), ("", LINE, "#FFFFFF"))
            f.rect(655 + 26 * j, 165 + 26 * i, 22, 22, 5, fill, color if symbol else "#E6D8CC", 1.1,
                   label=(symbol, 16, 700, color) if symbol else None)
    f.rect(428, 316, 372, 84, 14, "#FFFFFF", LINE, 1.4)
    f.text(446, 341, "Alignment", 20, 700, INK, "start")
    f.text(446, 367, "claim → aspect", 15, 400, SOFT, "start")
    for k, (name, hit) in enumerate((("c1", 0), ("c2", 1), ("c4", None))):
        yy = 334 + 24 * k
        f.text(640, yy, name, 14, 700, INK if hit is not None else SOFT)
        if hit is not None:
            f.path([(654, yy), (746, 334 + 24 * hit)], MID, 1.6, arrow=False)
        f.ellipse(758, yy, 10.5, "#FFFFFF", MID, 1.3, label=(f"a{k + 1}", 12, 400, INK))
    f.rect(428, 410, 372, 96, 14, AMB_BG, AMB, 1.4)
    f.text(446, 434, "Stability", 20, 700, AMB, "start")
    f.text(446, 460, "reword q, shuffle D", 15, 400, SOFT, "start")
    f.text(446, 484, "aspect hit unchanged?", 15, 400, SOFT, "start")
    for k, (qq, dd) in enumerate((("q′", "D′"), ("q″", "D″"))):
        x0 = 676 + 56 * k
        f.rect(x0, 424, 44, 28, 8, "#FFFFFF", AMB, 1.2, label=(qq, 16, 400, AMB))
        f.rect(x0, 462, 44, 28, 8, "#FFFFFF", AMB, 1.2, label=(dd, 16, 400, AMB))
    for mid in (219, 358, 458):
        f.path([(800, mid), (814, mid)], MID, 1.6, arrow=False)
    f.path([(814, 219), (814, 458)], MID, 1.6, arrow=False)
    f.path([(814, 268), (834, 268)], MID, 2)
    f.text(916, 152, "Labels", 20, 700, INK)
    for text, color, fill, top in (("①  sure", RED, RED_BG, 180), ("④  unsure", AMB, AMB_BG, 220)):
        f.rect(838, top, 156, 32, 16, fill, color, 1.5, label=(text, 17, 700, color))
    for text, top in (("②  off-aspect", 284), ("③  contradicted", 324), ("NE  no evidence", 364)):
        f.rect(838, top, 156, 32, 16, "#FFFFFF", LINE, 1.3, label=(text, 17, 400, SOFT))
    f.text(916, 414, "not written", 14, 400, SOFT)
    f.path([(994, 196), (1000, 196), (1000, 236), (994, 236)], MID, 1.6, arrow=False)
    bridges.append([(1000, 216), (1066, 216)])

    # 3 Construct targets: the facts per aspect, written, rechecked
    panel(f, 1050, 760, 3, "pencil", "Construct targets")
    pool = f.rect(1068, 132, 182, 252, 16, "#FFFFFF", LINE, 1.4)
    f.text(1159, 158, "Fact pool", 20, 700, INK)
    for k, (a, c, color, fill) in enumerate((("a1", "c1", RED, RED_BG), ("a2", "c2", AMB, AMB_BG),
                                             ("a3", None, LINE, "#FFFFFF"))):
        yy = 206 + 48 * k
        f.ellipse(1098, yy, 15, "#FFFFFF", MID, 1.4, dash=None if c else "4 3", label=(a, 14, 400, INK))
        f.path([(1113, yy), (1140, yy)], MID if c else LINE, 1.4, arrow=False)
        f.rect(1142, yy - 15, 90, 30, 9, fill, color, 1.4, dash=None if c else "4 3",
               label=(c, 16, 400, color) if c else ("—", 16, 400, SOFT))
    f.text(1159, 342, "all aspects empty", 14, 400, SOFT)
    f.text(1159, 362, "→ refuse", 14, 400, SOFT)
    write = f.rect(1284, 210, 100, 88, 24, "#F3ECE5", MID, 2, label=("Write", 22, 700, MID))
    recheck = f.rect(1418, 210, 110, 88, 24, CHECK_BG, CHECK, 2)
    f.text(1473, 244, "Recheck", 20, 700, CHECK)
    f.text(1473, 272, "3 gates", 14, 400, SOFT)
    target = f.rect(1562, 170, 230, 168, 18, "#FFFFFF", MID, 1.8)
    f.text(1580, 196, "Target y*", 20, 700, INK, "start")
    f.path([(1580, 216), (1774, 216)], LINE, 1.2, arrow=False)
    f.text(1580, 244, "c1 [2].", 17, 400, RED, "start")
    f.text(1580, 276, "c2 (uncertain) [4].", 17, 400, AMB, "start")
    f.text(1580, 308, "No answer … for: a3.", 17, 400, SOFT, "start")
    f.path([(1250, 254), (1282, 254)], MID, 2, src=pool, dst=write)
    f.path([(1384, 254), (1416, 254)], MID, 2, src=write, dst=recheck)
    f.path([(1528, 254), (1560, 254)], MID, 2, src=recheck, dst=target)
    bridges.append([(1792, 307), (1872, 307)])

    # 4 Learn (DPO goes below SFT once that stage is done)
    panel(f, 1850, 320, 4, "cap", "Learn")
    base = f.rect(1874, 140, 272, 66, 16, "#FFFFFF", MODEL, 1.8, label=("Llama-3-8B-Instruct", 18, 400, MODEL))
    sft = f.rect(1874, 262, 272, 90, 22, MODEL_BG, MODEL, 2.2)
    f.text(2010, 292, "SFT", 26, 700, MODEL)
    f.text(2010, 327, "(q, D) → y*", 19, 400, INK)
    f.path([(2010, 206), (2010, 260)], MODEL, 2, src=base, dst=sft)

    # Inference
    f.rect(30, 548, 2140, 172, 22, PANEL, LINE, 1.5)
    f.icon("chat", 48, 564)
    f.text(94, 581, "Inference", 24, 700, INK, "start")
    new = f.rect(250, 620, 180, 64, 12, "#FFFFFF", MID, 1.6, label=("New q + D", 22, 400, INK))
    tuned = f.rect(520, 608, 240, 88, 22, MODEL_BG, MODEL, 2.2, label=("Tuned LLM", 25, 700, MODEL))
    kinds = (("cited [i]", RED, RED_BG, None), ("(uncertain)", AMB, AMB_BG, None),
             ("No answer … for: aspect", SOFT, "#F3ECE5", None), ("refusal", SOFT, "#FFFFFF", "5 4"))
    x = 876 + width("Grounded answer", 22, 700) + 34
    end = x + sum(width(k[0], 18, 400) + 40 for k in kinds) + 22 * (len(kinds) - 1) + 26
    answer = f.rect(850, 608, end - 850, 88, 18, "#FFFFFF", LINE, 1.5)
    f.text(876, 652, "Grounded answer", 22, 700, INK, "start")
    for text, color, fill, dash in kinds:
        w = width(text, 18, 400) + 40
        f.rect(x, 634, w, 36, 18, fill, color, 1.4, dash=dash, label=(text, 18, 400, color))
        x += w + 22
    f.path([(430, 652), (518, 652)], MID, 2.4, src=new, dst=tuned)
    f.path([(760, 652), (848, 652)], MID, 2.4, src=tuned, dst=answer)
    f.path([(2010, 352), (2010, 536), (640, 536), (640, 606)], MODEL, 1.8, dash="10 7", src=sft, dst=tuned)

    for pts in bridges:
        f.path(pts, MID, 3)
    return f


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=os.path.relpath(os.path.join(HERE, "..")), help="default: docs/")
    parser.add_argument("--png", help="also draw a PNG preview here (svg_render.py)")
    parser.add_argument("--force", action="store_true", help="overwrite this version's files")
    args = parser.parse_args(argv)
    stem = os.path.join(args.out_dir, f"{NAME}_{VERSION}")
    paths = [stem + ".svg", stem + ".drawio"]
    existing = [path for path in paths if os.path.exists(path)]
    if existing and not args.force:
        for path in existing:
            print(f"ERROR: {path} 已经存在；改了图就把 VERSION 加一，确实要覆盖这一版就加 --force", file=sys.stderr)
        return 1
    fig = build()
    for path, text in zip(paths, (to_svg(fig), to_drawio(fig))):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
        print(f"写好 {path}")
    for a, b in overlaps(fig):
        print(f"WARNING: 文字重叠：{a!r} 和 {b!r}", file=sys.stderr)
    if args.png:
        svg_render.render(paths[0], args.png)
        print(f"预览 {args.png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
