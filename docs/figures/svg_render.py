"""Text widths, PNG previews and PDFs for the figures in docs/, through the system's cairo and pango.

    python docs/figures/svg_render.py docs/atomic_claims_架构图_v5.svg preview.png [--scale 0.8]
    python docs/figures/svg_render.py docs/atomic_claims_架构图_v5.svg paper/figures/architecture_v5.pdf

Only the SVG that architecture.py writes is understood: rect, polyline, polygon, ellipse, line and
text (no transforms, paths or tspans). The libraries are the C ones (libcairo, libpango,
libpangocairo, libgobject), loaded with ctypes the first time they are needed, so no Python package is
installed for them; text is set in DejaVu Sans, the first font of the figures' font list.
"""
import argparse
import ctypes
import ctypes.util
import json
import math
import re
import sys
import xml.etree.ElementTree as ET

NS = "{http://www.w3.org/2000/svg}"
FONT = "DejaVu Sans"
LIBRARIES = {"cairo": ("libcairo.so.2", "cairo"), "pango": ("libpango-1.0.so.0", "pango-1.0"),
             "pangocairo": ("libpangocairo-1.0.so.0", "pangocairo-1.0"),
             "gobject": ("libgobject-2.0.so.0", "gobject-2.0")}

_libs = {}
_widths = {}


def _load(name):
    filename, short = LIBRARIES[name]
    try:
        return ctypes.CDLL(filename)
    except OSError:
        found = ctypes.util.find_library(short)
        if not found:
            raise RuntimeError(f"找不到 {filename}：画图要用系统的 cairo 和 pango") from None
        return ctypes.CDLL(found)


def libs():
    """(cairo, pango, pangocairo, gobject), with the signatures this module calls."""
    if _libs:
        return _libs["all"]
    cairo, pango, pc, gobj = (_load(name) for name in LIBRARIES)
    P, D, I = ctypes.c_void_p, ctypes.c_double, ctypes.c_int
    for lib, name, res, args in [
            (cairo, "cairo_image_surface_create", P, [I, I, I]), (cairo, "cairo_create", P, [P]),
            (cairo, "cairo_scale", None, [P, D, D]), (cairo, "cairo_translate", None, [P, D, D]),
            (cairo, "cairo_set_source_rgba", None, [P, D, D, D, D]), (cairo, "cairo_new_path", None, [P]),
            (cairo, "cairo_move_to", None, [P, D, D]), (cairo, "cairo_line_to", None, [P, D, D]),
            (cairo, "cairo_close_path", None, [P]), (cairo, "cairo_arc", None, [P, D, D, D, D, D]),
            (cairo, "cairo_rectangle", None, [P, D, D, D, D]),
            (cairo, "cairo_set_line_width", None, [P, D]), (cairo, "cairo_set_line_join", None, [P, I]),
            (cairo, "cairo_set_line_cap", None, [P, I]), (cairo, "cairo_fill_preserve", None, [P]),
            (cairo, "cairo_stroke", None, [P]), (cairo, "cairo_set_dash", None, [P, ctypes.POINTER(D), I, D]),
            (cairo, "cairo_save", None, [P]), (cairo, "cairo_restore", None, [P]),
            (cairo, "cairo_destroy", None, [P]), (cairo, "cairo_surface_destroy", None, [P]),
            (cairo, "cairo_surface_write_to_png", I, [P, ctypes.c_char_p]),
            (cairo, "cairo_pdf_surface_create", P, [ctypes.c_char_p, D, D]),
            (cairo, "cairo_svg_surface_create", P, [ctypes.c_char_p, D, D]),
            (pc, "pango_cairo_create_layout", P, [P]), (pc, "pango_cairo_show_layout", None, [P, P]),
            (pango, "pango_font_description_from_string", P, [ctypes.c_char_p]),
            (pango, "pango_font_description_set_absolute_size", None, [P, D]),
            (pango, "pango_font_description_set_weight", None, [P, I]),
            (pango, "pango_font_description_free", None, [P]),
            (pango, "pango_layout_set_font_description", None, [P, P]),
            (pango, "pango_layout_set_text", None, [P, ctypes.c_char_p, I]),
            (pango, "pango_layout_get_pixel_size", None, [P, ctypes.POINTER(I), ctypes.POINTER(I)]),
            (pango, "pango_layout_get_baseline", I, [P]), (gobj, "g_object_unref", None, [P])]:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    _libs["all"] = (cairo, pango, pc, gobj)
    return _libs["all"]


def _layout(cr, text, size, weight):
    cairo, pango, pc, gobj = libs()
    desc = pango.pango_font_description_from_string(FONT.encode())
    pango.pango_font_description_set_absolute_size(desc, size * 1024)
    pango.pango_font_description_set_weight(desc, int(weight))
    layout = pc.pango_cairo_create_layout(cr)
    pango.pango_layout_set_font_description(layout, desc)
    pango.pango_font_description_free(desc)
    pango.pango_layout_set_text(layout, text.encode(), -1)
    w, h = ctypes.c_int(), ctypes.c_int()
    pango.pango_layout_get_pixel_size(layout, ctypes.byref(w), ctypes.byref(h))
    return layout, w.value, pango.pango_layout_get_baseline(layout) / 1024


def text_width(text, size, weight=400):
    """Width in px of one line of text."""
    key = (FONT, text, size, weight)           # the font too: one process may measure in two fonts
    if key not in _widths:
        cairo, _, _, gobj = libs()
        surface = cairo.cairo_image_surface_create(0, 1, 1)
        cr = cairo.cairo_create(surface)
        layout, w, _ = _layout(cr, text, size, weight)
        gobj.g_object_unref(layout)
        cairo.cairo_destroy(cr)
        cairo.cairo_surface_destroy(surface)
        _widths[key] = w
    return _widths[key]


def _color(value):
    if not value or value == "none":
        return None
    value = {"white": "#FFFFFF", "black": "#000000"}.get(value.strip(), value.strip()).lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _paint(cr, el, default_fill="black"):
    cairo = libs()[0]
    fill, stroke = _color(el.get("fill", default_fill)), _color(el.get("stroke"))
    if fill:
        cairo.cairo_set_source_rgba(cr, *fill, 1)
        cairo.cairo_fill_preserve(cr)
    if stroke:
        cairo.cairo_set_source_rgba(cr, *stroke, 1)
        cairo.cairo_set_line_width(cr, float(el.get("stroke-width", 1)))
        cairo.cairo_set_line_join(cr, 1)
        cairo.cairo_set_line_cap(cr, 1 if el.get("stroke-linecap") == "round" else 0)
        dash = el.get("stroke-dasharray")
        if dash and dash != "none":
            values = [float(v) for v in re.split(r"[ ,]+", dash.strip())]
            cairo.cairo_set_dash(cr, (ctypes.c_double * len(values))(*values), len(values), 0)
        cairo.cairo_stroke(cr)
        cairo.cairo_set_dash(cr, None, 0, 0)
    cairo.cairo_new_path(cr)


def _rounded(cr, x, y, w, h, r):
    cairo = libs()[0]
    r = min(r, w / 2, h / 2)
    cairo.cairo_new_path(cr)
    if r <= 0:
        cairo.cairo_rectangle(cr, x, y, w, h)
        return
    cairo.cairo_arc(cr, x + w - r, y + r, r, -math.pi / 2, 0)
    cairo.cairo_arc(cr, x + w - r, y + h - r, r, 0, math.pi / 2)
    cairo.cairo_arc(cr, x + r, y + h - r, r, math.pi / 2, math.pi)
    cairo.cairo_arc(cr, x + r, y + r, r, math.pi, 3 * math.pi / 2)
    cairo.cairo_close_path(cr)


def _text(cr, el, boxes):
    cairo, _, pc, gobj = libs()
    content = "".join(el.itertext())
    if not content:
        return
    size = float(el.get("font-size", 16))
    weight = el.get("font-weight", "400")
    layout, w, baseline = _layout(cr, content, size, 700 if weight == "bold" else int(weight))
    x, y = float(el.get("x", 0)), float(el.get("y", 0))
    anchor = el.get("text-anchor", "start")
    left = x - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
    # dominant-baseline="central": the baseline sits about a third of the size below y, as in browsers
    top = y - baseline + (size * 0.36 if el.get("dominant-baseline") == "central" else 0)
    cairo.cairo_set_source_rgba(cr, *(_color(el.get("fill", "black")) or (0, 0, 0)), 1)
    cairo.cairo_move_to(cr, left, top)
    pc.pango_cairo_show_layout(cr, layout)
    cairo.cairo_new_path(cr)
    gobj.g_object_unref(layout)
    boxes.append({"text": content, "x0": round(left, 1), "x1": round(left + w, 1),
                  "y0": round(top + baseline - size * 0.76, 1), "y1": round(top + baseline + size * 0.22, 1)})


def _draw(cr, el, boxes):
    cairo = libs()[0]
    tag = el.tag.replace(NS, "")
    if tag in ("svg", "g"):
        for child in el:
            _draw(cr, child, boxes)
    elif tag == "rect":
        _rounded(cr, float(el.get("x", 0)), float(el.get("y", 0)), float(el.get("width")),
                 float(el.get("height")), float(el.get("rx", 0)))
        _paint(cr, el)
    elif tag in ("polyline", "polygon"):
        nums = [float(v) for v in re.split(r"[ ,]+", el.get("points").strip())]
        cairo.cairo_new_path(cr)
        cairo.cairo_move_to(cr, nums[0], nums[1])
        for i in range(2, len(nums), 2):
            cairo.cairo_line_to(cr, nums[i], nums[i + 1])
        if tag == "polygon":
            cairo.cairo_close_path(cr)
        _paint(cr, el, "none" if tag == "polyline" else "black")
    elif tag == "line":
        cairo.cairo_new_path(cr)
        cairo.cairo_move_to(cr, float(el.get("x1")), float(el.get("y1")))
        cairo.cairo_line_to(cr, float(el.get("x2")), float(el.get("y2")))
        _paint(cr, el, "none")
    elif tag in ("ellipse", "circle"):
        rx, ry = float(el.get("rx", el.get("r", 0))), float(el.get("ry", el.get("r", 0)))
        cairo.cairo_save(cr)
        cairo.cairo_translate(cr, float(el.get("cx")), float(el.get("cy")))
        cairo.cairo_scale(cr, rx, ry)
        cairo.cairo_new_path(cr)
        cairo.cairo_arc(cr, 0, 0, 1, 0, 2 * math.pi)
        cairo.cairo_restore(cr)
        _paint(cr, el)
    elif tag == "text":
        _text(cr, el, boxes)


def render(svg_path, out_path, scale=1.0):
    """Draw the SVG into a PNG, a PDF (vector, fonts embedded) when out_path ends in .pdf, or an SVG whose
    text is drawn as glyph outlines when it ends in .svg (it then looks the same wherever it is opened, with or
    without the font); returns the box of every text, for overlap checks."""
    cairo = libs()[0]
    root = ET.parse(svg_path).getroot()
    w, h = float(root.get("width")), float(root.get("height"))
    vector = out_path.endswith((".pdf", ".svg"))
    if out_path.endswith(".svg"):
        surface = cairo.cairo_svg_surface_create(out_path.encode(), w * scale, h * scale)
    elif vector:
        surface = cairo.cairo_pdf_surface_create(out_path.encode(), w * scale, h * scale)
    else:
        surface = cairo.cairo_image_surface_create(0, int(w * scale), int(h * scale))
    cr = cairo.cairo_create(surface)
    cairo.cairo_scale(cr, scale, scale)
    boxes = []
    _draw(cr, root, boxes)
    if not vector:
        cairo.cairo_surface_write_to_png(surface, out_path.encode())
    cairo.cairo_destroy(cr)
    cairo.cairo_surface_destroy(surface)
    if out_path.endswith(".svg"):
        clip_backdrop(out_path)
    return boxes


BACKDROP = re.compile(r'<rect x="(-[0-9.]+)" y="(-[0-9.]+)" width="([0-9.]+)" height="([0-9.]+)"( fill="rgb\(100%, 100%, 100%\)"[^/]*)/>')


def clip_backdrop(path):
    """Trim the white backdrop cairo's SVG surface writes for a fill of the whole page: it paints it 10% beyond
    every edge, so tools that crop to the drawing (svg.sty's default, Inkscape -D) leave a white margin round the
    figure. The rectangle is cut back to the page; nothing inside the page changes. Returns how many it trimmed."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    root = ET.fromstring(text.encode("utf-8"))
    w, h = (float(root.get(k)) for k in ("width", "height"))

    def page(m):
        x, y, rw, rh = (float(v) for v in m.groups()[:4])
        if x < 0 and y < 0 and x + rw > w and y + rh > h:
            return f'<rect x="0" y="0" width="{w:g}" height="{h:g}"{m.group(5)}/>'
        return m.group(0)
    clipped, n = BACKDROP.subn(page, text)
    if clipped != text:
        with open(path, "w", encoding="utf-8") as f:
            f.write(clipped)
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("svg")
    parser.add_argument("out", help="a .png, a .pdf, or an .svg with the text outlined")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--boxes", help="also write the text boxes to this JSON file")
    args = parser.parse_args(argv)
    boxes = render(args.svg, args.out, args.scale)
    if args.boxes:
        with open(args.boxes, "w", encoding="utf-8") as f:
            json.dump(boxes, f, ensure_ascii=False, indent=1)
    print(f"{args.out}：{len(boxes)} 段文字")
    return 0


if __name__ == "__main__":
    sys.exit(main())
