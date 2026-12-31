"""Cycle donors in the eight-exit study, full suffix, 4,608 pairs per block.

Use the same CSV reader as the appendix profiles. The horizontal coordinate
is categorical. Markers are offset within each block to expose equal values.
"""
from pathlib import Path
import sys
from reportlab.pdfgen.canvas import Canvas
import fixedprofile as fp
from fixedprofile import HERE, SUPPLEMENT, MODELS, INK, SLATE, TEAL, RUST, GRID, WHITE
from fixedprofile import text, line, shade
from ungated import read


# Model, name in legend, color, dash pattern and offsets in the two panels (pt).
STYLES = (
    ('q27', 'Qwen 27B', TEAL, (),        (-6, -1.35)),
    ('q4',  'Qwen 4B',  RUST, (3, 2),    (6, 0)),
    ('l8',  'Llama 8B', INK,  (.8, 2.2), (0, 1.35)),
)
BLOCK = {model: primary for model, _, primary in MODELS}


def symbol(model, x, y, color):
    p = fp.page
    p.setLineWidth(1)
    p.setFillColor(WHITE)
    p.setStrokeColor(color)
    if model == 'q27':
        p.setFillColor(color)
        p.circle(x, y, 2.15, fill=1, stroke=0)
    elif model == 'q4':
        p.rect(x-1.75, y-1.75, 3.5, 3.5, fill=1, stroke=1)
    else:
        tri = p.beginPath()
        tri.moveTo(x, y+2.3)
        tri.lineTo(x-2.05, y-1.65)
        tri.lineTo(x+2.05, y-1.65)
        tri.close()
        p.drawPath(tri, stroke=1, fill=1)


def trace(points, color, dash):
    p = fp.page
    path = p.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    p.setStrokeColor(color)
    p.setLineWidth(1.3)
    p.setDash(list(dash))
    p.drawPath(path, stroke=1, fill=0)
    p.setDash()


def panel(data, start, field, title, ticks, unit):
    bottom = 35
    xs = [start+10+26*i for i in range(4)]
    text(start+49, 116, title, 9.2, INK, True, anchor='center')
    shade(xs[1]-10, bottom-3.4, 20, 75.5)
    for tick in ticks:
        y = bottom+unit*tick
        line(start, y, start+98, y, SLATE if tick == 0 else GRID, .48)
        text(start-3, y, tick, 8.1, SLATE, anchor='right')
    for x, label in zip(xs, ('L-1', 'L', 'L+1', 'L+2')):
        text(x, 23, label, 8.3, INK if label == 'L' else SLATE, label == 'L', 'center')
    symbols = []
    for model, _, color, dash, shifts in STYLES:
        points = []
        for offset, x in enumerate(xs, -1):
            value, lo, hi = data[model, BLOCK[model]+offset, 'cycle', field]
            assert lo <= value <= hi and 0 <= value*unit < 70
            point = x+shifts[int(field == 'margin')], bottom+value*unit
            points.append(point)
            symbols.append((model, *point, color))
        trace(points, color, dash)
    for spec in symbols:
        symbol(*spec)


def draw(data):
    fp.page = Canvas(str(HERE/'layerbrief.pdf'), pagesize=(234, 123),
                     invariant=1, initialFontName='Sans')
    fp.page.setTitle('Eight-exit cycle transfers across blocks')
    fp.page.setAuthor('Anonymous')
    fp.page.setLineCap(1)
    fp.page.setLineJoin(1)
    panel(data, 14, 'hit_pp', 'Winner X (pp)', (0, 3, 6, 9, 12), 5.85)
    panel(data, 134, 'margin', 'Margin X (logits)', (0, 1, 2, 3), 22.0)
    line(0, 15, 234, 15, GRID)
    for x, (model, name, color, dash, _) in zip((16, 96, 173), STYLES):
        trace([(x-8.5, 6.5), (x+8.5, 6.5)], color, dash)
        symbol(model, x, 6.5, color)
        text(x+12, 6.5, name, 8.4, color, True)
    fp.page.save()


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SUPPLEMENT/'fixed/results/ungated.csv'
    draw(read(path))
