"""Render the paired three-cycle predictions and answer-changing controls."""
import csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from typefaces import HERE, SUPPLEMENT


def estimates():
    source = SUPPLEMENT / 'cycles' / 'expected' / 'estimates.csv'
    rows = {}
    with source.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if (r['family'], r['contrast']) != ('pooled', 'level'):
                continue
            if r['measure'] not in ('room', 'rule', 'P_only', 'Q_only'):
                continue
            key = (r['scope'], r['measure'], int(r['layer']))
            mean, lo, hi = (float(r[k]) for k in ('mean', 'lo', 'hi'))
            assert r['unit'] == 'pp' and 0 <= lo <= mean <= hi <= 100
            assert key not in rows
            rows[key] = mean, lo, hi
    return rows


ink, slate, grid, teal, rust, white = map(
    HexColor, ('#132F45', '#465E70', '#CBD8E0', '#006F69', '#AA4222', '#FFFFFF'))
out = Canvas(str(HERE / 'direction.pdf'), pagesize=(486, 148),
             invariant=1, initialFontName='Sans')
out.setAuthor('Anonymous')
out.setTitle('Three-cycle predictions and controls in Qwen3.8-27B')
out.setLineCap(1)
out.setLineJoin(1)


def text(x, y, s, size=8.5, color=ink, bold=False, anchor='left'):
    out.setFont('SansBd' if bold else 'Sans', size)
    out.setFillColor(color)
    draw = dict(left=out.drawString, center=out.drawCentredString, right=out.drawRightString)
    draw[anchor](x, y-.33*size, str(s))


def line(x, y, xx, yy, color, width=.55):
    out.setStrokeColor(color)
    out.setLineWidth(width)
    out.line(x, y, xx, yy)


def series(xy, col, square):
    if square:
        out.setDash([3, 2])
    for (x, y), (xx, yy) in zip(xy, xy[1:]):
        line(x, y, xx, yy, col, 1.2)
    out.setDash()


def point(x, y, col, square):
    out.setLineWidth(1.15)
    out.setStrokeColor(col)
    out.setFillColor(white)
    if square:
        out.rect(x-2, y-2, 4, 4, fill=1, stroke=1)
    else:
        out.circle(x, y, 2.25, fill=1, stroke=1)


def interval(x, lo, hi, col):
    if lo < hi:
        line(x, lo, x, hi, col, 1.0)
        for y in (lo, hi):
            line(x-1.85, y, x+1.85, y, col, .85)


data = estimates()
for idx, (title, scope, keys, labels, scale) in enumerate([
        ('Last token, same answer', 'last', ('room', 'rule'), ('Donor room', 'Donor rule'), 10),
        ('Full suffix, same answer', 'all', ('room', 'rule'), ('Donor room', 'Donor rule'), 10),
        ('Full suffix, new answer', 'all', ('P_only', 'Q_only'), ('Change p only', 'Change q only'), 100)]):
    left = 165 * idx
    text(left+2, 141, 'ABC'[idx], 10, ink, True)
    text(left+16, 141, title, 9.5, ink, True)
    line(left+2, 133.5, left+155, 133.5, grid)
    def X(block):
        return left + 39 + 34.5*(block-50)
    def Y(v):
        return 20 + 88*v/scale
    for tick in range(0, scale+1, scale//5):
        y = Y(tick)
        text(left+23, y, str(tick)+'%', 8.4, slate, anchor='right')
        line(left+28, y, left+154.5, y, grid, .62)
    for block in range(50, 54):
        text(X(block), 6.6, 'L'+str(block), 8.6, slate, anchor='center')
    traces = []
    for j, (key, label, color, offset) in enumerate(zip(keys, labels, (teal, rust), (-4, 4))):
        xx = left + 7 + j*77
        series([(xx-5.5, 123), (xx+5.5, 123)], color, j)
        point(xx, 123, color, j)
        text(xx+9, 123, label, 8.5, color, True)
        trace = []
        for block in range(50, 54):
            mean, lo, hi = data[scope, key, block]
            assert hi <= scale
            trace.append((X(block)+offset, Y(mean), Y(lo), Y(hi)))
        series([(x, y) for x, y, _, _ in trace], color, j)
        traces.append((color, j, trace))
    for color, square, trace in traces:
        for x, y, lo, hi in trace:
            point(x, y, color, square)
            interval(x, lo, hi, color)

out.save()
