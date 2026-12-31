"""Draw paired full-suffix estimates on the new cohort with a shared vertical scale."""
import csv
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from typefaces import HERE, SUPPLEMENT

MODELS = (('q27', 'Qwen3.8-27B', 51),
          ('q4', 'Qwen3-4B', 24),
          ('l8', 'Llama-3.1-8B-Instruct', 16))
INK, SLATE, GRID, SHADE, TEAL, RUST, WHITE = map(
    HexColor, ('#132F45', '#465E70', '#CBD8E0', '#E2EBF0', '#006F69', '#AA4222', '#FFFFFF'))


def estimates(model, primary):
    folder = SUPPLEMENT / 'fixed' / 'results'
    if not (folder / f'payload_ci_{model}.csv').is_file():
        folder = HERE.parents[2] / 'phase4' / 'results'
    values = {}
    for source, metric, name in (('payload', 'primary_pp', 'T'), ('cycles', 'D', 'D')):
        with (folder / f'{source}_ci_{model}.csv').open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if (r['contrast'], r['scope'], r['measure']) != ('level', 'all', metric):
                    continue
                if name == 'T':
                    if (r['mode'], r['subset'], r['donor']) != ('token', 'pooled', 'cycle'):
                        continue
                    assert r['model'] == model and int(r['n']) == 4608
                elif r['family'] != 'pooled':
                    continue
                else:
                    assert r['unit'] == 'pp'
                key = name, int(r['layer'])
                mean, lo, hi = [float(r[k]) for k in ('mean', 'lo', 'hi')]
                assert key not in values and 0 <= lo <= mean <= hi <= 12
                values[key] = mean, lo, hi
    assert set(values) == {(name, b) for name in 'TD' for b in range(primary-1, primary+3)}
    return values


def text(x, y, message, size=8.5, color=INK, bold=False, anchor='left'):
    page.setFont('SansBd' if bold else 'Sans', size)
    page.setFillColor(color)
    draw = dict(left=page.drawString, center=page.drawCentredString, right=page.drawRightString)
    draw[anchor](x, y - .33*size, str(message))


def line(x, y, tx, ty, color, width=.55):
    page.setStrokeColor(color)
    page.setLineWidth(width)
    page.line(x, y, tx, ty)


def shade(x, y, width, height):
    page.setFillColor(SHADE)
    page.rect(x, y, width, height, stroke=0, fill=1)


def curve(points, color, square):
    if square:
        page.setDash([3.1, 2.0])
    for (x, y), (xx, yy) in zip(points, points[1:]):
        line(x, y, xx, yy, color, 1.27)
    page.setDash()


def marker(x, y, color, square):
    page.setStrokeColor(color)
    page.setFillColor(WHITE)
    page.setLineWidth(1.08)
    if square:
        page.rect(x-1.85, y-1.85, 3.7, 3.7, stroke=1, fill=1)
    else:
        page.circle(x, y, 2.12, stroke=1, fill=1)


def interval(x, lo, hi, color):
    if hi > lo:
        line(x, lo, x, hi, color, .88)
        for y in (lo, hi):
            line(x-1.6, y, x+1.6, y, color, .86)


def panel(index, model, title, primary):
    data = estimates(model, primary)
    left = 11 + index*161
    x_axis = left+14
    def xcoord(block):
        return x_axis + 13 + 36*(block-primary+1)
    def ycoord(v):
        return 35 + 8.12*v
    text(left+1, 151, 'ABC'[index], 10, INK, True)
    text(left+15, 151, title, 9.8, INK, True)
    line(left+1, 143.6, left+148, 143.6, GRID)
    shade(xcoord(primary)-11.5, 30, 23, 107)
    for tick in range(0, 13, 3):
        y = ycoord(tick)
        text(x_axis-4, y, tick, 8.3, SLATE, anchor='right')
        line(x_axis, y, x_axis+134, y, SLATE if tick==0 else GRID, .56)
    layers = range(primary-1, primary+3)
    for block in layers:
        chosen = block == primary
        text(xcoord(block), 22, 'L'+str(block), 8.7, INK if chosen else SLATE, chosen, 'center')
    traces = []
    # Separate markers symmetrically about a single categorical block position.
    for name, color, offset in [('T', TEAL, -3.5), ('D', RUST, 3.5)]:
        trace = [(xcoord(b)+offset, *map(ycoord, data[name,b])) for b in layers]
        curve([(x,y) for x,y,lo,hi in trace], color, name=='D')
        traces.append((trace, color, name=='D'))
    for trace, color, square in traces:
        for x,y,lo,hi in trace:
            marker(x,y,color,square)
            interval(x,lo,hi,color)


def legend():
    for x, title, color, square in [(63,'Strict tracking T',TEAL,False),
                                    (168,'Cycle contrast D',RUST,True)]:
        curve([(x-8,6.5),(x+8,6.5)],color,square)
        marker(x,6.5,color,square)
        text(x+13,6.5,title,8.7,color,True)
    interval(273,2.7,10.3,SLATE)
    text(280,6.5,'95% interval',8.6,SLATE)
    shade(356,2,10,9)
    text(371,6.5,'Prespecified block',8.6,SLATE)


if __name__ == '__main__':
    page = Canvas(str(HERE / 'fixedprofile.pdf'), pagesize=(486, 159),
                  invariant=1, initialFontName='Sans')
    page.setTitle('Full-suffix interventions across three models')
    page.setAuthor('Anonymous')
    page.setLineCap(1)
    page.setLineJoin(1)
    page.saveState()
    page.translate(5.5, 83)
    page.rotate(90)
    text(0, 0, 'Percentage points', 8.7, SLATE, anchor='center')
    page.restoreState()
    for i, args in enumerate(MODELS):
        panel(i, *args)
    legend()
    page.save()
