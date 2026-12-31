"""Interaction plots for three outcomes in the crossed table-order study."""
import csv
import sys
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
import fixedprofile as fp
from fixedprofile import HERE, SUPPLEMENT, INK, TEAL, SLATE, RUST, GRID, WHITE, line, text

MODELS = [('q27', 'Qwen 27B'), ('q4', 'Qwen 4B'), ('l8', 'Llama 8B')]
PANELS = ['Row contrast X (pp)', 'All 14 checks (%)', 'Same-task accuracy (%)']
ORDERS = ['PQ', 'QP']
DONORS = [(0, TEAL), (1, RUST)]


def read(root):
    def rows(name):
        with (root / name).open(encoding='utf8', newline='') as f:
            return list(csv.DictReader(f))

    data = {}
    for r in rows('cells6.csv'):
        if (r['donor'], r['family'], r['sample'], r['edit']) != ('tie', 'pooled', 'all', 'novel'):
            continue
        assert int(r['n']) == 9216 and int(r['units']) == 2304
        key = (r['model'], r['cell'])
        assert key not in data
        data[key] = [float(r['X_pp']), float(r['coherent14_pct'])]
    for r in rows('compatible6.csv'):
        if (r['sample'], r['measure']) == ('all', 'original_correct'):
            data[r['model'], r['cell']].append(float(r['percent']))
    assert len(data) == 12 and all(len(a) == 3 and min(a) >= 0 and max(a) <= 100
                                   for a in data.values())
    return data


def stroke(x, y, x2, y2, donor, color):
    p = fp.page
    if donor:
        p.setDash([3, 2])
    line(x, y, x2, y2, color, 1.25)
    p.setDash()


def point(x, y, donor, color):
    p = fp.page
    p.setStrokeColor(color)
    p.setLineWidth(.94)
    p.setFillColor(WHITE if donor else color)
    if donor:
        p.rect(x-1.40, y-1.40, 2.80, 2.80, stroke=1, fill=1)
    else:
        p.circle(x, y, 1.42, stroke=0, fill=1)


def draw(data):
    fp.page = p = Canvas(str(HERE / 'order.pdf'), pagesize=(486, 154),
                         invariant=1, initialFontName='Sans')
    p.setAuthor('Anonymous')
    p.setTitle('Donor and recipient order in shared-rule transfers')
    p.setLineCap(1)

    def y(v):
        return 37 + .734 * v

    for tick in range(0, 101, 25):
        text(14, y(tick), tick, 7.8, SLATE, anchor='right')
    for j, title in enumerate(PANELS):
        left = 17.5 + j*158
        text(left, 147, 'ABC'[j], 10.4, INK, True)
        text(left+75.5, 147, title, 9.8, INK, True, 'center')
        line(left, 138.8, left+151, 138.8, GRID)
        for i, (m, model) in enumerate(MODELS):
            mid = left + 24.5 + i*51
            text(mid, 129, model, 8.4, INK, True, 'center')
            for tick in range(0, 101, 25):
                line(mid-23, y(tick), mid+23, y(tick), GRID, .48)
            for r, order in enumerate(ORDERS):
                text(mid+(-9 if r == 0 else 12), 18.5, order, 8.1, SLATE, True, 'center')
            series = []
            for d, color in DONORS:
                pts = []
                for r in range(2):
                    val = data[m, str(d)+str(r)][j]
                    x = mid+(-9 if r == 0 else 12)
                    pts.append((x, y(val), val))
                stroke(*pts[0][:2], *pts[1][:2], d, color)
                series.append((d, color, pts))
            for d, color, pts in series:
                for r, (x, py, val) in enumerate(pts):
                    point(x, py, d, color)
                    above = d == 1 if j < 2 else d == r
                    label = f'{val:.1f}' if 0 < val < 100 else f'{val:.0f}'
                    ly = py + (7.2 if above else -7.2)
                    lx = x
                    if r == 0 and d == 1:
                        lx -= (7.7, 5.1, 5)[j]
                    if j == 0 and r == 1 and d == 0:
                        lx += 2.5
                        ly -= 1.5
                    w = stringWidth(label, 'SansBd', 8.05)
                    p.setFillColor(WHITE)
                    p.rect(lx-w/2-.6, ly-3.2, w+1.2, 6.8, fill=1, stroke=0)
                    text(lx, ly, label, 8.05, color, True, 'center')

    text(31, 5, 'Recipient order on horizontal axis', 8.6, SLATE)
    for d, x, label in [(0, 201, 'Donor PQ (packages first)'),
                        (1, 348, 'Donor QP (exits first)')]:
        color = DONORS[d][1]
        stroke(x-8, 5, x+8, 5, d, color)
        point(x, 5, d, color)
        text(x+13, 5, label, 8.6, color, True)
    p.save()


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else SUPPLEMENT / 'order6' / 'phase6' / 'results'
    draw(read(root))
