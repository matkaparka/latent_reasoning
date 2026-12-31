"""Within-cycle donor-by-row contrasts without the old-value requirement."""
import csv
import sys
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
import fixedprofile as fp
from fixedprofile import MODELS, HERE, SUPPLEMENT, INK, GRID, SLATE, TEAL, RUST
from fixedprofile import text, line, shade, curve, interval, marker

ROWS = [('hit_pp', 'Winner X (pp)', 133, 6.35, (0,3,6,9,12)),
        ('margin', 'Margin X (logits)', 39, 22.4, (0,1,2,3))]
SERIES = [('cycle', 'Cycle donor', TEAL, -3.5), ('unrelated', 'Unrelated donor', RUST, 3.5)]


def read(path):
    values = {}
    with path.open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f):
            if row['reference'] != 'opposite' or row['donor'] == 'original':
                continue
            gap = int(row['matched_hits'])-int(row['reference_hits'])
            assert abs(float(row['hit_pp']) - 100*gap/4608) < 1e-9
            assert abs(float(row['margin']) - float(row['replacement_logit'])
                       + float(row['gold_logit'])) < 1e-9
            for field, *_ in ROWS:
                key = row['model'], int(row['block']), row['donor'], field
                assert key not in values
                values[key] = tuple(float(row[field+k]) for k in ('','_lo','_hi'))
    assert len(values) == 48
    return values


def panel(col, model, title, primary):
    left = 11 + 161*col
    axis = left + 14
    blocks = range(primary-1,primary+3)
    def x(b):
        return axis + 13 + 36*(b-primary+1)

    text(left+1, 229, 'ABC'[col], 10, INK, True)
    text(left+15, 229, title, 9.8, INK, True)
    line(left+1,221,left+148,221,GRID)
    for b in blocks:
        text(x(b),22,'L'+str(b),8.7,INK if b==primary else SLATE,b==primary,'center')
    for field,label,base,unit,ticks in ROWS:
        if col==0:
            fp.page.saveState()
            fp.page.translate(5.5,base+36)
            fp.page.rotate(90)
            text(0,0,label,8.8,SLATE,anchor='center')
            fp.page.restoreState()
        shade(x(primary)-11.5,base-6,23,88)
        for t in ticks:
            y = base+unit*t
            text(axis-4,y,t,8.3,SLATE,anchor='right')
            line(axis,y,axis+134,y,SLATE if t==0 else GRID)
        traces = []
        for name,_,color,dx in SERIES:
            points = []
            for b in blocks:
                v,lo,hi = data[model,b,name,field]
                assert -5 <= unit*lo <= unit*v <= unit*hi <= 81
                points.append((x(b)+dx,base+unit*v,base+unit*lo,base+unit*hi))
            curve([p[:2] for p in points],color,dx>0)
            traces.append((points,color,dx>0))
        for points,color,square in traces:
            for px,py,lo,hi in points:
                marker(px,py,color,square)
                interval(px,lo,hi,color)


if __name__ == '__main__':
    source = Path(sys.argv[1]) if len(sys.argv)>1 else SUPPLEMENT/'fixed/results/ungated.csv'
    data = read(source)
    fp.page = Canvas(str(HERE/'ungated.pdf'),pagesize=(486,237),
                     invariant=1,initialFontName='Sans')
    fp.page.setTitle('Recipient row edits across blocks')
    fp.page.setAuthor('Anonymous')
    fp.page.setLineCap(1)
    for i,m in enumerate(MODELS):
        panel(i,*m)
    for x,(_,name,color,dx) in zip((64,160),SERIES):
        curve([(x-8,6.5),(x+8,6.5)],color,dx>0)
        marker(x,6.5,color,dx>0)
        text(x+13,6.5,name,8.7,color,True)
    interval(273,2.7,10.3,SLATE)
    text(280,6.5,'95% interval',8.6,SLATE)
    shade(356,2,10,9)
    text(371,6.5,'Prespecified block',8.6,SLATE)
    fp.page.save()
