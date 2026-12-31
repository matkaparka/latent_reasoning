"""Three rows of a lookup task, under an exchange and a directed three-cycle."""
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas
import typefaces  # Registers the embedded Type 1 faces.


def rename(p, q, cycle):
    pi = dict(zip(cycle, cycle[1:] + cycle[:1]))
    pp = {i: pi.get(r, r) for i, r in p.items()}
    qq = {pi.get(r, r): a for r, a in q.items()}
    assert all(qq[pp[i]] == q[p[i]] for i in p)
    return pp, qq


navy, slate, line, arrow_color, fog, teal, rust, white = map(
    HexColor, ('#132F45', '#465E70', '#BDCED7', '#778D9B', '#EDF3F6',
               '#006F69', '#AA4222', '#FFFFFF'))
width, height = 486, 237
out = Canvas(str(Path(__file__).with_suffix('.pdf')), pagesize=(width, height),
             invariant=1, initialFontName='Sans')
out.setAuthor('Anonymous')
out.setTitle('Room renamings and the two hybrid predictions')
out.setLineCap(1)
out.setLineJoin(1)


def text(x, y, s, size=9.5, color=navy, bold=False, centered=True):
    out.setFillColor(color)
    out.setFont('SansBd' if bold else 'Sans', size)
    render = out.drawCentredString if centered else out.drawString
    render(x, y, str(s))


def rule(x1, y1, x2, y2, color=line, lw=.6):
    out.setStrokeColor(color)
    out.setLineWidth(lw)
    out.line(x1, y1, x2, y2)


def tile(x, y, w, h, color):
    out.setFillColor(color)
    out.rect(x, y, w, h, stroke=0, fill=1)


def arrow(x1, x2, y, color=arrow_color, double=False, size=2.7):
    rule(x1, y, x2, y, color, .78)
    for x, d in [(x2, -1)] + ([(x1, 1)] if double else []):
        rule(x + size*d, y - .76*size, x, y, color, .78)
        rule(x + size*d, y + .76*size, x, y, color, .78)


def formula(x, y, a, b):
    """Position the prime explicitly because the font lacks Unicode primes."""
    text(x, y, a, 9.5, centered=False)
    x += pdfmetrics.stringWidth(a, 'Sans', 9.5)
    rule(x+.7, y+4.8, x+1.65, y+7.3, navy, .9)
    text(x+2.5, y, b, 9.5, centered=False)


def path(center, y, key, room, answer, query=False, mark=None):
    x1, x2, x3 = center-55, center, center+55
    if query:
        tile(center-77.5, y-3.3, 155, 14.6, fog)
    if mark:
        tile(x3-10, y-4.3, 20, 16.1, mark)
    arrow(x1+12, x2-12, y+3.2)
    arrow(x2+12, x3-16, y+3.2)
    text(x1, y, key, 9.5, navy if query else slate, query)
    text(x2, y, room, 9.5, navy if query or mark else slate, query or mark is not None)
    text(x3, y-.2, answer, 10.4 if mark else 9.5, white if mark else navy,
         query or mark is not None)


out.saveState()
out.translate(0,93)
p = {'G': 1, 'H': 5, 'C': 0}
q = {1: 1, 5: 2, 0: 3}
for i, (center, title, cycle) in enumerate([
        (78, 'Original', ()), (243, 'Swap', (1, 5)), (408, 'Three-cycle', (1, 5, 0))]):
    pp, qq = rename(p, q, cycle)
    y = 134.5
    if i == 0:
        text(center, y, title, 10, navy, True)
    else:
        word = pdfmetrics.stringWidth(title, 'SansBd', 10)
        seq = cycle + ((1,) if i == 2 else ())
        step = 21 if i == 2 else 29
        a = center - (word + 16 + step*(len(seq)-1))/2
        text(a, y, title, 10, navy, True, False)
        for j, key in enumerate(seq):
            x = a + word + 13 + j*step
            text(x, y, key, 9.5, navy, True)
            if j:
                arrow(x-step+5, x-5, y+3.3, slate, i == 1, 2.15)
    rule(center-77, 129, center+77, 129, navy, .8)
    for dx, label in [(-55, 'Package'), (0, 'Room'), (55, 'Exit')]:
        text(center+dx, 117.5, label, 8.5, slate)
    for j, key in enumerate(p):
        path(center, 103.5-14.5*j, key, pp[key], qq[pp[key]], query=(key == 'G'))
    rule(center-77, 67, center+77, 67)
    text(center, 54, ['Hybrid prediction', 'Same exit', 'Different exits'][i],
         9.5, navy, True)
    if not i:
        for y, label, a, b, col in [(33, 'Donor room', 'q(p', '(G))', teal),
                                    (10, 'Donor rule', 'q', '(p(G))', rust)]:
            tile(5, y-2.4, 3.2, 11.8, col)
            text(14, y, label, 9.5, col, True, False)
            formula(100, y, a, b)
    else:
        assert (q[pp['G']], qq[p['G']]) == ((2, 2) if i == 1 else (2, 3))
        path(center, 33, 'G', pp['G'], q[pp['G']], mark=teal)
        path(center, 10, 'G', p['G'], qq[p['G']], mark=rust)
out.restoreState()
# Observed, selected example from the fresh cohort. Validate all displayed winners.
import numpy as np
with np.load(typefaces.SUPPLEMENT/'fixed/data/patch/q27_0_num.npz') as z:
    ix=49
    assert z['d'][ix]==6 and z['layers'][1]==51 and z['scopes'][2]=='all'
    assert list(z['T_donors'][1:3])==['plus','minus']
    assert list(z['A_keys'][6:8])==['plus','minus']
    assert (z['A_base_token'][[0,6,7],ix]==z['bare'][1]).all()
    assert (z['T_base_token'][:,ix]==z['bare'][1]).all()
    readings=np.column_stack([z['A_patch_token'][1,2,6:8,ix],z['T_patch_token'][1,2,:,1:3,ix].T])
    assert np.array_equal(readings,z['bare'][[[2,6,2,2],[3,3,6,3]]])
rule(1,91,485,91,navy,.85)
text(4,76,'Observed answers for G',10,navy,True,False)
text(160,76,'Hold the donor states fixed across each row. Edit one exit in the recipient.',9,slate,False,False)
text(4,58,'Donor suffix',9,slate,False,False)
for x,name in zip([201,282,363,445],['No edit','Room 5 to 6','Room 0 to 6','Room 4 to 6']):
    text(x,58,name,9,slate)
rule(2,53,484,53)
for i,seq in enumerate([[1,1,1,1],[2,6,2,2],[3,3,6,3]]):
    y=40-17*i
    text(4,y,['No transplant','Forward cycle  (room 5)','Inverse cycle  (room 0)'][i],9.2,navy,i>0,False)
    for j,v in enumerate(seq):
        x=[201,282,363,445][j]
        if v==6: tile(x-11,y-3.5,22,14,teal)
        elif j==0 and i: tile(x-11,y-3.5,22,14,fog)
        text(x,y,v,10,white if v==6 else navy,i>0)
out.save()
