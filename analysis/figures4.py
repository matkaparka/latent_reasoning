"""Vector plots for the article, from the archived phase 8 results."""
import csv,sys
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor,Color
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../../phase8/results')
dest=Path('figures')
dest.mkdir(exist_ok=True)
def read(n):
    with (src/(n+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab
for name,f in [('VeraR','Vera.ttf'),('VeraB','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/f)))
W=500
models=['q27','q4','l8']
names=['Qwen3.8-27B','Qwen3-4B','Llama-3.1-8B']
ink='#162e43';gray='#465c6c';teal='#006e6b';gold='#9e4914'; border='#c6d3da'
def start(name,h):
    global c,H
    H=h;c=Canvas(str(dest/(name+'.pdf')),pagesize=(W,H),invariant=1,initialFontName="VeraR")
    c.setTitle(name.replace('-',' ').capitalize())
    c.setAuthor('');c.setCreator('ReportLab')
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color) if isinstance(color,str) else color);c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def txt(x,y,s,sz=9,col=ink,bold=False,align='l',font=None):
    c.setFillColor(HexColor(col));c.setFont('VeraB' if bold else 'VeraR',sz*.91)
    {'c':c.drawCentredString,'l':c.drawString,'r':c.drawRightString}[align](x,H-y,s)
def ln(x,y,x1,y1,color=border,weight=.6):
    c.setStrokeColor(HexColor(color));c.setLineWidth(weight);c.line(x,H-y,x1,H-y1)
def end():c.showPage();c.save()
def scene():
    """Show all one-entry comparisons without crossing lines."""
    import math
    from itertools import product
    # Clockwise node order is only a layout. Arrow directions and labels
    # are derived independently from the t -> w change on each side.
    cycle=('ttw','wtw','wtt','wwt','twt','tww')
    coords=((55,48),(142,48),(177,93),(142,138),(55,138),(20,93))
    nodes=dict(zip(cycle,coords))
    roles='xmz'
    assert set(nodes)=={''.join(p) for p in product('tw',repeat=3) if len(set(p))==2}
    edges=[]
    for s,d in zip(cycle,cycle[1:]+cycle[:1]):
        changed=[i for i,(a,b) in enumerate(zip(s,d)) if a!=b]
        assert len(changed)==1
        i=changed[0]
        if s[i]=='w':
            s,d=d,s
        assert (s[i],d[i])==('t','w')
        assert (s.count('t'),s.count('w'),d.count('t'),d.count('w'))==(2,1,1,2)
        edges.append((s,d,roles[i]))
    expected={('ttw','wtw','x'),('twt','wwt','x'),
              ('ttw','tww','m'),('wtt','wwt','m'),
              ('twt','tww','z'),('wtt','wtw','z')}
    assert set(edges)==expected and len(edges)==6
    # When rendering from the replication archive, also ensure all tabulated
    # comparisons use exactly these assignments, including both edges per role.
    if (src/'edges8.csv').exists():
        used={(r['left'],r['right'],r['coordinate']) for r in read('edges8')}
        assert used==expected
    start('query-design',172)
    txt(3,12,'A    Six donors',11,ink,True)
    txt(3,28,'Each triple lists rooms for (x, m, z).',9.5,gray)
    for s,d,label in edges:
        x0,y0=nodes[s]
        x1,y1=nodes[d]
        distance=math.hypot(x1-x0,y1-y0)
        u,v=(x1-x0)/distance,(y1-y0)/distance
        col={'x':ink,'m':teal,'z':gold}[label]
        # Stop the arrow just short of its destination triple. Labels sit
        # inside the hexagon and leave each shaft completely uninterrupted.
        gap=21 if not v else 12/abs(v)
        ax,ay=x0+gap*u,y0+gap*v
        bx,by=x1-gap*u,y1-gap*v
        ln(ax,ay,bx-3*u,by-3*v,col,1.25)
        arrow=c.beginPath()
        arrow.moveTo(bx,H-by)
        for side in (-1,1):
            arrow.lineTo(bx-5.5*u+side*2.6*v,H-by+5.5*v+side*2.6*u)
        arrow.close()
        c.setFillColor(HexColor(col))
        c.drawPath(arrow,stroke=0,fill=1)
        midx,midy=(x0+x1)/2,(y0+y1)/2
        sign=1 if (98.5-midx)*v-(93-midy)*u>0 else -1
        txt(midx+sign*10*v,midy-sign*10*u+3.1,label,11,col,True,'c')
    for tag,(x,y) in nodes.items():
        txt(x,y+3.8,tag,13,ink,True,'c')
    ln(204,22,204,151)
    txt(218,12,'B    One donor pair, three queries',11,ink,True)
    txt(218,28,'Only package x changes rooms along the top edge.',9.5,gray)
    s,d,label=edges[0]
    assert (s,d,label)==('ttw','wtw','x')
    columns=[(218,46,'Query'),(264,68,'Room in '+s),(332,68,'Room in '+d),
             (400,95,'Recipient edit')]
    box(218,39,277,19,'#e5edf1')
    box(218,58,277,23,'#edf6f5')
    for x,w,v in columns:
        txt(x+w/2,51.8,v,9.3,ink,True,'c')
    for j,q in enumerate(roles):
        y=73+23*j
        for k,value in enumerate((q,s[j],d[j],'t vs. w')):
            x,w,_=columns[k]
            txt(x+w/2,y,value,10.7 if k<3 else 9.7,teal if not j and k<3 else ink,
                k==0 or (not j and k<3),'c')
        ln(218,y+8,495,y+8,border,.5)
    txt(218,144,'All three queries have the same correct exit a.',9.5,gray)
    ln(3,154,495,154)
    txt(3,167,'Each arrow moves one package from t to w. Each recipient edit puts the same digit d at either t or w.',9.5,ink)
    end()

def matrices():
    s={(r['model'],r['cell']):r for r in read('matrix8') if r['edit']=='novel' and r['sample']=='all' and r['group']=='pooled' and r['receiver']=='F'}
    start('query-matrix',255)
    for j,m in enumerate(models):
        x=52+j*151
        txt(x+72,12,names[j],10.8,ink,True,'c')
        for k,q in enumerate('xmz'):txt(x+40+40*k,27,'Edit '+q,8.8,gray,False,'c')
        for p,l in enumerate(['QP','PQ']):
            y=34+101*p;r=s[m,l]
            if j==0:
                txt(1,y+24,l,11,ink,True)
                txt(1,y+41,'Exits' if p==0 else 'Packages',8.6,gray)
                txt(1,y+52,'first',8.6,gray)
            for i,q in enumerate('xmz'):
                yy=y+i*24
                txt(x+14,yy+15,q,10,ink,True,'r')
                for k,u in enumerate('xmz'):
                    v=float(r['D'+q+u+'_pp'])
                    base=HexColor('#004f5a' if v>=0 else '#a04700')
                    a=abs(v)*.00955+.043
                    fill=Color(*[1-a+a*h for h in (base.red,base.green,base.blue)])
                    box(x+20+40*k,yy,39,23,fill)
                    txt(x+39.5+40*k,yy+15,'%.2f'%v,9.45,'#ffffff' if v>62 else ink,i==k,'c')
            txt(x+80,y+86,'K = %.2f pp'%float(r['K_pp']),9.2,ink,True,'c')
    ln(0,128,496,128);ln(0,231,496,231)
    txt(1,247,'Rows index queries. Cells show matching minus opposite replacement wins in percentage points.',9,gray)
    end()
def layout():
    src=read('effects8')
    d={(r['model'],r['cell']):r for r in src if r['receiver']=='M' and r['measure']=='K_pp' and r['sample']=='all' and r['group']=='pooled' and r['edit']=='novel'}
    labs=[('QP','Exits first'),('sQP','Recipient rows shuffled'),('FQP','Filler before QP'),('PQF','Filler after PQ'),('QP_last','Final token only'),('QP_rest','Other suffix tokens'),('QP_next','One block later')]
    start('query-controls',178)
    for j,m in enumerate(models):
        a=127+j*125
        txt(a+51,12,names[j],10,ink,True,'c')
        for n in [0,50,100]:
            ln(a+n,22,a+n,151,border,.8 if n==0 else .45)
            txt(a+n,163,str(n),8.7,gray,False,'c')
        for i,(k,l) in enumerate(labs):
            y=30+i*18+(6 if i>3 else 0)
            if j==0:txt(0,y+3,l,9,ink,i==0)
            r=d[m,k];v,low,high=[float(r[z]) for z in ['mean','lo','hi']]
            col=teal if i<4 else gold
            ln(a+low,y,a+high,y,col,1.15)
            for x in (a+low,a+high):ln(x,y-2,x,y+2,col,.8)
            c.setFillColor(HexColor(col));c.circle(a+v,H-y,2.35,fill=1,stroke=0)
            txt(a+high+6 if v<55 else a+low-6,y+3,'%.1f'%v,8.6,ink,False,'l' if v<55 else 'r')
    ln(0,96,495,96)
    txt(300,176,'Rotation contrast K (percentage points)',9,ink,False,'c')
    end()
scene();matrices();layout()
