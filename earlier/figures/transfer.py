"""Regenerate the layer and key diagnostics from audited aggregate CSV files."""
from pathlib import Path
import csv
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from typefaces import HERE, SUPPLEMENT

INK, MID, LINE = "#132F45", "#4D6070", "#CAD6DD"
TEAL, PLUM, RUST = "#006F69", "#514295", "#AD431D"
BAND, ICE, WHITE = "#DFE9EE", "#E1F4F1", "#FFFFFF"
WIDTH = 468
MODELS = [("q4", 1, "Qwen3-4B", 36), ("l8", 1, "Llama-3.1-8B-Instruct", 32),
          ("q27", 2, "Qwen3.8-27B", 64)]


def rows(phase, filename):
    p = Path("phase"+str(phase)) / "results" / filename
    archive = SUPPLEMENT / p
    source = archive if archive.exists() else SUPPLEMENT / "reports" / p
    with source.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(model, phase, depth, with_exit=False):
    folds = [r for r in rows(phase, "fold_check.csv") if r["model"] == model and r["family"] == "pooled"]
    assert sorted(int(r["heldout"]) for r in folds) == [931271, 931283, 931291]
    chosen, = {int(r["block"]) for r in folds}  # All three training-fold choices agree here.
    assert 1 <= chosen < depth
    def pooled(filename):
        return [r for r in rows(phase, filename) if r["model"] == model and r["seed"] == "all"]
    def ordered(entries):
        data = sorted(entries, key=lambda r: int(r["layer"]))
        assert [int(r["layer"]) for r in data] == list(range(1, depth+1))
        for r in data:
            assert int(r["depth"]) == depth and int(r["programs"]) == 768
            assert r["families"] == "num+cn+gr" and r["seeds"] == "0+1+2"
        return data
    def percent(data, field):
        return 100*np.array([float(r[field]) for r in data])
    obs = ordered(r for r in pooled("probe_report.csv") if r["readout"] == "Ax_room")
    curves = [(percent(obs, "read"), percent(obs, "shuffle"))]
    if with_exit:
        obs = ordered(r for r in pooled("probe_report.csv") if r["readout"] == "Ax_exit")
        curves.append((percent(obs, "read"), percent(obs, "shuffle")))
    causal = pooled("causal_report.csv")
    for arm in ("rewrite", "swap"):
        obs = ordered(r for r in causal if r["arm"] == arm and r["rule"] == "bare")
        value = percent(obs, "vs_other")
        assert np.allclose(value, percent(obs, "patched_target") - percent(obs, "other_target"), atol=1.e-5)
        heldout = np.mean([float(r[arm])-float(r["other"]) for r in folds])*100
        assert abs(heldout - value[chosen-1]) < 1.e-5
        curves.append((value, percent(obs, "ctrl_lo"), percent(obs, "ctrl_hi")))
    print(model, "block", chosen, "and next", [np.round(r[0][chosen-1:chosen+1], 2).tolist() for r in curves])
    return chosen, curves


class Sheet:
    def __init__(self, name, height, width=WIDTH):
        self.c=Canvas(str(HERE/(name+'.pdf')),pagesize=(width,height),invariant=1,
                      initialFontName='Sans')
        self.c.setAuthor('Anonymous')
        self.c.setTitle('Transfer' if name=='transfer_cross' else name.capitalize())
        self.c.setLineJoin(1)
        self.c.setLineCap(1)

    def text(self,x,y,msg,size=8,color=INK,bold=False,align='left'):
        c=self.c
        c.setFont('SansBd' if bold else 'Sans',size)
        c.setFillColor(HexColor(color))
        draw={'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}
        draw[align](x,y-.33*size,str(msg))

    def line(self,x,y,x2,y2,color=LINE,lw=.5):
        c=self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(lw)
        c.line(x,y,x2,y2)

    def rect(self,x,y,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x,y,w,h,fill=1,stroke=0)

    def point(self,x,y,color=INK,fill=True,rad=1.83,square=False):
        c=self.c
        c.setLineWidth(.92)
        c.setStrokeColor(HexColor(color))
        c.setFillColor(HexColor(color if fill else WHITE))
        if square:
            c.rect(x-rad,y-rad,rad*2,rad*2,stroke=1,fill=1)
        else:
            c.circle(x,y,rad,stroke=1,fill=1)

    def curve(self,points,color,lw=1.25,band=False):
        c=self.c
        path=c.beginPath()
        path.moveTo(*points[0])
        for xx,yy in points[1:]:
            path.lineTo(xx,yy)
        if band:
            path.close()
            c.saveState()
            c.setFillColor(HexColor(color))
            c.setFillAlpha(.21)
            c.drawPath(path,fill=1,stroke=0)
            c.restoreState()
        else:
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(lw)
            c.drawPath(path,fill=0,stroke=1)

    def pair(self,x,y,a,b,color):
        size=7.8
        self.text(x,y,f'{a:.2f}',size,color,True)
        x+=self.c.stringWidth(f'{a:.2f}','SansBd',size)+3
        self.line(x,y,x+6,y,color,.9)
        self.line(x+4,y-1.8,x+6,y,color,.9)
        self.line(x+4,y+1.8,x+6,y,color,.9)
        self.text(x+9,y,f'{b:.2f}',size,color,True)


def transfer():
    """27B probes use the same held-out x as patching. Only G and H have bands."""
    chosen, (room, ex, rewrite, swap) = metrics('q27',2,64,with_exit=True)
    assert chosen==51
    for v,lo,hi in (rewrite,swap):
        assert np.all(lo<=v+1.e-5) and np.all(v<=hi+1.e-5)
    # Frozen 27B backbone. Each fourth block uses full attention.
    full=tuple(range(4,65,4))
    assert chosen not in full and chosen+1 in full
    import json
    meta=SUPPLEMENT/'cycles'/'results'/'complete.json'
    if meta.is_file() and 'types' in (run:=json.loads(meta.read_text(encoding='utf8'))):
        assert run['types']==['full_attention' if i in full else 'linear_attention' for i in range(1,65)]
    for k in (40,51,52,60):
        print(f'L{k}',*[f'{a[0][k-1]:.2f}' for a in (room,ex,rewrite,swap)])
    art=Sheet('transfer',163,486)
    blue='#245AA1'
    grey='#718391'
    # Left labels and aligned readouts double as the legend for the curves.
    xcols=(94,132)
    for k,x in zip((51,52),xcols):
        art.point(x-11.6,156,INK,fill=k==51,rad=1.7,square=k==52)
        art.text(x+2.3,156,f'L{k}',9,INK,True,'center')
    art.text(1,156,'Block output',8.8,INK,True)
    for yy in [147,103,62,20]:
        art.line(1,yy,150,yy,LINE,.55)
    def series(y,label,v,color,dash=False):
        if dash: art.c.setDash([3,1.9])
        art.line(12,y,23,y,color,1.45)
        art.c.setDash()
        art.text(27,y,label,8.3,color,True)
        for k,x in zip((51,52),xcols):
            art.text(x,y,f'{v[k-1]:.2f}',8.6,color,True,'center')
    for code,y,label in [('A',139,'Probe accuracy (%)'),('B',93,'Same answer (pp)'),('C',52,'New answer (pp)')]:
        art.text(1,y,code,9.3,INK,True)
        art.text(12,y,label,8.5,INK,True)
    series(125,'Room',room[0],TEAL)
    series(112,'Exit',ex[0],blue,True)
    series(76,'Rewrite',rewrite[0],PLUM)
    series(35,'Swap',swap[0],RUST)
    # One architecture marker per block, aligned horizontally with each trace.
    def X(k): return 177+(k-1)*4.79
    def attention(x,y,is_full):
        if is_full: art.rect(x-1.7,y-2.35,3.4,4.7,INK)
        else: art.line(x,y-1.8,x,y+1.8,'#A2B2BE',1.15)
    attention(180,156,False)
    art.text(186,156,'Linear attention',8.3,MID)
    attention(260,156,True)
    art.text(266,156,'Full attention',8.3,INK)
    art.c.setDash([1.4,2.1])
    art.line(338,156,352,156,grey,1.)
    art.c.setDash()
    art.text(357,156,'Shuffled labels',8.3,MID)
    art.rect(427,152,9,8,BAND)
    art.text(442,156,'L51–52',8.3,INK)
    for k in range(1,65):
        attention(X(k),145,k in full)
    art.text(1,7,'Transformer block',8.5,INK,True)
    for k in (1,8,16,24,32,40,48,52,56,64):
        art.text(X(k),7,k,8.1,INK if k==52 else MID,k==52,'center')
    art.rect(X(50.5),16,X(52.5)-X(50.5),124,BAND)
    for panel,(base,height,ticks) in enumerate([(106,32,(0,50,100)),(65,32,(0,3,6)),(22,32,(0,50,100))]):
        def Y(z): return base+height*z/ticks[-1]
        def points(v):
            assert np.min(v)>=0 and np.max(v)<=ticks[-1]+1.e-6
            return [(X(k),Y(q)) for k,q in enumerate(v,1)]
        for tick in ticks:
            art.line(X(1),Y(tick),X(64),Y(tick),LINE if tick else '#99AAB8',.5)
            art.text(X(1)-5,Y(tick),tick,7.8,MID,False,'right')
        if panel==0:
            art.c.setDash([1.4,2.1])
            for group in (room,ex):
                art.curve(points(group[1]),grey,.76)
            art.c.setDash()
            art.curve(points(room[0]),TEAL,1.32)
            art.c.setDash([3.,1.9])
            art.curve(points(ex[0]),blue,1.26)
            art.c.setDash()
        else:
            (v,lo,hi),color=(rewrite,PLUM) if panel==1 else (swap,RUST)
            art.curve(points(lo)+points(hi)[::-1],color,band=True)
            art.curve(points(v),color,1.15)
            for k in (51,52):
                art.point(X(k),Y(v[k-1]),color,k==51,1.66,k==52)
    art.c.save()


def transfer_cross():
    art=Sheet('transfer_cross',270)
    titles = (("Room probe", "Accuracy (%)", TEAL), ("Same answer", "Net gain (pp)", PLUM),
              ("New answer", "Net gain (pp)", RUST))
    ys = (181,112,43)
    for j,(label,unit,color) in enumerate(titles):
        y = ys[j]
        art.text(1,y+42,"ABC"[j],9.5,color,True)
        art.text(1,y+27,label,8.1,INK,True)
        art.text(1,y+16,unit,7.8,MID)
    for i,(model,phase,title,d) in enumerate(MODELS):
        left,width = 76+i*133,122
        center = left+width/2
        chosen,curves = metrics(model,phase,d)
        art.text(center,262,title,9.4,INK,True,"center")
        for dx,k,fill in [(-26,chosen,True),(6,chosen+1,False)]:
            art.point(center+dx,248,fill=fill)
            art.text(center+dx+5.5,248,"L"+str(k),8,INK,True)
        def X(z):
            return left+width*(z-.3)/(d+.4)
        for j,curve in enumerate(curves):
            base=ys[j]
            color=titles[j][2]
            ticks=[0,6,12] if j==1 else [0,50,100]
            mn,mx=(-1.15,13.15) if j==1 else (-5.8,106.2)
            def Y(z):
                return base+54*(z-mn)/(mx-mn)
            def coordinates(a):
                assert np.min(a)>=mn and np.max(a)<=mx
                return [(X(k),Y(v)) for k,v in enumerate(a,1)]
            art.rect(X(chosen-.5),base,2*width/(d+.4),54,BAND)
            for tick in ticks:
                art.line(left,Y(tick),left+width,Y(tick),LINE if tick else '#97ABB9')
                if i==0:
                    art.text(left-3.6,Y(tick),tick,7.8,MID,False,'right')
            if j==2:
                for tick in [1,d//4,d//2,3*d//4,d]:
                    art.text(X(tick),base-7,tick,7.8,MID,False,'center')
            if j==0:
                art.c.setDash([2.6,2.7])
                art.curve(coordinates(curve[1]),MID,.93)
                art.c.setDash()
            else:
                art.curve(coordinates(curve[1])+coordinates(curve[2])[::-1],color,band=True)
            art.curve(coordinates(curve[0]),color,1.3)
            for k,fill in [(chosen,True),(chosen+1,False)]:
                art.point(X(k),Y(curve[0][k-1]),color,fill,1.65)
            if j:
                art.pair(left+2,base+45,*curve[0][chosen-1:chosen+1],color)
    art.text(1,10,"Transformer block",8.4,INK,True)
    art.point(111,10)
    art.text(118,10,"Selected block")
    art.point(209,10,fill=False)
    art.text(216,10,"Next block")
    art.c.setDash([2.6,2.7])
    art.line(294,10,308,10,MID,1.)
    art.c.setDash()
    art.text(313,10,"Shuffled probe labels")
    art.c.save()


def reuse():
    data = {r["key"]:r for r in rows(2,"supp/key_bias.csv")}
    keys = [data[str(i)] for i in range(8)]
    counts = np.array([int(k["observations"]) for k in keys])
    assert counts.sum() == 2304 and np.all(counts==3*np.array([int(k["programs"]) for k in keys]))
    def pct(k):
        values = np.array([float(r[k]) for r in keys])
        if k+"_count" in data["all"]:
            integers = np.array([int(r[k+"_count"]) for r in keys])
            assert integers.sum()==int(data["all"][k+"_count"])
            assert np.allclose(values,integers/counts)
        return 100*values
    gain = "joint_raw_minus_peer"
    assert np.allclose(pct(gain),pct("joint_raw")-pct("joint_peer"))
    art=Sheet('reuse',168)
    names = ["Third-hop accuracy (%)","Strict tracking gain (pp)","Output matches (%)"]
    def Y(k):
        return 135-119*(k+.55)/8.1
    for i,title in enumerate(names):
        left = 35+151*i
        width = 122
        art.text(left-2,160,"ABC"[i],9.2,(TEAL,PLUM,RUST)[i],True)
        art.text(left+10,160,title,8.7,INK,True)
        art.rect(left,Y(.47),width,Y(-.47)-Y(.47),ICE)
        for k in range(8):
            art.text(left-3.5,Y(k),k,8,MID,False,'right')
        mn,mx,ticks=(-7,41,[0,10,20,30,40]) if i==1 else (-3,103,[0,25,50,75,100])
        def X(z):
            assert mn<=z<=mx
            return left+width*(z-mn)/(mx-mn)
        for z in ticks:
            art.line(X(z),16,X(z),135,MID if i==1 and z==0 else LINE,.6 if i==1 and not z else .45)
            art.text(X(z),9,z,8,MID,False,'center')
        if i==1:
            art.point(left+4,145,PLUM)
            art.text(left+10,145,"Matched minus shuffled",7.9)
            for k,(g,a,b) in enumerate(zip(pct(gain),pct(gain+'_lo'),pct(gain+'_hi'))):
                art.line(X(a),Y(k),X(b),Y(k),PLUM,1.06)
                art.point(X(g),Y(k),PLUM,True,1.6)
            art.text(X(11.5),Y(0),f"{pct(gain)[0]:+.2f}",8.1,PLUM,True,'center')
        else:
            series=(("Matched","hit_raw"),("Shuffled","hit_peer")) if i==0 else (("S[0]","S0_raw"),("First row","first_raw"))
            for j,(name,field) in enumerate(series):
                color=TEAL if j==0 else RUST
                u=left+(3 if j==0 else 62)
                art.point(u,145,color,j==0,1.83,j==1)
                art.text(u+7,145,name,7.95)
                for k,v in enumerate(pct(field)):
                    art.point(X(v),Y(k+(-.145 if j==0 else .145)),color,j==0,1.58,j==1)
    art.c.saveState()
    art.c.translate(6.,75.5)
    art.c.rotate(90)
    art.text(0,0,"Correct key",8.4,MID,False,'center')
    art.c.restoreState()
    art.c.save()


if __name__ == "__main__":
    transfer()
    transfer_cross()
    reuse()
