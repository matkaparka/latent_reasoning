"""Draw both initial-cohort figures from the archived evaluation shards. Requires numpy and reportlab."""
from pathlib import Path
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from typefaces import SUPPLEMENT
here=Path(__file__).resolve().parent
data=SUPPLEMENT/'data'
navy='#132F45'; dim='#4D6070'; pale='#EDF3F6'; line='#C7D4DC'
teal='#006F69'; rust='#B34B23'; ice='#DFF2EE'; peach='#FCECE4'; white='#FFFFFF'
def sheet(name,h):
    global c
    c=canvas.Canvas(str(here/(name+'.pdf')),pagesize=(540,h),invariant=1,initialFontName='Sans')
    c.setTitle(name.replace('_',' ').title())
    c.setAuthor('Anonymous')
def text(x,y,t,sz=11,color=navy,b=False,at='left'):
    c.setFont('SansBd' if b else 'Sans',sz*.92)
    c.setFillColor(HexColor(color))
    {'left':c.drawString,'mid':c.drawCentredString,'right':c.drawRightString}[at](x,y,str(t))
def rule(x,y,xx,yy,color=line,w=.65):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(w);c.line(x,y,xx,yy)
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color)); c.rect(x,y,w,h,stroke=0,fill=1)
def dot(x,y,color,sz=3.5):
    c.setFillColor(HexColor(color));c.circle(x,y,sz,stroke=0,fill=1)
def data_arrays():
    with np.load(data/'bq_poll.npz') as z:
        p,q,x,j,u=[z[k][64:] for k in ('P','Q','x','j','u')]
    r=np.arange(len(x)); a=q[r,p[r,x]]; b=q[r,p[r,u]]
    p[r,x]=p[r,j]
    results={}
    for w in range(8):
        with np.load(data/f'bq_px_{w}.npz') as z:
            for layer in ('40_big','48_pos'):
                for tag,pre in [('C',''),('U','alt')]:
                    idx=z[pre+'keys'].tolist().index(tag+'_'+layer)
                    for feat in ('L','token','pred'):
                        results.setdefault((layer,tag,feat),[]).append(z[pre+feat][:,:,idx])
    return p,q,x,j,u,r,a,b,{k:np.concatenate(v,axis=2) for k,v in results.items()}
p,q,x,j,u,r,a,b,v=data_arrays()
def wins(logits,target):
    score=np.take_along_axis(logits,np.broadcast_to(target,logits.shape[:-1])[...,None],-1)
    return (logits>=score).sum(-1)==1
def metrics(layer):
    def get(k,f):return v[layer,k,f]
    g=get('C','L');h=get('U','L')
    s=(np.arange(8)!=x[:,None])&(np.arange(8)!=j[:,None])
    raw=get('C','pred')==a[:,None]
    rank=wins(g,a[:,None])
    pair=raw[:,:,r,u]&(get('U','pred')==b)
    both=rank[:,:,r,u]&wins(h,b)
    return [np.mean(z,axis=(1,2))*100 for z in (raw[:,:,s],rank[:,:,s],pair,both)]
def example():
    L='40_big'
    g,h=v[L,'C','L'][1,0,r,u],v[L,'U','L'][1,0]
    match=(v[L,'C','token'][1,0,r,u]==16)&(v[L,'U','token'][1,0]==16)&wins(g,a)&wins(h,b)
    i=np.flatnonzero(match)[0]; assert i==1 and u[i]==6
    sheet('one_cell',191)
    text(0,178,'A    Change only the room of package G',12,navy,True)
    text(539,178,'Exit digits 2-9    /    L40, +2',10,dim,False,'right')
    rows=[list('ABCDEFGH'),p[i],p[i].copy(),range(8),q[i]+2];rows[2][u[i]]=np.flatnonzero(q[i]==a[i])[0]
    for tbl,missing,direct in [(rows[1],a[i],b[i]),(rows[2],b[i],a[i])]:
        assert q[i,tbl[u[i]]]==direct
        assert set(q[i,tbl]) == set(range(8))-{missing}
    assert rows[1][6]==4 and rows[2][6]==0 and (rows[1]!=rows[2]).sum()==1
    for k,(name,row,y) in enumerate(zip(['Package','Room in C','Room in U','Room','Exit'],rows,[154,137,120,98,81])):
        if k in (0,3):box(0,y-4,267,16,pale)
        text(5,y,name,10.5,dim,k in (0,3))
        for z,t in enumerate(row):
            clr=navy; xx=85+z*24
            if k in (0,1,2) and z==u[i]:
                box(xx-11,y-4,22,16,navy if k==0 else peach);clr=white if k==0 else rust
            text(xx,y,t,11,clr,True,'mid')
    for idx,(t,arr) in enumerate([('C',g[i]),('U',h[i])]):
        xx=285+idx*132
        text(xx,153,f'Table {t}',11,navy,True)
        target=[a[i],b[i]][idx]+2
        direct=[b[i],a[i]][idx]+2
        for yi,label,val,col in [(133,'Written',direct,rust),(113,'Missing',target,teal),(93,'Top legal',np.argmax(arr)+2,teal),(73,'Top overall',1,navy)]:
            text(xx,yi,label,10.5,dim);text(xx+105,yi,val,12,col,True,'right')
    rule(0,63,540,63)
    text(0,47,'B    Next-token logits for each legal exit',11,navy,True)
    for k,arr in enumerate([g[i],h[i]]):
        y=22-18*k;text(0,y,'Table '+('C','U')[k],10,dim,True)
        for z,val in enumerate(arr):
            xx=86+60*z
            if k==0:text(xx,37,z+2,9.5,dim,True,'mid')
            best=z==arr.argmax()
            if best:box(xx-27,y-3,54,15,ice)
            text(xx,y,f'{val:.2f}',10.5,teal if best else navy,best,'mid')
    c.save()
def comparison():
    sheet('readouts',203)
    box(0,188,8,8,rust);text(13,188,'Top token in full vocabulary',10.5,navy,True)
    dot(200,192,teal,4.5);text(210,188,'Strict winner among eight exits',10.5,navy,True)
    for k,m in enumerate([metrics('40_big'),metrics('48_pos')]):
        for panel,(f,g) in enumerate([(m[0],m[1]),(m[2],m[3])]):
            xx=112+panel*231; w=176
            if k==0:
                text(xx,162,('A    Six singleton queries','B    Both tables in the pair')[panel],11.5,navy,True)
                for tick in range(0,101,25):
                    a0=xx+w*tick/100
                    rule(a0,5,a0,140,pale if tick%50 else line,.85)
                    text(a0,144,str(tick)+'%',9.3,dim,False,'mid')
            for z,(l,h) in enumerate(zip(f,g)):
                y=124-k*72-z*21
                if panel==0:
                    if z==0:text(0,y-3,('L40 +2','L48 +1')[k],10,navy,True)
                    text(98,y-3,('0-7','2-9','Letters')[z],10,dim,False,'right')
                a0=xx+w*l/100; a1=xx+w*h/100
                rule(a0,y+2.2,a1,y-2.2,'#97ACB8',1.7)
                box(a0-3.25,y-1.05,6.5,6.5,rust);dot(a1,y-2.2,teal,3.45)
                if k==0:
                    text(a1+6,y-5,f'{h:.1f}',9.3,teal,True)
                    text(a0-6 if l>15 else a0+6,y+3.0,f'{l:.1f}',9.3,rust,True,'right' if l>15 else 'left')
                else:
                    text(max(a0,a1)+10,y-3,f'{l:.2f}',9.3,rust,True)
                    text(max(a0,a1)+39,y-3,f'{h:.2f}',9.3,teal,True)
    rule(0,67,540,67);c.save()
example();comparison()
