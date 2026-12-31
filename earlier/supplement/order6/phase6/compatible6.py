"""Secondary layout control. Run python -B compatible6.py [q27 q4 l8].

Can a donor with the same mappings and question as the original preserve
the correct answer across layouts? Standard accuracy is scored before
editing. 'stable' requires the original and all six unused-digit edits to
retain that task answer. Compare shared-rule X and all-14 tracking both
unconditionally and on a single subset with correct responses on *both*
layouts' nine unpatched prompts, plus successful original-donor transplants
on the seven recipient variants in all four cells. This is a descriptive
post-intervention selection based on a control. It is not a primary estimate.
"""
from pathlib import Path
import csv,os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
HERE=Path(__file__).resolve().parent
NAMES=('00','01','10','11')
FAMILIES=('num','cn','gr')
def read(model,i,family):
    filename=f'{model}_{i}_{family}.npz'
    with np.load(HERE.parent/'phase5'/'results'/'patch'/filename) as old, np.load(HERE/'results'/'patch'/filename) as new:
        for k in ('bare','donors','recipients','ids_sha256','a','b','c','d1','d2'):
            assert np.array_equal(old[k],new[k]),k
        assert tuple(new['cross_order'])==('PQ_to_QP','QP_to_PQ')
        bare=new['bare']
        a,b,c=map(lambda k:bare[new[k]],('a','b','c'))
        donors=new['donors'].tolist()
        recs=new['recipients'].tolist()
        names=donors+recs[1:]
        assert donors[0]==recs[0]=='A'
        checks=['A','tiePlus','tieMinus']+[k+'_'+p for k in ('d1','d2') for p in 'two']
        y0=old['Y_token']
        y1=new['Y_token']
        yy=np.stack((y0[0],y1[0],y1[1],y0[2]))
        bs=new['base_token']
        clean=(bs[:,[names.index(n) for n in checks]]==a).all((0,1))
        score=yy[:,[recs.index(n) for n in checks if n in recs],0]
        assert score.shape==(4,7,256)
        correct=score==a
        valid=np.isin(yy[:,0,0],bare)
        stable=correct.all(1)
        keep=clean & stable.all(0)
        x=np.zeros((4,256),dtype=float)
        joint=np.ones((4,256),dtype=bool)
        for k,row,alt,old_answer in [('tiePlus','t','w',b),('tieMinus','w','t',c)]:
            out=yy[:,:,donors.index(k)]
            joint &= out[:,0]==old_answer
            for lab in ('d1','d2'):
                digit=bare[new[lab]]
                at,op,off=[out[:,recs.index(lab+'_'+p)] for p in (row,alt,'o')]
                x+=((at==digit).astype(float)-(op==digit))/4
                joint &= (at==digit)&(op==old_answer)&(off==old_answer)
        return np.stack([correct[:,0],correct[:,1:].mean(1),stable,valid,x,joint]),keep

def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    models=sys.argv[1:] or ['q27','q4','l8']
    rng=np.random.default_rng(20270106)
    w=np.column_stack([rng.multinomial(32,[1/32]*32,size=10000) for i in range(3)])
    rows=[]
    for m in models:
        if m not in ('q27','q4','l8'):raise ValueError(m)
        panels,common=zip(*(read(m,i,f) for i in range(3) for f in FAMILIES))
        x=np.stack(panels).reshape(3,3,6,4,32,8).transpose(2,3,0,4,1,5).reshape(6,4,96,24)
        ok=np.stack(common).reshape(3,3,32,8).transpose(0,2,1,3).reshape(96,24)
        for sample,mask in [('all',np.ones_like(ok)),('stable_control',ok)]:
            n=int(mask.sum())
            if n==0:continue
            draw_n=w@mask.sum(-1)
            valid=draw_n>0
            for mi,name in enumerate(['original_correct','edited_correct','stable','valid_digit','shared_X','shared_joint14']):
                grouped=(x[mi]*mask).sum(-1)
                point=grouped.sum(1)*100/n
                samples=((w@grouped.T)[valid]/draw_n[valid,None])*100
                for c,cell in enumerate(NAMES):
                    lo,hi=np.quantile(samples[:,c],[.025,.975])
                    rows.append(dict(model=m,sample=sample,cell=cell,measure=name,units=n,percent=point[c],lo=lo,hi=hi))
                if name in ('original_correct','shared_X','shared_joint14'):
                    print(m,sample,n,name,np.round(point,3))
    dst=HERE/'results'/'compatible6.csv'
    with dst.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader();wr.writerows(rows)
    dst.with_suffix('.tmp').replace(dst)
if __name__=='__main__':main()
