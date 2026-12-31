"""Descriptive joint test, discriminating means from simultaneous switches."""
from pathlib import Path
import sys
import numpy as np
from analyze8 import read_shards,groups,save,CORE,events,BLOCKS,LABELS,Bootstrap,ROLES

def main(root,models):
    rows=[]
    for model in models:
        z=read_shards(root,model)
        n=z['n']
        w=Bootstrap(n).draws
        for mode,sl in [('M',slice(0,3)),('F',slice(3,6))]:
            for cell in CORE:
                for edit in LABELS:
                    ev=events(z,sl,cell,edit)
                    score=ev['X_pp'].reshape(3,3,2,-1).mean(axis=2)
                    diagonal=score[np.arange(3),np.arange(3)]
                    outside=score[~np.eye(3,dtype=bool)].reshape(3,2,-1).max(1)
                    ok=diagonal>outside
                    indicators={**{'row_'+q:ok[i] for i,q in enumerate(ROLES)},
                                'all_three':ok.all(0),'both_m_z':ok[1:].all(0),
                                'all_positive_winners':(ok & (diagonal>0)).all(0),
                                'all_three_tied_or_better':(diagonal>=outside).all(0),
                                'any_row_tied_for_first':(diagonal==outside).any(0),
                                'k_positive':(score[1,1]+score[2,2])>(score[1,2]+score[2,1])}
                    for name,value in indicators.items():
                        for group,mask in groups(n).items():
                            if group.startswith('seed'):continue
                            def agg(a):return a.reshape(3,3,n//8,8).sum((1,3)).ravel()
                            count=int((value&mask).sum())
                            reps=100*(agg(value&mask)@w)/(agg(mask)@w)
                            a,b=np.quantile(reps,[.025,.975])
                            rows.append(dict(model=model,receiver=mode,cell=cell,edit=edit,group=group,event=name,
                                             count=count,denominator=int(mask.sum()),pct=100*count/mask.sum(),low=a,high=b))
                    val=ok.all(0).reshape(3,3,n).all(1)
                    reps=100*(val.reshape(-1,8).sum(1)@w)/(3*n)
                    a,b=np.quantile(reps,[.025,.975])
                    rows.append(dict(model=model,receiver=mode,cell=cell,edit=edit,group='logical',event='all_three_every_alphabet',
                                     count=val.sum(),denominator=val.size,pct=val.mean()*100,low=a,high=b))
    save(root/'within8.csv',rows)
    for r in rows:
        if r['group']=='pooled' and r['edit']=='novel' and r['event']=='all_three':
            print(r['model'],r['cell'],r['receiver'],r['count'],r['denominator'],round(r['pct'],2))

if __name__=='__main__':main(Path(__file__).parent/'results',sys.argv[1:] or BLOCKS)
