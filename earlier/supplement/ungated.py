"""Replacement hit rates, score contrasts and changed winners, full suffix only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv, sys
import numpy as np
fixed=Path(__file__).resolve().parent/'fixed'
out=fixed/'results'
sys.path.insert(0,str(fixed))
import inputs_phase as ip

rng=np.random.default_rng(20261231)
weights=np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000) for _ in range(3)])/96
def est(values):
    groups=values.reshape(3,3,32,8).mean(axis=(1,3)).ravel()
    return [values.mean(),*np.quantile(weights@groups,[.025,.975])]

rows=[]
for model in ['q27','q4','l8']:
    pieces=[]
    changes=[]
    for batch in range(3):
        table=ip.data(batch,8,'test')
        i=np.arange(256)
        a=table['Q'][i,table['P'][i,table['x']]]
        for family in ['num','cn','gr']:
            with np.load(fixed/'data'/'patch'/f'{model}_{batch}_{family}.npz') as z:
                assert list(z['T_keys'])==['plusTarget','minusTarget','off']
                assert list(z['T_donors'][:5])==['A','plus','minus','plusO','minusO']
                assert z['scopes'][2]=='all'
                blocks=z['layers'].copy()
                d=z['d']
                actual=z['T_patch_token'][:,2,:2,1:3]
                changes.append((actual[:,0]!=actual[:,1]).sum(axis=(1,2)))
                hit=(z['T_patch_token'][:,2,:,:5]==z['bare'][d]).astype(float)
                logits=z['T_patch_score'][:,2,:,:5,:,:8].astype(float)
                zd,za=logits[:,:,:,i,d],logits[:,:,:,i,a]
                assert zd.shape==hit.shape and np.all(d!=a)
                pieces.append(np.stack([hit*100,zd-za,zd,za]))
    changed=np.sum(changes,axis=0)
    print(model,'Different winners across the two edits, all blocks:',changed.tolist())
    if model=='q27':assert changed.tolist()==[486,482,1,1]
    full=np.concatenate(pieces,axis=-1)
    for li,block in enumerate(blocks):
        for name,plus,minus in [('cycle',1,2),('unrelated',3,4),('original',0,0)]:
            y=full[:,li]
            matched=(y[:,0,plus]+y[:,1,minus])/2
            for comparison,ref in [('opposite',(y[:,1,plus]+y[:,0,minus])/2),('off',(y[:,2,plus]+y[:,2,minus])/2)]:
                delta=matched-ref
                assert np.allclose(delta[1],delta[2]-delta[3])
                if name=='original' and comparison=='opposite':
                    assert np.allclose(delta,0)
                measures=[v for vec in delta for v in est(vec)]
                rows.append([model,block,name,comparison,round(matched[0].sum()/50),round(ref[0].sum()/50),*measures])
                if name=='cycle' and comparison=='opposite':
                    print(model,block,rows[-1][4:6],np.round(measures[:6],4),'new, gold',np.round(measures[6::3],4))
                    if li==1:
                        assert np.allclose([measures[0],measures[3]],{'q27':[5.25174,1.01819],'q4':[7.87760,2.45397],'l8':[2.77778,.76980]}[model],atol=.00001)
with (out/'ungated.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','block','donor','reference','matched_hits','reference_hits']+[m+k for m in ('hit_pp','margin','replacement_logit','gold_logit') for k in ('','_lo','_hi')])
    w.writerows(rows)
