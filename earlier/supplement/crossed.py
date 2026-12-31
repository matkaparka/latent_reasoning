"""Exploratory donor orientation x recipient address contrast, using all trials."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import csv,sys
root=Path(__file__).resolve().parent/'fixed'
def read(model,path):
    hits=[]; gaps=[]; totals=[]; triples=[]
    for batch in range(3):
        for fam in ('num','cn','gr'):
            with np.load(path/f'{model}_{batch}_{fam}.npz') as z:
                assert list(z['T_keys'][:2])==['plusTarget','minusTarget']
                assert list(z['T_donors'][1:3])==['plus','minus']
                assert list(z['scopes'])[-1]=='all'
                d=z['d']
                # a is extracted from the deterministic program, never from model predictions.
                import inputs_phase as ip
                g=ip.data(batch,8,'test')
                i=np.arange(256)
                a=g['Q'][i,g['P'][i,g['x']]]
                assert np.all(a!=d)
                assert list(z['A_keys'][6:8])==['plus','minus']
                u,v=z['A_patch_token'][1,2,6:8]
                x=z['A_base_token'][0]
                triples.append([((x==u)&(u==v)).sum(),((u!=v)&(x!=u)&(x!=v)).sum()])
                raw=z['T_patch_token'][1,2,:2,1:3]
                logits=z['T_patch_score'][1,2,:2,1:3,:,:8].astype(float)
                y=(raw==z['bare'][d]).astype(float)
                margin=logits[:,:,i,d]-logits[:,:,i,a]
                hits.append(y)
                gaps.append(margin)
                totals.append((raw[0]!=raw[1]).sum())
    same,distinct=np.sum(triples,axis=0)
    counts=(same,2304-same-distinct,distinct)
    assert counts==dict(q27=(1874,381,49),q4=(1534,636,134),l8=(1975,297,32))[model]
    print(model,'triple counts',*counts,'error bound (%)',100*(counts[1]+2*distinct)/6912)
    return np.concatenate(hits,axis=2),np.concatenate(gaps,axis=2),sum(totals)
def estimate(y,w):
    # No conditioning on the old answer or on whether the original prompt was correct.
    v=(y[0,0]-y[1,0]+y[1,1]-y[0,1])/2
    bygroup=v.reshape(3,3,32,8).mean(axis=(1,3)).ravel()
    return [v.mean(),*np.quantile(w@bygroup,[.025,.975])]
def run(data,src):
    sys.path.insert(0,str(src))
    rng=np.random.default_rng(20261231)
    w=np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000) for _ in range(3)])/96
    rows=[]
    for model in ('q27','q4','l8'):
        y,z,any_change=read(model,data)
        cells=y.sum(-1).astype(int)
        n=y.shape[-1]
        matched=int(cells.trace())
        other=int(cells.sum()-matched)
        assert np.isclose((matched-other)/(2*n),estimate(y,w)[0])
        row=[model,2*n,matched,other,*estimate(y*100,w),*estimate(z,w),int(any_change)]
        print(*[round(v,5) if isinstance(v,float) else v for v in row])
        rows.append(row)
    return rows
if __name__=='__main__':
    path=root/'data'/'patch'
    rows=run(path,root)
    with (root/'results'/'crossed.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('model n aligned opposite pp lo hi margin margin_lo margin_hi changes'.split())
        writer.writerows(rows)
