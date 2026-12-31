"""Pure input checks and finite algebra for the single-entry appendix.

There is no inference. Optional local tokenizers validate token positions.
"""
import argparse, hashlib, sys
from itertools import product
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'tied'))
import design as d

def algebra():
    # Enumerate all possible pairs of binary edit outcomes in each cell.
    # The identity extends to expectations by linearity.
    for tt,tw,wt,ww in product((-1,0,1), repeat=4):
        four_x = (tt-wt)+(tw-ww)
        four_v = (tt-tw)+(wt-ww)
        assert four_x-four_v == 2*(tw-wt)
        assert four_x+four_v == 2*(tt-ww)
    for i in range(8):
        for j in range(8):
            if i==j: continue
            counts=np.ones(8,dtype=int)
            counts[i]-=1
            counts[j]+=1
            assert counts[i]==0 and counts[j]==2 and not np.all(counts==1)
    for H,dx,dv in [((1,1,-1,-1),1,0),((-1,1,-1,1),0,-1)]:
        tt,tw,wt,ww=H
        assert (tt-wt)+(tw-ww)==4*dx
        assert (tt-tw)+(wt-ww)==4*dv
        assert (tw-wt)/2 == 1

states=tuple(''.join(x) for x in product('tw',repeat=3) if len(set(x))==2)
edges=tuple((i,j,next(k for k in range(3) if i[k]!=j[k])) for i in states for j in states
    if sum(a!=b for a,b in zip(i,j))==1 and i.count('t')==2)
assert len(edges)==6 and [sum(k==j for _,_,k in edges) for j in range(3)]==[2]*3
def compose(a,b):
    return np.take_along_axis(b,a,1)
def six_donors(g,seed):
    A,info=d.make(g,seed)
    p,q=A['A']
    p,q=p.copy(),q.copy()
    idx=np.arange(len(p))
    x,j,u=[g[k] for k in ('x','j','u')]
    v,m,z=[info[k] for k in ('v','m','z')]
    r,t,w,s,n,f=[p[idx,c] for c in (x,j,u,v,m,z)]
    a,b,c=[q[idx,i] for i in (r,t,w)]
    qd=q.copy()
    qd[idx,t]=a
    qd[idx,w]=a
    qd[idx,r]=b
    qd[idx,n]=c
    assert np.all((q!=qd).sum(1)==4)
    truth=compose(p,q)
    delta=np.zeros_like(truth,bool)
    delta[idx,m]=delta[idx,z]=True
    mask=np.arange(8)[None,:]
    ds={}
    for state in states:
        pd=p.copy()
        pd[idx,j]=r
        pd[idx,u]=n
        for k,role in zip(state,(x,m,z)):pd[idx,role]=t if k=='t' else w
        assert np.array_equal(pd[idx,v],s)
        assert np.all((pd!=p).sum(1)==5)
        assert np.all(compose(pd,qd)[idx,x]==a)
        assert np.array_equal(truth!=compose(pd,qd),delta)
        cnt=(pd[:,:,None]==mask[:,None,:]).sum(1)
        assert np.array_equal(cnt==0,mask==f[:,None])
        assert np.array_equal(cnt==2,mask==(t if state.count('t')==2 else w)[:,None])
        assert np.all(cnt[idx,t]*cnt[idx,w]==2)
        ds[state]=pd
    for I,J,k in edges:
        assert np.array_equal(np.sort(ds[I],axis=1),np.sort(ds["ttw"],axis=1))
        assert np.array_equal(np.sort(ds[J],axis=1),np.sort(ds["wwt"],axis=1))
        expected=mask==(x,m,z)[k][:,None]
        assert np.array_equal(ds[I]!=ds[J],expected)
        assert np.array_equal(compose(ds[I],qd),compose(ds[J],qd))
    for digit in [info['d1'],info['d2']]:
        assert np.all((q!=digit[:,None]) & (qd!=digit[:,None]))
        for loc in [t,w,info['o']]:
            edited=q.copy()
            edited[idx,loc]=digit
            assert np.all(compose(p,edited)[idx,x]==a)
    return ds,qd

def run(token_file=None):
    algebra()
    programs=rendered=0
    hashes=hashlib.sha256()
    for seed in d.ip.SEEDS:
        g=d.ip.data(seed,8,'test')
        programs+=len(g['P'])
        info=d.make(g,seed)[1]
        ds,qd=six_donors(g,seed)
        if token_file is None: continue
        import tokenizers
        for model in d.BLOCKS:
            tok=tokenizers.Tokenizer.from_file(str(token_file(model)))
            for fam in d.ip.FAM:
                p=d.ip.Prompt(tok,8,fam,model=model)
                assert p.width==1 and p.lengths==[1]*8
                cols=p._formats['base'][1]
                start=int(cols['pk'][0,0])-len(p.e('Package '))
                middle=int(cols['qk'][0,0])-len(p.e('Room '))
                end=p.length-p.tail
                normal={k:p.ids(dict(g,P=pd,Q=qd),'A','x') for k,pd in ds.items()}
                reverse={k:np.concatenate([a[:,:start],a[:,middle:end],a[:,start:middle],a[:,end:]],axis=1) for k,a in normal.items()}
                pos=p.positions(g)['P']
                for bank,offset in [(normal,0),(reverse,end-middle)]:
                    for a in bank.values():hashes.update(a.astype('<i8').tobytes())
                    for I,J,k in edges:
                        assert np.all((bank[I]!=bank[J]).sum(1)==1)
                        loc=pos[np.arange(len(pos)),(g['x'],info['m'],info['z'])[k]]+offset
                        assert np.array_equal(np.argmax(bank[I]!=bank[J],axis=1),loc)
                        assert np.array_equal(np.sort(bank[I],axis=1),np.sort(bank['ttw'],axis=1))
                        assert np.array_equal(np.sort(bank[J],axis=1),np.sort(bank['wwt'],axis=1))
                        rendered+=len(pos)
    assert programs==768
    print('Single-entry identities and six histograms verified on',programs,'programs.')
    if token_file is not None:
        assert rendered==82944
        assert hashes.hexdigest()=='ef35200ee51471a6c5c038ebd1703c7679223b78f48a376150c85a141992f417'
        print('Verified',rendered,'one-token prompt pairs.')
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions are required.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--tokenizers',type=Path)
    root=parser.parse_args().tokenizers
    run(None if root is None else lambda model:root/('model_'+model)/'tokenizer.json')
