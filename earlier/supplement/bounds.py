"""Check the two invariance bounds and compute the exploratory scope interaction."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'cycles'))
from analyse import read,compute,groups,ci,samples,ARM

def shared():
    d=root/'paired'
    with np.load(d/'programs.npz') as a:
        rows=np.arange(3)[:,None]
        cols=np.arange(256)[None,:]
        room=a['P'][rows,cols,a['x']]
        missing=15+a['Q'][rows,cols,room]
        u=a['u'].astype(int)
    with np.load(d/'fixed.npz') as z:
        c,uout=z['token'][0,0].transpose(2,0,1,3)[1:3]
    with np.load(d/'query_tokens.npz') as z:
        y=z['C']
    assert y.shape==(3,3,256,8)
    assert np.array_equal(c,np.take_along_axis(y,u[:,None,:,None],axis=-1)[...,0])
    modal=(y[...,None]==y[...,None,:]).sum(-1).max(-1)
    cost=(8-modal).sum()
    allmissing=(y==missing[:,None,:,None]).all(-1).sum()
    diff=(c!=uout).sum()
    assert (allmissing,cost,diff)==(1161,2554,2080)
    print('Shared programs, L40 gain 2:',allmissing,'all missing,',cost,'errors /',y.size,'and',diff,'/',2*c.size)

def cycles():
    z=read()
    y=z['raw'][1,2,[ARM.index(k) for k in ('A','plus','minus')]]
    modal=(y[:,None,:]==y[None,:,:]).sum(1).max(0)
    freq=np.bincount(modal,minlength=4)
    assert freq.tolist()==[0,45,388,1871]
    cost=(3-modal).sum()
    assert cost==478
    print('L51 triple frequencies for 1, 2, 3 agreements:',*freq[1:], 'errors:',cost,'/',y.size)
    m=compute(z,'token')
    for key,scale,target in [('D',100,[3.04,2.43,3.69]),('logit_D',1,[-.110,-.129,-.091])]:
        last,rest,full=m[key][1]
        est=scale*ci(groups(full-last-rest),samples())
        assert np.allclose(est,target,atol=.005001 if scale==100 else .000501)
        print('Exploratory full - last - preceding:',key,est)
if __name__=='__main__':
    shared()
    cycles()
