"""Paired, answer-preserving relabelings. The code never inspects model outputs."""
import numpy as np
import inputs_phase as ip

BLOCKS={'q27':(50,51,52,53),'q4':(23,24,25,26),'l8':(15,16,17,18)}
LAYERS = BLOCKS['q27']
T_KEYS=('plusTarget','minusTarget','off')
T_DONORS=('A','plus','minus','plusO','minusO','plusP','minusP','plusQ','minusQ')
SCOPES = ('last', 'rest', 'all')
A_KEYS = ('A','swap','rewrite','edit','other','swapO','plus','minus','plusO','minusO','plusP','minusP','plusQ','minusQ')
C_KEYS = ('C','U')

def compose(p, q):
    return np.take_along_axis(q,p,axis=1)

def make(a,seed):
    x,j,u = a['x'],a['j'],a['u']
    p,q = a['P'],a['Q']
    n = len(x)
    row = np.arange(n)
    # Sample a fourth package uniformly and independently of table contents.
    rng=np.random.default_rng(714301+seed)
    v=np.array([rng.choice(np.setdiff1d(np.arange(8),t)) for t in zip(x,j,u)])
    assert np.all(np.diff(np.sort([x,j,u,v],axis=0),axis=0)>0)
    original=compose(p,q)
    out={name:ip.tables(a,name)[:2] for name in ('A','swap','edit','other','C','U')}
    for tag,cols in [('rewrite',[x,j]),('swapO',[u,j]),('plus',[x,j,u]),('minus',[x,u,j]),
                     ('plusO',[v,j,u]),('minusO',[v,u,j])]:
        cols=np.stack(cols,axis=1)
        src=(row[:,None],cols)
        dest=(row[:,None],p[src])
        pp,qq=p.copy(),q.copy()
        pp[src]=np.roll(p[src],-1,axis=1)
        qq[dest]=np.roll(q[dest],1,axis=1)
        assert np.array_equal(compose(pp,qq),original)
        assert ((p!=pp).sum(1)==cols.shape[1]).all() and ((q!=qq).sum(1)==cols.shape[1]).all()
        out[tag]=(pp,qq)
        if tag.endswith('O'):
            assert (pp[row,x]==p[row,x]).all() and (qq[row,p[row,x]]==q[row,p[row,x]]).all()
        else:
            assert np.array_equal(q[row,pp[row,x]],original[row,cols[:,1]])
            assert np.array_equal(qq[row,p[row,x]],original[row,cols[:,-1]])
        if tag in ('plus','minus'):
            out[tag+'P']=(pp,q)
            out[tag+'Q']=(p,qq)
    assert np.array_equal(out['rewrite'][0],out['swap'][0])
    assert np.array_equal(out['rewrite'][1],ip.tables(a,'W')[1])
    assert set(out)==set(A_KEYS+C_KEYS)
    return out,v

def inputs(prompt,a,seed):
    out,v=make(a,seed)
    t={}
    for tag,(p,q) in out.items():
        who='u' if tag in C_KEYS else 'x'
        t[tag]=prompt.ids(dict(a,P=p,Q=q),'A',who)
        root='C' if tag in C_KEYS else 'A'
        assert np.array_equal(t[tag][:,-prompt.tail:],t[root][:,-prompt.tail:])
    for tag in ('A','swap','edit','other','C','U'):
        assert np.array_equal(t[tag],prompt.ids(a,tag,'u' if tag in C_KEYS else 'x'))
    assert 1<prompt.tail<prompt.length
    for tag,k in zip(A_KEYS+C_KEYS,[0,2,4,1,1,4,6,6,6,6,3,3,3,3,0,1]):
        assert ((t[tag]!=t['C' if tag in C_KEYS else 'A']).sum(1)==k).all(),tag
    return t,v


def target_tables(a,seed,v):
    row=np.arange(len(v))
    p,q=a['P'],a['Q']
    x,j,u=a['x'],a['j'],a['u']
    rng=np.random.default_rng(981103+seed)
    w,z=np.array([rng.choice(np.setdiff1d(np.arange(8),t),size=2,replace=False)
                  for t in zip(x,j,u,v)]).T
    assert (np.diff(np.sort([x,j,u,v,w,z],axis=0),axis=0)>0).all()
    d=q[row,p[row,z]]
    targets={}
    for tag,col in zip(T_KEYS,(j,u,w)):
        qq=q.copy()
        qq[row,p[row,col]]=d
        assert ((qq!=q).sum(1)==1).all()
        assert (qq[row,p[row,x]]==q[row,p[row,x]]).all()
        targets[tag]=(p,qq)
    return targets,dict(v=v,w=w,z=z,d=d)

def all_inputs(prompt,a,seed):
    t,v=inputs(prompt,a,seed)
    tables,_=make(a,seed)
    tt,aux=target_tables(a,seed,v)
    row=np.arange(len(v))
    pos=prompt.positions(a)['Q']
    for tag,col in zip(T_KEYS,(a['j'],a['u'],aux['w'])):
        p,q=tt[tag]
        key=p[row,col]
        ids=t[tag]=prompt.ids(dict(a,P=p,Q=q),'A','x')
        changed=ids!=t['A']
        assert (changed.sum(1)==1).all()
        assert (changed.argmax(1)==pos[row,key]).all()
        assert (ids[row,pos[row,key]]==prompt.bare[aux['d']]).all()
        assert np.array_equal(ids[:,-prompt.tail:],t['A'][:,-prompt.tail:])
    tables.update(tt)
    return t,tables,aux
