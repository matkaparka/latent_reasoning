"""New 8-room programs, randomly selected eight of ten exits. No model inputs supplied by scoring."""
import numpy as np
import inputs_phase as ip
BLOCKS={'q27':(51,51),'q4':(24,24),'l8':(16,16)}
CROSS=('PQ_to_QP','QP_to_PQ')
DRECS=('A','d1_t','d1_w','d1_o','d2_t','d2_w','d2_o')
DDON=('plus','minus','tiePlus','tieMinus')
DONORS=('A','plus','minus','plusO','minusO','plusP','minusP','plusQ','minusQ','tiePlus','tieMinus','tiePlusO','tieMinusO')
EDITS=tuple(f'{d}_{i}' for d in ('d','d1','d2') for i in ('t','w','o'))
RECS=('A',)+EDITS
KEYS0=DONORS+EDITS
INPUTS=tuple(prefix+k for prefix in ('','rev_') for k in KEYS0)

def compose(p,q):
    return np.take_along_axis(q,p,axis=1)

def make(g,seed):
    p=g['P']
    h=len(p)
    row=np.arange(h)
    x,j,u=g['x'],g['j'],g['u']
    rng=ip._rng(seed,8,'five-roles')
    v,m,e,z=np.stack([rng.permutation(np.setdiff1d(np.arange(8),[i,k,l]))[:4] for i,k,l in zip(x,j,u)]).T
    codes=ip._rng(seed,8,'five-book')
    book=np.stack([codes.permutation(10) for _ in range(h)])
    q=book[row[:,None],g['Q']]
    r,t,w,s,n,o,f=(p[row,i] for i in (x,j,u,v,m,e,z))
    a,b,c,d=(q[row,i] for i in (r,t,w,f))
    assert np.all(compose(p,q)[row,x]==a)
    tables={'A':(p,q)}
    for key,cols in [('plus',(x,j,u)),('minus',(x,u,j)),('plusO',(v,j,u)),('minusO',(v,u,j))]:
        ix=(row[:,None],np.stack(cols,axis=1))
        iy=(ix[0],p[ix])
        pp,qq=p.copy(),q.copy()
        pp[ix]=np.roll(p[ix],-1,axis=1)
        qq[iy]=np.roll(q[iy],1,axis=1)
        tables[key]=(pp,qq)
        assert np.array_equal(compose(pp,qq),compose(p,q))
        if not key.endswith('O'):
            tables[key+'P']=(pp,q)
            tables[key+'Q']=(p,qq)
    # In both donors, j and u are sent to the two displaced rooms.
    # They keep their original exits. Only the images of X,V change across orientations.
    for tag,X,V,R,S in [('',x,v,r,s),('O',v,m,s,n)]:
        qq=q.copy()
        qq[row,t]=qq[row,w]=q[row,R]
        qq[row,R],qq[row,S]=b,c
        aligned=[]
        for key,T,W in [('tiePlus',t,w),('tieMinus',w,t)]:
            pp=p.copy()
            pp[row,X],pp[row,V],pp[row,j],pp[row,u]=T,W,R,S
            assert np.all(np.sort(pp,axis=1)==np.arange(8))
            assert np.all((pp!=p).sum(1)==4) and np.all((qq!=q).sum(1)==4)
            yy=compose(pp,qq)
            assert np.all(yy[row,x]==a) and np.all((yy!=compose(p,q)).sum(1)==1)
            assert np.all(yy[row,V]==q[row,R])
            aligned.append(yy)
            tables[key+tag]=(pp,qq)
        assert np.array_equal(*aligned)
        assert np.all((tables['tiePlus'+tag][0]!=tables['tieMinus'+tag][0]).sum(1)==2)
    d1,d2=book[:,8],book[:,9]
    for name,new in [('d',d),('d1',d1),('d2',d2)]:
        for k,pos in [('t',t),('w',w),('o',o)]:
            qq=q.copy()
            qq[row,pos]=new
            assert np.all((qq!=q).sum(1)==1) and np.all(qq[row,r]==a)
            assert np.all((q==new[:,None]).sum(1)==int(name=='d'))
            tables[name+'_'+k]=(p,qq)
    assert set(tables)==set(KEYS0)
    aux=dict(a=a,b=b,c=c,d=d,d1=d1,d2=d2,v=v,m=m,e=e,z=z,book=book,r=r,t=t,w=w,o=o)
    return tables,aux

def all_inputs(prompt,g,seed):
    tables,aux=make(g,seed)
    ids={}
    cols=prompt._formats['base'][1]
    start=int(cols['pk'][0,0])-len(prompt.e('Package '))
    middle=int(cols['qk'][0,0])-len(prompt.e('Room '))
    end=prompt.length-prompt.tail
    assert start<middle<end
    for k in KEYS0:
        p,q=tables[k]
        normal=prompt.ids(dict(g,P=p,Q=q),'A','x')
        rev=np.concatenate([normal[:,:start],normal[:,middle:end],normal[:,start:middle],normal[:,end:]],axis=-1)
        for prefix,arr in [('',normal),('rev_',rev)]:
            ids[prefix+k]=arr
            assert np.array_equal(arr[:,end:],ids['A'][:,end:])
            assert np.all((arr!=ids[prefix+'A']).sum(1)==(p!=g['P']).sum(1)+(q!=tables['A'][1]).sum(1))
    return ids,tables,aux
