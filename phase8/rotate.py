"""One instrumented replay kernel. Mx also supplies the unchanged Phase 7 design."""
import numpy as np
import torch
from schema7 import *
from design8 import VARIANTS, ARMS8

def run_one(e,p,ids,spans,key,do_check,variant,L,direct,save_preds):
    first=variant=='Mx'
    fixed=variant[0]=='F'
    t=e.tail
    core=key in ('PQ','QP')
    assert core or not fixed
    idx=(key,) if fixed else layouts(key)
    tests=(key,) if fixed else tasks(key)
    names=ARMS if first else ARMS8
    donors=DONORS if first else SIX
    def cols(cell):
        if first:return columns(cell)+tuple(d for d in SIX if d not in columns(cell))
        return SIX
    base={lay:{} for lay in idx}
    null={lay:[] for lay in idx}
    outputs={k:[] for k in tests}
    keep={}
    ver=0
    def study(k,d,depths,full):
        got={}
        def tap(l):
            def fn(m,a,output):
                x=output[0] if isinstance(output,tuple) else output
                got[l]=x.clone() if full else x[:,-t:].clone()
            return fn
        hooks=[e.layers[l-1].register_forward_hook(tap(l)) for l in depths]
        try:g=e.base(ids[k][d],p)
        finally:
            for hk in hooks:hk.remove()
        assert tuple(got)==depths
        return g,got
    for lay in idx:
        assert all(np.array_equal(ids[lay][k][:,-t:],ids[key]['A'][:,-t:]) for k in names)
    layers=(L,L+1) if core and not fixed else (L,)
    for d in donors:
        out,buf=study(key,d,layers,d=='A')
        base[key][d]=out
        if d=='A':anchor=buf
        keep[d]={l:v[:,-t:].clone() for l,v in buf.items()}
    if core and not fixed:
        alt=key[::-1]
        opposite={}
        for d in donors:
            assert np.array_equal(ids[alt][d][:,-t:],ids[key]['A'][:,-t:])
            _,buf=study(alt,d,(L,),False)
            opposite[d]=buf[L]
        for d in donors:
            if d!='A':base['s'+key][d]=e.base(ids['s'+key][d],p)
    frozen={k:v[L].clone() for k,v in keep.items()}
    checks={cell:(SIX[(i+VARIANTS.index(variant))%6],('d1_t','d2_w','d_o')[i%3]) for i,cell in enumerate(tests)}
    if first:
        checks={key:('ttw' if core else 'tiePlus','d1_t')}
        if core:
            checks.update({'s'+key:('tieMinus','d2_w'),alt+'to'+key:('A','A'),key+'_last':('tieMinus','d_t'),
                          key+'_rest':('plus','d1_t'),key+'_next':('minus','d2_w'),
                          key+'_keepQ':('tiePlus','d2_t'),key+'_restoreQ':('tieMinus','d1_w')})
    reused=0
    for lay in idx:
        for r in RECS:
            if r=='A' and first and lay==key:
                out,cache=base[key]['A'],anchor
            else:
                out,cache=study(lay,r,layers if lay==key else (L,),True)
                base[lay][r]=out
                if r=='A' and lay==key:anchor=cache
            h=cache[L][:,-t:].contiguous()
            n=e.read(e.replay(h,L,cache),p)
            assert torch.equal(out,n),('null',key,lay,r)
            null[lay].append(n)
            qa,qb=spans[lay]['Q']
            relevant=([cell for cell in tests if cell!='s'+key] if lay==key else [lay])
            for cell in relevant:
                op=cell.split('_')[-1]
                l=L+1 if op=='next' else L
                past=cache[l]
                same=None
                if op in ('keepQ','restoreQ'):
                    one,two=(anchor[L],past) if op=='keepQ' else (past,anchor[L])
                    past=one.clone()
                    past[:,qa:qb]=two[:,qa:qb]
                    if lay=='PQ' or r=='A':
                        same=len(outputs[key])-1 if op=='keepQ' else 0
                        correct=cache[L] if op=='keepQ' else anchor[L]
                        assert torch.equal(past[:,:-t],correct[:,:-t]),('causality',op,r)
                responses=[]
                for donor in cols(cell):
                    suffix=opposite[donor] if cell in ('PQtoQP','QPtoPQ') else keep[donor][l]
                    if op=='last':suffix=torch.cat([h[:,:-1],suffix[:,-1:]],dim=1)
                    if op=='rest':suffix=torch.cat([suffix[:,:-1],h[:,-1:]],dim=1)
                    if same is not None and donor in SIX and not do_check:
                        # Identical inputs throughout, including the transplanted suffix.
                        score=outputs[key][same][cols(key).index(donor)]
                        reused+=1
                    else:
                        score=e.read(e.replay(suffix,l,{l:past}),p)
                    if do_check and checks[cell]==(donor,r):
                        assert torch.equal(score,direct(e,p,ids[lay][r],l,past,suffix)),('direct',cell,r,donor)
                        ver+=1
                    if donor==r=='A' and cell==key:assert torch.equal(score,n)
                    responses.append(score)
                outputs[cell].append(torch.stack(responses))
    assert ver==len(checks)*int(do_check)
    assert all(torch.equal(frozen[k],v[L]) for k,v in keep.items())
    def encode(data):
        z=save_preds(data)
        s=z['score'][...,:10].copy()
        assert np.isfinite(s).all()
        return z['token'],s
    ans=dict(layouts=idx,cells=tests,checked=ver,reused=reused)
    ans['base_token'],ans['base_score']=encode(torch.stack([torch.stack([base[lay][k] for k in names]) for lay in idx]))
    ans['null_token'],ans['null_score']=encode(torch.stack([torch.stack(null[k]) for k in idx]))
    Yt=np.full((len(tests),len(RECS),len(donors),B),-1,np.int32)
    Ys=np.full(Yt.shape+(10,),np.nan,np.float32)
    for i,cell in enumerate(tests):
        a,b=encode(torch.stack(outputs[cell]))
        for j,k in enumerate(cols(cell)):
            c=donors.index(k)
            Yt[i,:,c]=a[:,j]
            Ys[i,:,c]=b[:,j]
    ans.update(Y_token=Yt,Y_score=Ys)
    return ans

def process8(e,p,ids,banks,spans,key,do_check,L,direct,save_preds,log):
    variants=VARIANTS if key in ('PQ','QP') else VARIANTS[:3]
    for j,v in enumerate(variants):
        bank=ids if j==0 else {l:b[v] for l,b in banks.items()}
        res=run_one(e,p,bank,spans,key,do_check,v,L,direct,save_preds)
        if j==0:
            result=res
            result.update(variants=variants,rchecked=0)
            for lt in ('token','score'):
                y=res['Y_'+lt]
                u=res['base_'+lt]
                z=res['null_'+lt]
                for name,data in [('Y',y),('base',u),('null',z)]:
                    shape=list(data.shape)
                    if name=='Y':shape[2]=len(SIX)
                    if name=='base':shape[1]=len(ARMS8)
                    shape.insert(1,len(variants))
                    result['R'+name+'_'+lt]=np.full(shape,-1 if lt=='token' else np.nan,dtype=data.dtype)
                result['RY_'+lt][:,0]=y[:,:,-len(SIX):]
                result['Rbase_'+lt][:,0]=u[:,[ARMS.index(k) for k in ARMS8]]
                result['Rnull_'+lt][:,0]=z
                for i,cell in enumerate(tasks(key)):
                    if cell!=key or key not in ('PQ','QP'):
                        y[i,:,-len(SIX):]=-1 if lt=='token' else np.nan
        else:
            for name in ('Y','base','null'):
                for lt in ('token','score'):
                    k=name+'_'+lt
                    data=res[k]
                    result['R'+k][:len(data),j]=data
            result['reused']+=res['reused']
        result['rchecked']+=res['checked']
        log('variant',key,v,'ok')
    return result
