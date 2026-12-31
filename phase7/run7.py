"""Suffix swaps, independent Q order, distance and post-block restoration controls."""
import sys,time,os,fcntl,importlib.metadata as im
from pathlib import Path
import numpy as np,json
from schema7 import *
from pre7 import manifest
from design7 import generate
MODEL=sys.argv[1]
GPU=sys.argv[2]
if MODEL=='q27':
    from engine import Engine, record, save_preds, torch, log
else:
    from dense_engine import Engine, record, save_preds, torch, log
L=BLOCKS[MODEL][0]

def direct(e,p,ids,l,past,suffix):
    def patch(m,args,y):
        y=y[0] if isinstance(y,tuple) else y
        y[:,:-e.tail]=past[:,:-e.tail]
        y[:,-e.tail:]=suffix
    hook=e.layers[l-1].register_forward_hook(patch,prepend=True)
    try:return e.base(ids,p)
    finally:hook.remove()

def process(e,p,ids,spans,key,do_check):
    t=e.tail
    idx=layouts(key)
    tests=tasks(key)
    names=ARMS
    base={}
    null={}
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
        base[lay]={};null[lay]=[]
        assert all(np.array_equal(ids[lay][k][:,-t:],ids[key]['A'][:,-t:]) for k in names)
    core=key in ('PQ','QP')
    layers=(L,L+1) if core else (L,)
    for d in DONORS:
        out,buf=study(key,d,layers,d=='A')
        base[key][d]=out
        if d=='A':
            anchor=buf
        keep[d]={l:v[:,-t:].clone() for l,v in buf.items()}
    if core:
        alt=key[::-1]
        opposite={}
        for d in OLD:
            assert np.array_equal(ids[alt][d][:,-t:],ids[key]['A'][:,-t:])
            _,buf=study(alt,d,(L,),False)
            opposite[d]=buf[L]
        for d in DONORS[1:]:
            base['s'+key][d]=e.base(ids['s'+key][d],p)
    frozen={k:v[L].clone() for k,v in keep.items()}
    checks={key:('ttw' if core else 'tiePlus','d1_t')}
    if core:
        checks.update({'s'+key:('tieMinus','d2_w'),alt+'to'+key:('A','A'),key+'_last':('tieMinus','d_t'),
                       key+'_rest':('plus','d1_t'),key+'_next':('minus','d2_w'),
                       key+'_keepQ':('tiePlus','d2_t'),key+'_restoreQ':('tieMinus','d1_w')})
    for lay in idx:
        for r in RECS:
            if r=='A' and lay==key:
                out,cache=base[key]['A'],anchor
            else:
                out,cache=study(lay,r,layers if lay==key else (L,),True)
                base[lay][r]=out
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
                if op in ('keepQ','restoreQ'):
                    first,second=(anchor[L],past) if op=='keepQ' else (past,anchor[L])
                    past=first.clone()
                    past[:,qa:qb]=second[:,qa:qb]
                    if lay=='PQ':
                        correct=cache[L] if op=='keepQ' else anchor[L]
                        assert torch.equal(past[:,:-t],correct[:,:-t]),('causality',op,r)
                responses=[]
                for donor in columns(cell):
                    suffix=opposite[donor] if cell in ('PQtoQP','QPtoPQ') else keep[donor][l]
                    if op=='last':suffix=torch.cat([h[:,:-1],suffix[:,-1:]],dim=1)
                    if op=='rest':suffix=torch.cat([suffix[:,:-1],h[:,-1:]],dim=1)
                    score=e.read(e.replay(suffix,l,{l:past}),p)
                    if do_check and checks.get(cell)==(donor,r):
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
    base_t,base_s=encode(torch.stack([torch.stack([base[lay][k] for k in ARMS]) for lay in idx]))
    null_t,null_s=encode(torch.stack([torch.stack(null[k]) for k in idx]))
    Yt=np.full((len(tests),len(RECS),len(DONORS),B),-1,np.int32)
    Ys=np.full(Yt.shape+(10,),np.nan,np.float32)
    for i,cell in enumerate(tests):
        a,b=encode(torch.stack(outputs[cell]))
        for j,k in enumerate(columns(cell)):
            c=DONORS.index(k)
            Yt[i,:,c]=a[:,j]
            Ys[i,:,c]=b[:,j]
    return dict(Y_token=Yt,Y_score=Ys,base_token=base_t,base_score=base_s,null_token=null_t,null_score=null_s,
                layouts=idx,cells=tests,checked=ver)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    deps={k:im.version(k) for k in ('torch','transformers','accelerate','triton','numpy','tokenizers')}
    if MODEL=='q27':deps['fla-core']=im.version('fla-core')
    assert deps['transformers']==('5.20.2' if MODEL=='q27' else '4.57.3')
    e=Engine(MODEL)
    assert e.D==dict(q27=64,q4=36,l8=32)[MODEL]
    if MODEL=='q27':assert e.types[51]=='full_attention' and e.types[50]=='linear_attention'
    reference=json.loads(Path('inputs7.json').read_text())
    record('meta/'+MODEL+'_'+GPU+'.json',model=MODEL,device=torch.cuda.get_device_name(),batch=B,
           depth=e.D,layer=L,dependencies=deps,gpu=GPU,cuda=torch.version.cuda,tail=e.tail)
    stored={}
    for key in GROUPS:
        for seed in ip.SEEDS:
            for fam in ip.FAM:
                label=f'{MODEL}_{seed}_{fam}'
                tag=label+'_0_'+key
                path=Path('parts',tag+'.npz')
                with path.with_suffix('.lock').open('a') as fp:
                    try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if path.exists():continue
                    if label not in stored:
                        g=ip.data(seed,8,'test')
                        p=e.pr(8,fam)
                        ids,aux,spans=generate(p,g,seed)
                        assert reference[label]==manifest(ids)
                        stored[label]=(p,{a:{k:v[:B].copy() for k,v in u.items()} for a,u in ids.items()},spans)
                        del ids
                    p,batch,spans=stored[label]
                    start=time.monotonic();log('begin',tag)
                    z=process(e,p,batch,spans,key,seed==0 and fam=='num')
                    dur=time.monotonic()-start
                    record(path,**z,seconds=dur,bare=p.bare,gpu=int(GPU))
                    log('done',tag,round(dur,2),'s GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'checks',z['checked'])
    log('finished',MODEL,GPU)
if __name__=='__main__':main()
