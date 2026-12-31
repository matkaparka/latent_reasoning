"""One GPU worker per process. fcntl locks release automatically on failure."""
import time,hashlib,sys,os,fcntl,importlib.metadata as im
from precheck import digest,KEYS
from design import *
MODEL=sys.argv[1]
GPU=sys.argv[2]
if MODEL=='q27':
    from engine import Engine, record, parts, arr, log, save_preds, torch, Path, json
else:
    from dense_engine import Engine, record, parts, arr, log, save_preds, torch, Path, json
B=64
LAYERS=BLOCKS[MODEL]

def direct(e,p,ids,l,h):
    def patch(m,args,y):
        y=y[0] if isinstance(y,tuple) else y
        y[:,-e.tail:]=h
    hook=e.layers[l-1].register_forward_hook(patch,prepend=True)
    try:return e.base(ids,p)
    finally:hook.remove()

def batch(e,p,ids,validate):
    L=LAYERS[0]
    assert LAYERS==(L,L)
    prefixes=('','rev_')
    tail=ids['A'][:,-e.tail:]
    assert all(np.array_equal(x[:,-e.tail:],tail) for x in ids.values())
    assert all(ids[k].shape==ids['A'].shape for k in INPUTS)
    assert np.all((ids['A']!=ids['rev_A']).any(axis=1))
    obs=[{},{}]
    keep=[{},{}]
    for d,pre in enumerate(prefixes):
        for k in DONORS:
            score,h=e.pre(ids[pre+k],p,False)
            obs[d][k]=score
            keep[d][k]=h[L].clone()
            del h
    if validate:
        ref=[{k:row[k].clone() for k in DONORS} for row in keep]
    diag=[[],[]]
    crossed=[[],[]]
    null=[[],[]]
    # Store base, diag and null by recipient. Crossed is indexed by donor.
    for r,pre in enumerate(prefixes):
        d=1-r
        for root in RECS:
            x=ids[pre+root]
            g,h,cache=e.pre(x,p)
            if root=='A':
                assert torch.equal(g,obs[r][root]) and torch.equal(h[L],keep[r][root])
            obs[r][root]=g
            n=e.read(e.replay(h[L],L,cache),p)
            assert torch.equal(g,n),('identity',pre,root,L)
            null[r].append(n)
            results=[]
            for name in DONORS:
                # Cross-layout A -> A is a genuine intervention as well.
                hh=keep[d][name]
                score=e.read(e.replay(hh,L,cache),p)
                if validate and (root,name) in [('A','A'),('A','plus'),('d1_t','tiePlus'),('d2_w','tieMinus'),('d_o','plusO')]:
                    other='rev_' if r==0 else ''
                    _,state=e.pre(ids[other+name],p,False)
                    assert torch.equal(hh,state[L])
                    check=direct(e,p,x,L,state[L])
                    del state
                    assert torch.equal(score,check),('direct hook',pre,root,name)
                results.append(score)
            crossed[d].append(torch.stack(results))
            if root in DRECS:
                diag[r].append(torch.stack([e.read(e.replay(keep[r][k],L,cache),p) for k in DDON]))
            del h,cache
    if validate:
        assert all(torch.equal(keep[i][k],ref[i][k]) for i in range(2) for k in DONORS)
    assert DRECS==tuple(k for k in RECS if k in DRECS)
    z={}
    for key,field in [('base',[[o[k] for k in KEYS0] for o in obs]),('Y',crossed),('null',null),('diag',diag)]:
        rows=save_preds(torch.stack([torch.stack(v) for v in field]))
        z[key+'_token']=rows['token']
        z[key+'_score']=rows['score'][...,:10].copy()
        assert np.isfinite(z[key+'_score']).all()
    return z

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    deps={k:im.version(k) for k in ['torch','transformers','numpy','accelerate','triton','tokenizers']}
    if MODEL=='q27':deps['fla-core']=im.version('fla-core')
    assert deps['transformers']==('5.20.2' if MODEL=='q27' else '4.57.3')
    e=Engine(MODEL)
    assert e.D==dict(q27=64,q4=36,l8=32)[MODEL]
    if MODEL=='q27':assert e.types[51]=='full_attention' and e.types[50]=='linear_attention'
    manifest=json.loads(Path('inputs.json').read_text())
    record('meta/'+MODEL+'_'+GPU+'.json',model=MODEL,device=torch.cuda.get_device_name(),batch=B,layers=LAYERS,
           gpu=GPU,dependencies=deps,cuda=torch.version.cuda,tail=e.tail)
    for seed in ip.SEEDS:
        a=ip.data(seed,8,'test')
        for fam in ip.FAM:
            p=e.pr(8,fam)
            ids,_,aux=all_inputs(p,a,seed)
            prefix=f'{MODEL}_{seed}_{fam}'
            assert {k:digest(ids[k]) for k in KEYS}==manifest[prefix]
            assert p.tail==e.tail
            for sl in parts(256,B):
                tag=f'{prefix}_{sl.start}'
                path=Path('work',tag+'.npz')
                with path.with_suffix('.lock').open('a') as fp:
                    try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if path.exists():continue
                    t=time.monotonic()
                    validate=tag==MODEL+'_0_num_0'
                    log('begin',tag)
                    z=batch(e,p,{k:v[sl] for k,v in ids.items()},validate)
                    record(path,**z,gpu=int(GPU),validated=int(validate),seconds=time.monotonic()-t)
                    log('batch',tag,round(time.monotonic()-t,2),'s, GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'validated',validate)
    log('finished',MODEL,GPU)
if __name__=='__main__':main()
