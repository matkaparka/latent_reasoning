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

def combined(a,d,s):
    if s=='last':return torch.cat([a[:,:-1],d[:,-1:]],1)
    if s=='rest':return torch.cat([d[:,:-1],a[:,-1:]],1)
    assert s=='all'
    return d

def direct(e,p,ids,l,h):
    def patch(m,args,y):
        y=y[0] if isinstance(y,tuple) else y
        y[:,-e.tail:]=h
    hook=e.layers[l-1].register_forward_hook(patch,prepend=True)
    try:return e.base(ids,p)
    finally:hook.remove()

def batch(e,p,ids,validate):
    # Only retain the four post-block suffixes for the nine reusable donors.
    keep={}
    z={}
    def add(prefix,tensor):
        for name,rows in save_preds(tensor).items():z[prefix+'_'+name]=rows
    def first(key):
        f,h,cache=e.pre(ids[key],p)
        n=torch.stack([e.read(e.replay(h[l],l,cache),p) for l in LAYERS])
        assert torch.equal(f.expand_as(n),n),('null',key)
        return f,h,cache,n
    def apply(root,h,cache,donor,check):
        y=[]
        for l in LAYERS:
            for scope in SCOPES:
                hh=combined(h[l],donor[l],scope)
                score=e.read(e.replay(hh,l,cache),p)
                if check:
                    ref=direct(e,p,ids[root],l,hh)
                    assert torch.equal(score,ref),('full hook disagreement',root,l,scope)
                y.append(score)
        return torch.stack(y).reshape(len(LAYERS),len(SCOPES),*score.shape)
    for keys in (A_KEYS,C_KEYS):
        root=keys[0]
        f,h,cache,n=first(root)
        bases=[f]
        patches=[n[:,None].expand(-1,len(SCOPES),-1,-1)]
        if root=='A':keep[root]={l:h[l] for l in LAYERS}
        for k in keys[1:]:
            g,donor=e.pre(ids[k],p,False)
            bases.append(g)
            if k in T_DONORS:keep[k]={l:donor[l] for l in LAYERS}
            patches.append(apply(root,h,cache,donor,validate and k=='plus'))
            del donor
        add(root+'_base',torch.stack(bases))
        add(root+'_patch',torch.stack(patches,dim=2))
        del h,cache
    versions={k:[keep[k][l].clone() for l in LAYERS] for k in keep} if validate else None
    bases=[];patches=[];nulls=[]
    for root in T_KEYS:
        f,h,cache,n=first(root)
        bases.append(f)
        nulls.append(n)
        patches.append(torch.stack([apply(root,h,cache,keep[k],validate and root=='plusTarget' and k=='plus')
                                    for k in T_DONORS],dim=2))
        del h,cache
    if validate:
        assert all(torch.equal(keep[k][l],versions[k][i]) for k in keep for i,l in enumerate(LAYERS))
    add('T_base',torch.stack(bases))
    add('T_null',torch.stack(nulls,dim=1))
    add('T_patch',torch.stack(patches,dim=2))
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
