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
    base=[];pred=[];null=[]
    def add(z,key,vals):
        rows=save_preds(torch.stack(vals))
        z[key+'_token']=rows['token']
        z[key+'_score']=rows['score'][...,:10].copy()
        assert np.isfinite(z[key+'_score']).all()
    for prefix,layers in [('',LAYERS[:2]),('rev_',LAYERS[2:])]:
        keep={}
        obs={}
        for k in DONORS[1:]:
            g,donor=e.pre(ids[prefix+k],p,False)
            obs[k]=g
            keep[k]={l:donor[l].clone() for l in layers}
            del donor
        bylayer={l:[] for l in layers}
        identity={l:[] for l in layers}
        for root in RECS:
            x=ids[prefix+root]
            g,h,cache=e.pre(x,p)
            obs[root]=g
            if root=='A':
                keep[root]={l:h[l].clone() for l in layers}
                if validate:
                    ref={k:{l:keep[k][l].clone() for l in layers} for k in DONORS}
            for l in layers:
                n=e.read(e.replay(h[l],l,cache),p)
                assert torch.equal(g,n),('identity',prefix,root,l)
                identity[l].append(n)
                results=[]
                for name in DONORS:
                    hh=keep[name][l]
                    if root==name:score=n
                    else:score=e.read(e.replay(hh,l,cache),p)
                    if validate and (root,name) in [('A','plus'),('d1_t','tiePlus'),('d2_w','tieMinus'),('d_o','plusO')]:
                        assert torch.equal(score,direct(e,p,x,l,hh)),('hook',prefix,l,root,name)
                    results.append(score)
                bylayer[l].append(torch.stack(results))
            del h,cache
        if validate:
            assert all(torch.equal(keep[k][l],ref[k][l]) for k in DONORS for l in layers)
            del ref
        base.append(torch.stack([obs[k] for k in KEYS0]))
        for l in layers:
            pred.append(torch.stack(bylayer[l]))
            null.append(torch.stack(identity[l]))
    z={}
    add(z,'base',base);add(z,'Y',pred);add(z,'null',null)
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
