"""Qwen3.8-27B full-sequence transplant experiment. No fitted layer selection."""
import hashlib, time, subprocess, importlib.metadata as im
from design import *
from precheck import digest
from engine import Engine, record, parts, arr, log, save_preds, torch, Path, json
B=64
D=Path('patch')
FILES=('run3.py','design.py','engine.py','inputs_phase.py','inputs.json','precheck.py','weights.json','go.sh')
def hashfile(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def combined(a,d,s):
    if s=='last':
        return torch.cat([a[:,:-1],d[:,-1:]],1)
    if s=='rest':
        return torch.cat([d[:,:-1],a[:,-1:]],1)
    assert s=='all'
    return d

def direct(e,p,ids,l,h):
    def patch(m,args,y):
        y[:,-e.tail:]=h
    hook=e.layers[l-1].register_forward_hook(patch,prepend=True)
    try: return e.base(ids,p)
    finally: hook.remove()

def batch(e,p,ids,keys,validate):
    root=keys[0]
    base,h,cache=e.pre(ids[root],p)
    res=torch.empty((len(LAYERS),len(SCOPES),len(keys),len(base),base.shape[1]),dtype=base.dtype,device=base.device)
    complete=[base]
    for li,l in enumerate(LAYERS):
        y=e.read(e.replay(h[l],l,cache),p)
        assert torch.equal(base,y),'nonzero null replay'
        # Each scope is identical for the identity donor. Execute once per layer.
        res[li,:,0]=y
    for ki,tag in enumerate(keys[1:],1):
        f,donor=e.pre(ids[tag],p,False)
        complete.append(f)
        for li,l in enumerate(LAYERS):
            for si,s in enumerate(SCOPES):
                mixed=combined(h[l],donor[l],s)
                y=e.read(e.replay(mixed,l,cache),p)
                if validate and tag=='plus':
                    z=direct(e,p,ids[root],l,mixed)
                    assert torch.equal(y,z),('nonzero patch validation',tag,l,s)
                res[li,si,ki]=y
        del donor
    return arr(torch.stack(complete)),arr(res)

def run(e,seed,fam,manifest):
    p=e.pr(8,fam)
    a=ip.data(seed,8,'test')
    ids,v=inputs(p,a,seed)
    both,_=make(a,seed)
    names=A_KEYS+C_KEYS
    fingerprints={k:digest(ids[k]) for k in names}
    assert fingerprints==manifest[f'{seed}_{fam}']
    target=D/f'q27_{seed}_{fam}.npz'
    if target.exists():return
    info=dict(dataset=ip.fingerprint(a),v=v,bare=p.bare,space=p.space,layers=LAYERS,scopes=SCOPES,
              ids_sha256=[fingerprints[k] for k in names],table_sha256=[digest(both[k]) for k in names])
    accum={}
    for sl in parts(256,B):
        small={k:t[sl] for k,t in ids.items()}
        label=f'{seed}_{fam}_{sl.start}'
        file=Path('work')/(label+'.npz')
        if not file.exists():
            t=time.monotonic()
            z={}
            for keys in (A_KEYS,C_KEYS):
                base,patch=batch(e,p,small,keys,label=='0_num_0')
                for kind,rows in [('base',base),('patch',patch)]:
                    for name,y in save_preds(rows).items():
                        z[f'{keys[0]}_{kind}_{name}']=y
            record(file,**z)
            log('batch',label,'s',round(time.monotonic()-t,2),'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
        with np.load(file) as z:
            for k in z.files:
                accum.setdefault(k,[]).append(z[k])
    for key,items in accum.items():
        info[key]=np.concatenate(items,axis=1 if '_base_' in key else 3)
    record(target,A_keys=A_KEYS,C_keys=C_KEYS,**info)
    log('finished',target)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    t=time.monotonic()
    deps={k:im.version(k) for k in ['torch','transformers','numpy','accelerate','fla-core','flash-linear-attention','einops','triton','tokenizers']}
    assert deps['transformers']=='5.20.2' and deps['triton']=='3.9.0' and deps['fla-core']=='0.6.2'
    hashes={f:hashfile(f) for f in FILES}
    if Path('provenance.json').exists():
        old=json.loads(Path('provenance.json').read_text())
        assert hashes==old['hashes'] and deps==old['dependencies']
    e=Engine('q27')
    assert e.types[51]=='full_attention' and e.types[50]=='linear_attention'
    log('model loaded, full attention after blocks',[i+1 for i,s in enumerate(e.types) if s=='full_attention'])
    manifest=json.loads(Path('inputs.json').read_text())
    meta=dict(dependencies=deps,hashes=hashes,layers=LAYERS,scopes=SCOPES,types=e.types,batch=B,device=torch.cuda.get_device_name(),
              cuda=torch.version.cuda,model='Qwen/Qwen3.8-27B',arm_order=A_KEYS+C_KEYS)
    record('provenance.json',**meta)
    for seed in ip.SEEDS:
        for fam in ip.FAM:
            run(e,seed,fam,manifest)
    shards={str(f):hashfile(f) for f in sorted(D.glob('q27*.npz'))}
    assert len(shards)==9
    record('complete.json',shards=shards,seconds_this_process=time.monotonic()-t,**meta)
    log('COMPLETE',len(shards),round(time.monotonic()-t,2))

if __name__=='__main__':main()
