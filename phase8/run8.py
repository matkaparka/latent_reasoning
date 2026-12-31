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

from pre8 import manifest8
from design8 import generate8, ARMS8
from rotate import process8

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
    fresh=json.loads(Path('inputs8.json').read_text())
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
                        banks,_,bspans=generate8(p,g,seed)
                        assert bspans==spans and fresh[label]==manifest8(banks)
                        assert all(np.array_equal(ids[l][k],banks[l]['Mx'][k]) for k in ARMS8 for l in banks)
                        short={l:{v:{k:a[:B].copy() for k,a in b.items()} for v,b in u.items()} for l,u in banks.items()}
                        del banks
                        stored[label]=(p,{a:{k:v[:B].copy() for k,v in u.items()} for a,u in ids.items()},spans,short)
                        del ids
                    p,batch,spans,short=stored[label]
                    start=time.monotonic();log('begin',tag)
                    z=process8(e,p,batch,short,spans,key,seed==0 and fam=='num',L,direct,save_preds,log)
                    dur=time.monotonic()-start
                    record(path,**z,seconds=dur,bare=p.bare,gpu=int(GPU))
                    log('done',tag,round(dur,2),'s GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'checks',z['checked'])
    log('finished',MODEL,GPU)
if __name__=='__main__':main()
