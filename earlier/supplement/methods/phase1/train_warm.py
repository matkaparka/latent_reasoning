"""Dense MiniMind-style causal lookup. No downloads. One local process per GPU."""
import argparse, gc, hashlib, itertools, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODELS={'d4':(4,768,2432),'d8':(8,768,2432),'d12':(12,768,2432),'d16':(16,768,2432),
        'm4':(4,1024,3648),'m12':(12,640,1952),'m16':(16,576,1600)}
SEEDS=[7301,7302,7303]
MODES=['answer','middle','recover']
JOBS=[(m,s,o) for s in SEEDS for o in MODES for m in MODELS]
STAGES=[0,.01,.025,.05,.10,.20,.40,.60,.80,1.]
VERSION='lookup-causal-warm1'
VOCAB=6400
LENGTH=64


def log(*args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*args,flush=True)


def atomic(path,fn):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        fn(f)
    os.replace(tmp,path)


def dump(path,data):
    atomic(path,lambda f:f.write(json.dumps(data,indent=1,allow_nan=False).encode()))


def cpu(t):
    return t.detach().cpu().numpy()


class RMS(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.g=nn.Parameter(torch.ones(d))

    def forward(self,x):
        return F.rms_norm(x,(x.size(-1),),self.g.to(x.dtype),1e-6)


def rotate(x,cos,sin):
    a,b=x.chunk(2,-1)
    return torch.cat((a*cos-b*sin,b*cos+a*sin),-1)


class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.a=RMS(d)
        self.b=RMS(d)
        self.qnorm=RMS(d//8)
        self.knorm=RMS(d//8)
        self.qkv=nn.Linear(d,d*2,bias=False)
        self.proj=nn.Linear(d,d,bias=False)
        self.up=nn.Linear(d,h*2,bias=False)
        self.down=nn.Linear(h,d,bias=False)

    def forward(self,x,cos,sin):
        b,n,d=x.shape
        q,k,v=self.qkv(self.a(x)).view(b,n,16,d//8).transpose(1,2).split((8,4,4),1)
        q=rotate(self.qnorm(q),cos,sin)
        k=rotate(self.knorm(k),cos,sin)
        # Fused SDPA without materializing the score matrix.
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        x=x+self.proj(a.transpose(1,2).reshape(b,n,d))
        gate,val=self.up(self.b(x)).chunk(2,-1)
        return x+self.down(F.silu(gate)*val)


class Net(nn.Module):
    def __init__(self,arch):
        super().__init__()
        L,d,h=arch
        self.depth=L
        self.embed=nn.Embedding(VOCAB,d)
        self.blocks=nn.ModuleList([Block(d,h) for _ in range(L)])
        self.norm=RMS(d)
        head=d//8
        ph=torch.arange(LENGTH)[:,None]*1.e6**(-torch.arange(0,head,2).float()/head)
        self.register_buffer('co',ph.cos(),persistent=False)
        self.register_buffer('si',ph.sin(),persistent=False)
        for p in self.parameters():
            if p.ndim>1: nn.init.normal_(p,std=.02)
        for block in self.blocks:
            for linear in (block.down,block.proj):
                linear.weight.data.mul_((2*L)**-.5)

    def start(self,ids):
        return self.embed(ids).to(torch.bfloat16 if ids.is_cuda else torch.float32)

    def stack(self,x,start=0,save=None):
        co,si=self.co.to(x.dtype),self.si.to(x.dtype)
        for l in range(start,self.depth):
            x=self.blocks[l](x,co,si)
            if save is not None:
                save.append(x)
        return x

    def head(self,h):
        return F.linear(self.norm(h),self.embed.weight)

    def forward(self,ids,middle=False):
        x=self.stack(self.start(ids))
        return self.head(x[:,48:] if middle else x[:,49::2])


def make_data(device,tiny=False):
    # Exclude entire original/swap P tables from the training distribution.
    rng=np.random.default_rng(2026123117)
    perm=np.asarray(list(itertools.permutations(range(8))),dtype=np.int64)
    seen=set()
    def split(n):
        picks=[]
        x=np.tile(np.arange(8),n//8)
        rng.shuffle(x)
        for slot in x:
            j,u=rng.choice(np.delete(np.arange(8),slot),2,replace=False)
            while True:
                p=rng.permutation(8)
                swaps=[p,p.copy(),p.copy()]
                for arr,i,k in [(swaps[1],slot,j),(swaps[2],j,u)]:
                    arr[i],arr[k]=arr[k],arr[i]
                keys=[tuple(a) for a in swaps]
                if seen.isdisjoint(keys):
                    seen.update(keys)
                    break
            picks.append([*p,j,u])
        a=np.asarray(picks)
        def order():
            return rng.random((n,8)).argsort(1)
        data=dict(p=a[:,:8],q=order(),po=order(),qo=order(),queries=order(),x=x,j=a[:,8],u=a[:,9])
        return {k:torch.from_numpy(v.copy()).to(device) for k,v in data.items()}
    cal=split(16 if tiny else 2048)
    test=split(16 if tiny else 1024)
    train=np.asarray([p for p in perm if tuple(p) not in seen])
    assert len(train)==40320-len(seen)
    return torch.as_tensor(train,device=device),cal,test


def take(a,x):
    return a.gather(1,x[:,None]).squeeze(1)


def change(a,x,v):
    return a.scatter(1,x[:,None],v[:,None])


def swap(a,x,j):
    return change(change(a,x,take(a,j)),j,take(a,x))


def encode(p,q,po,qo,queries):
    # Token domains 0..7 key, 8..15 room, 16..23 exit, 24/25 separators, 26 readout.
    left=torch.stack((po,p.gather(1,po)+8,torch.full_like(po,24)),2)
    right=torch.stack((qo+8,q.gather(1,qo)+16,torch.full_like(qo,25)),2)
    tail=torch.stack((queries,torch.full_like(queries,26)),2)
    return torch.cat([a.flatten(1) for a in (left,right,tail)],1)


def train_batch(pool,batch,g):
    dev=pool.device
    p=pool[torch.randint(len(pool),(batch,),device=dev,generator=g)]
    q,po,qo,queries=torch.rand((4,batch,8),device=dev,generator=g).argsort(-1).unbind(0)
    x,j=torch.rand((batch,8),device=dev,generator=g).argsort(-1)[:,:2].unbind(1)
    edited=torch.rand((batch,),device=dev,generator=g)<.20
    pc=change(p,x,torch.where(edited,take(p,j),take(p,x)))
    ids=encode(pc,q,po,qo,queries)
    rooms=pc.gather(1,queries)
    new=q.gather(1,rooms)+16
    old=q.gather(1,p.gather(1,queries))+16
    mask=(~edited[:,None])|(queries==x[:,None])
    return ids,rooms+8,new,old,mask,edited


def train_loss(net,data,mode):
    ids,room,new,old,mask,_=data
    middle=mode=='middle'
    y=old if mode=='recover' else new
    if middle:
        y=torch.stack((room,y),2).flatten(1)
        mask=mask.repeat_interleave(2,1)
    logits=net(ids,middle)
    # Equal program weights. Each affected row receives the entire example weight.
    losses=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view_as(y)
    return ((losses*mask).sum(1)/mask.sum(1)).mean()


def variants(d):
    p,q,x,j,u=(d[k] for k in ('p','q','x','j','u'))
    a,t,b,c=take(q,take(p,x)),take(p,x),take(q,take(p,j)),take(q,take(p,u))
    r=take(p,j)
    pc=change(p,x,r)
    ps=swap(p,x,j)
    changes={'clean':(p,q),'copy':(pc,q),'swap':(ps,q),'other':(change(pc,u,t),q),
             'rewrite':(ps,swap(q,t,r)),'sham':(swap(p,j,u),swap(q,r,take(p,u)))}
    ids={k:encode(z,w,d['po'],d['qo'],d['queries']) for k,(z,w) in changes.items()}
    f={k:w.gather(1,z) for k,(z,w) in changes.items()}
    assert torch.equal(f['clean'],f['rewrite']) and torch.equal(f['clean'],f['sham'])
    meta=dict(x=x,j=j,u=u,a=a,b=b,c=c,t=t,r=r,f=f['clean'],queries=d['queries'],
              target=(d['queries']==x[:,None]).long().argmax(-1))
    return ids,f,meta


def amp(dev):
    return torch.autocast('cuda',torch.bfloat16,enabled=dev.type=='cuda')


def predict(logits):
    y=logits.argmax(-1)-16
    return torch.where((y>=0)&(y<8),y,-1)


@torch.inference_mode()
def stage(net,d,batch):
    # Always use the separate calibration split to record trajectories.
    net.eval()
    device=d['p'].device
    ids,f,m=variants(d)
    results={}
    outputs=[]
    for op in ('clean','copy','swap'):
        with amp(device):
            raw=torch.cat([predict(net(chunk)) for chunk in ids[op].split(batch)])
        z=torch.empty_like(raw).scatter_(1,d['queries'],raw)
        outputs.append(cpu(z).astype('i1'))
        hits=z==f[op]
        results[op+'_all']=float(hits.all(1).float().mean())
        results[op+'_cells']=float(hits.float().mean())
        h=take(z,m['x'])
        results[op+'_a']=float((h==m['a']).float().mean())
        results[op+'_b']=float((h==m['b']).float().mean())
        results[op+'_invalid']=float((z<0).float().mean())
    net.train()
    return results,np.stack(outputs)


def paired(h,index,positions):
    return torch.stack([h[index,positions],h[index,positions+1]],1)


@torch.inference_mode()
def states(net,ids,meta,batch,allpos=False):
    dev=ids.device
    hidden=[]
    logits=[]
    with amp(dev):
        for start in range(0,len(ids),batch):
            block=ids[start:start+batch]
            where=48+meta['target'][start:start+batch]*2
            i=torch.arange(len(block),device=dev)
            h=[net.start(block)]
            last=net.stack(h[0],save=h)
            hidden.append(torch.stack([paired(z,i,where) for z in h]))
            raw=net.head(last[:,49::2])
            logits.append(torch.cat([raw.argmax(-1,keepdim=True).float(),raw[:,:,16:24].float()],-1))
    return torch.cat(hidden,1),torch.cat(logits,0)


def layer_probes(train,test,ct,tt):
    # Fit one training-split-only ridge readout per layer and position.
    # Orthogonal targets are represented by separate one-hot matrices in the same solve.
    test_y=torch.stack((tt['t'],tt['a']),1)
    train_y=torch.stack((ct['t'],ct['a']),1)
    order=np.random.default_rng(87721).permutation(len(train_y))
    y=F.one_hot(train_y,8).flatten(1).float()
    y=torch.cat((y,y[order]),1)
    y=y-y.mean(0)
    result=[]
    for l in range(len(train)):
        layer=[]
        for pos in range(2):
            x=F.normalize(train[l,:,pos].float(),dim=-1)*math.sqrt(train.size(-1))
            z=F.normalize(test[l,:,pos].float(),dim=-1)*math.sqrt(train.size(-1))
            mean=x.mean(0)
            x=x-mean
            z=z-mean
            cov=x.T@x
            grid=cov.diagonal().mean().clamp_min(1.)*.1
            cov.diagonal().add_(grid)
            weights=torch.linalg.solve(cov,x.T@y)
            layer.append((z@weights).view(len(z),4,8).argmax(2))
        result.append(torch.stack(layer,1))
    return torch.stack(result)


@torch.inference_mode()
def patch_layers(net,ids,d,donors,batch):
    # Read clean, transplant same-query residuals from equivalent rewrites.
    # Heads stay tied. The receiver's two tables are never modified.
    dev=ids.device
    pred=[]
    for start in range(0,len(ids),batch):
        block=ids[start:start+batch]
        end=start+len(block)
        i=torch.arange(len(block),device=dev)
        pos=48+d['target'][start:end]*2
        with amp(dev):
            h=[net.start(block)]
            net.stack(h[0],save=h)
            layers=[]
            for l,orig in enumerate(h):
                x=orig.repeat(len(donors),1,1)
                offset=len(block)
                for j,source in enumerate(donors):
                    row=x[j*offset:(j+1)*offset]
                    row[i,pos]=source[l,start:end,0]
                    row[i,pos+1]=source[l,start:end,1]
                state=net.stack(x,l)
                raw=net.head(state[torch.arange(len(state),device=dev),(pos+1).repeat(len(donors))])
                layers.append(torch.cat((raw.argmax(-1,keepdim=True).float(),raw[:,16:24].float()),1).view(len(donors),len(block),9))
            pred.append(torch.stack(layers))
    return torch.cat(pred,2)


@torch.inference_mode()
def evaluate(net,cal,test,batch):
    net.eval()
    ids,f,m=variants(test)
    cal_ids,_,cm=variants(cal)
    ch,_=states(net,cal_ids['clean'],cm,batch)
    th,clean=states(net,ids['clean'],m,batch)
    probes=layer_probes(ch,th,cm,m)
    output={k:cpu(v).astype('i1') for k,v in m.items()}
    output['probes']=cpu(probes).astype('i1')
    pred=[]
    sources=[]
    ops=list(ids)
    for op in ops:
        if op=='clean':
            scores=clean
        else:
            hs,scores=states(net,ids[op],m,batch)
            if op in ('swap','rewrite','sham'):
                sources.append(hs)
        pred.append(scores)
    # Unchanged x, unchanged answer vs changed room, unchanged answer.
    patched=patch_layers(net,ids['clean'],m,sources,batch)
    all_scores=torch.stack(pred)
    output.update(ops=np.array(ops),truth=np.stack([cpu(f[k]) for k in ops]).astype('i1'),
                  full=cpu(all_scores[...,0]).astype('i2'),scores=cpu(all_scores[...,1:]),
                  patch_full=cpu(patched[...,0]).astype('i2'),patch_scores=cpu(patched[...,1:]),
                  patch_ops=np.array(['swap','rewrite','sham']))
    # Pre-block embeddings must be identical in all arms at these positions.
    clean_id=all_scores[0,torch.arange(len(m['x']),device=m['x'].device),m['target'],0]
    output['zero_mismatch']=int((patched[0,:,:,0]!=clean_id[None]).sum())
    return output

def split_jobs(workers):
    bins=[[] for _ in range(workers)]
    costs=[0]*workers
    def cost(t):
        l,d,h=MODELS[t[0]]
        return l*(3*d*d+3*d*h+1100*d)*(1.08 if t[-1]=='middle' else 1)
    for item in sorted(JOBS,key=cost,reverse=True):
        k=min(range(workers),key=costs.__getitem__)
        bins[k].append(item)
        costs[k]+=cost(item)
    return bins


def schedule(step,steps,lr):
    warm=max(1,int(.05*steps))
    if step<=warm:
        return lr*step/warm
    progress=(step-warm)/(steps-warm)
    return lr*(.15+.85*.5*(1+math.cos(math.pi*progress)))


def one(args,job,device,data):
    model,seed,mode=job
    arch=MODELS[model]
    name=f'{model}_{seed}_{mode}'
    root=args.out
    status=root/(name+'.json')
    last=root/(name+'.resume')
    if not args.benchmark and status.exists():
        info=json.loads(status.read_text())
        if info['steps']!=args.steps or info['batch']!=args.batch or info['version']!=VERSION:
            raise RuntimeError('Existing run has incompatible settings')
        for suffix in ('.npz','.pt'):
            assert (root/(name+suffix)).exists()
        log('complete',name)
        return
    pool,cal,test=data
    torch.manual_seed(seed)
    net=Net(arch).to(device)
    parameters=sum(p.numel() for p in net.parameters())
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.05,betas=(.9,.95),fused=device.type=='cuda')
    g=torch.Generator(device=device).manual_seed(seed+581472)
    steps=args.benchmark or args.steps
    config=dict(version=VERSION,seed=seed,model=model,mode=mode,arch=list(arch),parameters=parameters,
                batch=args.batch,micro=args.micro,steps=steps,tokens=args.batch*steps*LENGTH,
                lr=args.lr,train_P=len(pool),cal=len(cal['p']),test=len(test['p']))
    manifest=dict(**config,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu')
    log('start',name,json.dumps(manifest))
    stages=sorted(set(round(t*steps) for t in STAGES))
    cursor=0
    curves=[]
    arrays=[]
    losses=[]
    elapsed=0.
    total_edited=0
    if not args.benchmark and last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if config!=ck['config']:raise RuntimeError('Incompatible checkpoint '+str(last))
        net.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        g.set_state(ck['rng'])
        cursor=ck['cursor']
        losses=ck['losses']
        curves=ck['curves']
        arrays=ck['arrays']
        total_edited=ck['edited']
        elapsed=ck['seconds']
        del ck
        log('resuming',name,cursor)
    clock=time.perf_counter()
    def since():
        return elapsed+time.perf_counter()-clock
    def measure(stage_step):
        point,outputs=stage(net,{k:v[:min(512,len(v))] for k,v in cal.items()},args.eval_batch)
        point.update(step=stage_step,tokens=stage_step*args.batch*LENGTH,wall=since())
        curves.append(point)
        arrays.append(outputs)
        log('stage',name,stage_step,json.dumps(point))
        dump(root/(name+'.curve.json'),dict(**manifest,curve=curves))
    steps_to_save=args.save_every
    if not cursor and not args.benchmark:
        measure(0)
    net.train()
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    start_step=cursor
    first=clock
    last_loss=[]
    edit_buffer=[]
    for step in range(cursor+1,steps+1):
        for group in optimizer.param_groups:
            group['lr']=schedule(step,steps,args.lr)
        optimizer.zero_grad(set_to_none=True)
        x=train_batch(pool,args.batch,g)
        # Training-only intervention with a separate, per-step generator.
        # Coupled to the original clean examples. No teacher hint on any conflict.
        if step*2<steps and mode=='middle':
            hints=torch.Generator(device=device).manual_seed(1010000007+100000*seed+step)
            prob=min(1.,(.50-step/steps)/.35)
            show=(torch.rand(x[1].shape,generator=hints,device=device)<prob)&(~x[-1][:,None])
            x[0][:,49::2]=torch.where(show,x[1],x[0][:,49::2])
        edit_buffer.append(x[-1].sum())
        total=0
        for off in range(0,args.batch,args.micro):
            values=tuple(v[off:off+args.micro] for v in x)
            with amp(device):
                loss=train_loss(net,values,mode)*(len(values[0])/args.batch)
            loss.backward()
            total=total+loss.detach()
        last_loss.append(total)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        save_now=(step%steps_to_save==0 or step==steps) and not args.benchmark
        if step in stages or step%args.log_every==0 or step==start_step+3 or save_now:
            recent=cpu(torch.stack(last_loss)).tolist()
            total_edited+=int(torch.stack(edit_buffer).sum())
            edit_buffer=[]
            last_loss=[]
            if not np.isfinite(recent).all(): raise FloatingPointError(name+' loss')
            losses.extend(recent)
            if step==start_step+3:
                first=time.perf_counter()
            rate=(step-start_step-3)*args.batch*LENGTH/max(1e-9,time.perf_counter()-first) if step>start_step+3 else 0
            peak=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else 0.
            log('bench' if args.benchmark else 'train',name,step,'loss',round(np.mean(recent),5),
                'tok/s',int(rate),'GiB',round(peak,2),'elapsed',round(since(),2))
            if step in stages and not args.benchmark:
                measure(step)
            if save_now:
                ck=dict(config=config,model=net.state_dict(),optimizer=optimizer.state_dict(),
                        rng=g.get_state(),cursor=step,losses=losses,curves=curves,arrays=arrays,
                        edited=total_edited,seconds=since())
                atomic(last,lambda f:torch.save(ck,f))
                if step<steps and not args.smoke:
                    atomic(root/(name+f'.{step}.pt'),lambda f:torch.save(dict(
                        step=step,config=config,weights={k:v.detach().cpu().to(torch.bfloat16) for k,v in net.state_dict().items()}),f))
                del ck
    if args.benchmark:
        return
    del optimizer
    gc.collect()
    train_time=since()
    if not args.smoke:
        atomic(root/(name+'.pt'),lambda f:torch.save(dict(config=config,weights={
             k:v.detach().cpu().to(torch.bfloat16) for k,v in net.state_dict().items()}),f))
    results=evaluate(net,cal,test,args.eval_batch)
    results.update(stage_pred=np.stack(arrays),losses=np.asarray(losses,dtype='f4'),stage_steps=np.array(stages))
    atomic(root/(name+'.npz'),lambda f:np.savez_compressed(f,**results))
    dump(status,dict(**manifest,curve=curves,edited=total_edited,train_seconds=train_time,
                     total_seconds=since(),zero_mismatch=results['zero_mismatch']))
    if last.is_file():last.unlink()
    log('finished',name,round(since(),2),'layer0_mismatches',results['zero_mismatch'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('warm_run'))
    ap.add_argument('--worker',type=int,default=0)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--batch',type=int,default=512)
    ap.add_argument('--steps',type=int,default=None)
    ap.add_argument('--micro',type=int,default=None)
    ap.add_argument('--eval-batch',type=int,default=96)
    ap.add_argument('--lr',type=float,default=.00045)
    ap.add_argument('--save-every',type=int,default=768)
    ap.add_argument('--log-every',type=int,default=100)
    ap.add_argument('--benchmark',type=int,default=0)
    ap.add_argument('--bench-model',choices=list(MODELS),default='d16')
    ap.add_argument('--bench-mode',choices=MODES,default='middle')
    ap.add_argument('--only',help='comma-separated job names, e.g. d8_7301_answer')
    ap.add_argument('--smoke',action='store_true',help='tiny CPU plumbing check, outputs in a temporary directory')
    ap.add_argument('--list',action='store_true')
    args=ap.parse_args()
    assert 0<=args.worker<args.workers
    jobs=[t for t in split_jobs(args.workers)[args.worker] if t[2]=='middle']
    if args.only:
        chosen=args.only.split(',')
        jobs=[job for job in jobs if '_'.join(map(str,job)) in chosen]
    if args.list:
        for w,shard in enumerate(split_jobs(args.workers)):print(w,['%s_%s_%s'%j for j in shard])
        return
    torch.set_num_threads(2)
    if args.smoke:
        import tempfile
        tmp=tempfile.TemporaryDirectory()
        args.out=Path(tmp.name)
        MODELS['tiny']=(2,64,128)
        jobs=[('tiny',7301,o) for o in MODES]
        args.steps,args.batch,args.eval_batch=3,4,8
        device=torch.device('cpu')
    else:
        assert torch.cuda.is_available()
        device=torch.device('cuda')
    if args.benchmark:
        jobs=[(args.bench_model,7301,args.bench_mode)]
    if not args.benchmark:
        args.out.mkdir(exist_ok=True,parents=True)
    args.steps=args.steps or math.ceil(100663296/(args.batch*LENGTH))
    args.micro=args.micro or args.batch
    assert args.steps>0 and 0<args.micro<=args.batch
    data=make_data(device,args.smoke)
    log('jobs',jobs)
    for job in jobs:
        one(args,job,device,data)
        gc.collect()
        if device.type=='cuda':
            torch.cuda.empty_cache()
    if args.smoke:
        for mode in MODES:
            with np.load(args.out/f'tiny_7301_{mode}.npz') as z:
                assert z['zero_mismatch']==0 and z['probes'].shape==(3,16,2,4)
                assert np.isfinite(z['patch_scores']).all() and len(z['losses'])==3
        tmp.cleanup()
        log('PASS')


if __name__=='__main__':main()
