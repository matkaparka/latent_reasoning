"""Phase 2: discovery, dose calibration, frozen selection, verification and causal tests."""
from engine import *
import argparse,hashlib,fcntl
F=ip.FAM
G=np.array([.25,.5,1.,1.5,2.],dtype='f4')
def gather(scores,a):
 return np.take_along_axis(scores,np.broadcast_to(a,scores.shape[:-1])[...,None],axis=-1)[...,0]
def win(scores,a):
 return (scores>=gather(scores,a)[...,None]).sum(-1)==1
def value(a,k):
 r=np.arange(len(a['x']));return a['Q'][r,a['P'][r,a[k]]]
def stack(s):return torch.cat(s,0)
def chunks(e,p,ds,h,pref,l,dirs,sz):
 # ds [K,T,D], h [B,T,D]. Repeat whole batches in intervention order.
 b=len(h);rows=[]
 for si in parts(len(ds),1):
  delta=ds[si]
  X=(h[None].float()+delta[:,None]).to(h.dtype).flatten(0,1)
  out=e.read(e.replay(X,l,pref),p)
  rows.append(out.view(len(delta),b,-1))
 return torch.cat(rows,0)
def fit(e,seed,batch):
 a=ip.data(seed,8,'dir');delta=scale=None
 for fam in F:
  p=e.pr(8,fam)
  for arm in ['A','M']:
   ids=p.ids(a,arm)
   for i in parts(len(ids),batch):
    _,h=e.pre(ids[i],p,False)
    if delta is None:
     delta=torch.zeros((e.D,e.tail,e.width),device='cuda');scale=torch.zeros(e.D,device='cuda')
    for j in range(e.D):
     x=h[j+1].float()
     delta[j]+=x.sum(0)*(1 if arm=='M' else -1)
     if arm=='A':scale[j]+=x.square().sum()
 delta/=192
 norm=delta.flatten(1).norm(dim=1)
 ratio=norm/(scale/192).sqrt()
 assert (ratio>0).all()
 k=ratio.cpu().numpy();factors=np.median(k)/k
 sham=torch.stack([normsham(d,seed,l+1) for l,d in enumerate(delta)])
 assert torch.allclose(delta.norm(dim=-1),sham.norm(dim=-1),rtol=2e-5,atol=2e-5)
 return delta,sham,k,factors
def get_dirs(e,seed,batch):
 path=Path('scratch',f'dir_{seed}.npz')
 path.parent.mkdir(exist_ok=True)
 with path.with_suffix('.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if path.exists():
   with np.load(path) as v:
    return T(v['delta']),T(v['sham']),v['rel'],v['factors']
  d,q,k,g=fit(e,seed,batch)
  record(path,delta=arr(d),sham=arr(q),rel=k,factors=g)
  return d,q,k,g
def calibrate(e,seed,batch,replays,fam,arm):
 root=Path('calib');tag=e.name+'_'+str(seed)
 delta,sham,rel,factors=get_dirs(e,seed,batch)
 r=ip.data(seed,8,'cal');a=value(r,'x');p=e.pr(8,fam)
 assert p.tail==e.tail
 Gt=T(G);ids=p.ids(r,arm)
 assert len(ids)==batch==64
 dest=Path('scratch',f'{tag}_{fam}_{arm}');dest.mkdir(exist_ok=True)
 base,h,kv=e.pre(ids,p)
 for start in range(0,e.D,4):
  part=dest/f'b{start:02d}.npz'
  if part.exists():continue
  comp=[]
  for i in range(start,start+4):
   ds=torch.stack([delta[i],-delta[i],sham[i],-sham[i]])
   raw=(ds[:,None]*Gt[None,:,None,None]).flatten(0,1)
   shifts=torch.cat([torch.zeros_like(raw[:1]),raw,raw*float(factors[i])],0)
   z=chunks(e,p,shifts,h[i+1],kv,i+1,None,replays)
   assert torch.equal(base,z[0]), (fam,arm,i+1,'nonzero null')
   comp.append(torch.cat([base[None],z],dim=0))
   if i==0:log('first layer',tag,fam,arm,'GiB',torch.cuda.max_memory_allocated()/2**30)
  record(part,out=arr(torch.stack(comp)))
  log('calibrated',tag,fam,arm,start+4)
 del h,kv
 with Path('scratch',tag+'.merge').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if (root/(tag+'.json')).exists():return
  def files(f,a):return [Path('scratch',f'{tag}_{f}_{a}',f'b{i:02d}.npz') for i in range(0,e.D,4)]
  if not all(file.exists() for fam0 in F for ar in ('A','C') for file in files(fam0,ar)):return
  out=np.stack([np.stack([np.concatenate([np.load(file)['out'] for file in files(fam0,ar)]) for ar in ('A','C')]) for fam0 in F])
  assert out.shape==(3,2,64,42,64,17) and np.array_equal(out[:,:,:,0],out[:,:,:,1])
  select(e,seed,tag,out,a,p,delta,factors,rel,r,root)
def select(e,seed,tag,out,a,p,delta,factors,rel,r,root):
 assert np.isfinite(out[...,1:9]).all()
 scores=out[...,1:9];toks=out[...,0]
 y=win(scores,a)
 anchor=(toks==p.bare[a])
 hit=y.mean((0,-1)); joint=(y[:,0]&y[:,1]).mean((0,-1))
 chosen=[]
 for goal in ['joint','missing']:
  ranks=[]
  for l in range(1,e.D+1):
   for idx,g in enumerate(G):
    m=idx+2;z=idx+12
    target=joint if goal=='joint' else hit[1]
    v=target[l-1,m]-target[l-1,z]
    ranks.append((round(float(v),8),round(float(hit[0,l-1,m]),8),-float(g),-l))
  _,_,gg,ll=max(ranks)
  chosen.append(dict(goal=goal,layer=-ll,gain=-gg,score=max(ranks)[0]))
 # distinct objectives may select exactly the same arm; never choose a runner-up.
 null_rate=float((toks[:,:,:,0]!=toks[:,:,:,1]).mean())
 null_move=float(np.abs(scores[:,:,:,0]-scores[:,:,:,1]).mean())
 record(root/(tag+'.npz'),**save_preds(out),delta=arr(delta),factors=factors,relative=rel,bare=p.bare,space=p.space,G=G)
 record(root/(tag+'.json'),model=e.name,seed=seed,selected=chosen,null_rate=null_rate,null_logit_mae=null_move,
        depth=e.D,relative=rel.tolist(),normalized_gains=factors.tolist(),cal_hash=ip.fingerprint(r),dir_hash=ip.fingerprint(ip.data(seed,8,'dir')))
 log('locked',tag,chosen,'null',null_rate,null_move)
FIXED=[dict(layer=40,gain=2.),dict(layer=48,gain=1.)]
def setup_locked(e,seed,fixed=False):
 tag=e.name+'_'+str(seed); d=Path('calib')
 cfg=json.loads((d/(tag+'.json')).read_text())
 assert cfg['cal_hash']==ip.fingerprint(ip.data(seed,8,'cal'))
 delta=T(np.load(d/(tag+'.npz'))['delta'])
 selected=FIXED if fixed else cfg['selected']
 terms={}
 for i,s in enumerate(selected):
  l,g=s['layer'],s['gain'];d=delta[l-1]
  for op,y in [('pos',d*g),('rev',-d*g),('sham',normsham(d,seed,l)*g)]:
   terms.setdefault(l,[]).append((str(i)+'_'+op,y))
 return terms,selected
def bank(e,p,ids,batch,replays,terms):
 out=[]
 for si in parts(len(ids),batch):
  base,h,kv=e.pre(ids[si],p)
  row={'base':base}
  for l,sub in terms.items():
   unique=[];ix=[]
   for k,v in sub:
    index=next((j for j,d in enumerate(unique) if torch.equal(v,d)),len(unique))
    if index==len(unique):unique.append(v)
    ix.append(index)
   ds=torch.stack([torch.zeros_like(sub[0][1])]+unique)
   vals=chunks(e,p,ds,h[l],kv,l,None,replays)
   row['null_'+str(l)]=vals[0]
   assert torch.equal(vals[0],base)
   row.update({k:vals[ix[j]+1] for j,(k,v) in enumerate(sub)})
  keys=sorted(row)
  out.append(arr(torch.stack([row[k] for k in keys])))
  del h,kv
 return keys,np.concatenate(out,1)
def verify(e,seed,batch,replays,book,fam,cue='space'):
 suf='_colon' if cue=='colon' else ''
 file=Path('verify')/f'{e.name}_{seed}_{book}_{fam}{suf}.npz'
 if file.exists():return
 p=e.pr(8,fam,book,cue)
 if p.tail!=e.tail:raise ValueError((p.tail,e.tail))
 data=ip.data(seed,8,'test');terms,selected=setup_locked(e,seed)
 extra=Path('fixed_all.enable').exists() or (book==0 and Path('fixed_digit.enable').exists())
 if extra:
  old,_=setup_locked(e,seed,True)
  for l,sub in old.items():
   terms.setdefault(l,[]).extend([('legacy'+k,v) for k,v in sub])
 arms={}; vintage={}
 for arm in ['C','A','U','M','N','W','swap','edit','other']:
  if arm in ('C','A'):
   a={k:v.repeat(8,axis=0) for k,v in data.items()}
   ids=p.ids(a,arm,np.tile(np.arange(8),256))
  else:ids=p.ids(data,arm)
  if arm in ('C','A','U','M'):
   keys,v=bank(e,p,ids,batch,replays,terms)
  else:
   v=np.concatenate([arr(e.base(ids[s],p)) for s in parts(len(ids),batch)])[None]
  log('verify',str(file),arm)
  if extra:
   previous=v
   if arm in ('C','A','U','M'):
    def extract(prefix,choices):
     keep=['base']+sorted(set('null_'+str(c['layer']) for c in choices))+[prefix+str(j)+'_'+op for j in (0,1) for op in ('pos','rev','sham')]
     return [key.replace('legacy','') for key in keep],v[[keys.index(key) for key in keep]]
    old_keys,previous=extract('legacy',FIXED)
    keys,v=extract('',selected)
   for k,x in save_preds(previous).items():vintage[arm+'_'+k]=x
  for k,x in save_preds(v).items():
   arms[arm+'_'+k]=x
 if extra:record(Path('fixed')/file.name,keys=np.array(old_keys),bare=p.bare,space=p.space,dataset=ip.fingerprint(data),cue=cue,**vintage)
 record(file,keys=np.array(keys),bare=p.bare,space=p.space,dataset=ip.fingerprint(data),cue=cue,**arms)
 log('verified',str(file))
def baseline(e,seed,batch,n):
 file=Path('base')/f'{e.name}_{seed}_{n}.npz'
 if file.exists():return
 a=ip.data(seed,n,'test')
 arms=['A','C','M','one','missing','missingU','swap','other','edit','N','W','U']
 pack={}
 for book in range(3):
  for f in F:
   p=e.pr(n,f,book)
   pack[str(book)+'_bare']=p.bare;pack[str(book)+'_space']=p.space
   for arm in arms:
    ids=p.ids(a,arm)
    y=np.concatenate([arr(e.base(ids[s],p)) for s in parts(len(ids),batch)])
    for k,x in save_preds(y).items():pack[f'{book}_{f}_{arm}_{k}']=x
 record(file,dataset=ip.fingerprint(a),arms=arms,**pack)
 log('baseline',str(file))

def causal(e,seed,batch,fam):
 file=Path('causal')/f'{e.name}_{seed}_{fam}.npz'
 if file.exists():return
 p=e.pr(8,fam)
 a=ip.data(seed,8,'test')
 rewrite={k:v.copy() for k,v in a.items()}
 rewrite['P']=ip.tables(a,'swap')[0];rewrite['Q']=ip.tables(a,'W')[1]
 assert np.array_equal(value(a,'x'),value(rewrite,'x'))
 patterns={'A':p.ids(a,'A'),'swap':p.ids(a,'swap'),'rewrite':p.ids(rewrite,'A'),'edit':p.ids(a,'edit'),
           'other':p.ids(a,'other'),'C':p.ids(a,'C','u'),'U':p.ids(a,'U')}
 pk={}
 for target,donors in [('A',['swap','rewrite','edit','other']),('C',['U'])]:
  patches=[];uncut=[]
  for si in parts(len(a['x']),batch):
   base,h,kv=e.pre(patterns[target][si],p)
   pair=[e.pre(patterns[d][si],p,False) for d in donors]
   uncut.append(arr(torch.stack([base]+[o for o,_ in pair])))
   rows=[]
   for l in range(1,e.D+1):
    # Transplant the last token only. The recipient retains every other position.
    z=torch.stack([h[l].clone() for _ in range(len(pair)+1)])
    for j,(_,hh) in enumerate(pair):z[j+1,:,-1]=hh[l][:,-1]
    y=torch.cat([e.read(e.replay(hh,l,kv),p) for hh in z],0)
    assert torch.equal(y[:len(base)],base)
    rows.append(y.view(len(pair)+1,len(base),-1))
   log("patch",seed,fam,target,si.start)
   patches.append(arr(torch.stack(rows)));del h,kv,pair
  pk[target+'_keys']=[target]+donors
  for key,rows,axis in [('patch',patches,2),('base',uncut,1)]:
   for k,val in save_preds(np.concatenate(rows,axis)).items():pk[target+'_'+key+'_'+k]=val
 record(file,dataset=ip.fingerprint(a),bare=p.bare,space=p.space,**pk)
 log('causal',file)
def run(e,phase,seed,batch,replays,items=None):
 if phase=='calib':
  for it in (items or [f+a for f in F for a in ('A','C')]):
   if not Path('calib',f'{e.name}_{seed}.json').is_file():calibrate(e,seed,batch,replays,it[:-1],it[-1])
 if phase=='base':
  for n in (items or ip.NS):
   baseline(e,seed,min(batch,32) if int(n)>8 else batch,int(n))
 if phase=='causal':
  for f in (items or F):causal(e,seed,batch,f)
 if phase=='verify':
  for item in (items or [f'{b}{f}' for b in range(4) for f in F]):
   b,f=int(item[0]),item[1:]
   verify(e,seed,batch,replays,min(b,2),f,'colon' if b==3 else 'space')
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--model',choices=['q27'],required=True)
 ap.add_argument('--phase',default='calib,base,causal,verify')
 ap.add_argument('--seed',type=int,required=True)
 ap.add_argument('--batch',type=int,default=64)
 ap.add_argument('--replays',type=int,default=128)
 ap.add_argument('--items',nargs='*')
 args=ap.parse_args()
 e=Engine(args.model)
 for phase in args.phase.split(','):run(e,phase,args.seed,args.batch,args.replays,args.items)
 log('done',args.model,args.seed,'GB peak',torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':main()
