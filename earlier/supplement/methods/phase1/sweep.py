"""Phase 1: discovery, dose calibration, frozen selection, verification and causal tests."""
from engine import *
import argparse,hashlib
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
def calibrate(e,seed,batch,replays):
 root=Path('calib');tag=e.name+'_'+str(seed)
 delta,sham,rel,factors=fit(e,seed,batch)
 r=ip.data(seed,8,'cal');a=value(r,'x')
 # condition order: unmodified HF, cached no-op, raw +,raw -,sham +,sham -,then norm-scaled in same order.
 Gt=T(G)
 shifts=[]
 for i in range(e.D):
  ds=torch.stack([delta[i],-delta[i],sham[i],-sham[i]])
  raw=(ds[:,None]*Gt[None,:,None,None]).flatten(0,1)
  shifts.append(torch.cat([torch.zeros_like(raw[:1]),raw,raw*float(factors[i])],0))
 log('directions',rel.min(),rel.max())
 fs=[]
 for fam in F:
  p=e.pr(8,fam)
  assert p.tail==e.tail
  ar=[]
  for arm in ['A','C']:
   ids=p.ids(r,arm);bs=[]
   for si in parts(len(ids),batch):
    base,h,kv=e.pre(ids[si],p)
    ob=[]
    for l in range(1,e.D+1):
     s=chunks(e,p,shifts[l-1],h[l],kv,l,None,replays)
     ob.append(torch.cat([base[None],s],dim=0))
    bs.append(arr(torch.stack(ob)))
    del h,kv
   ar.append(np.concatenate(bs,axis=2))
   log('calibration',tag,fam,arm)
  fs.append(np.stack(ar))
 out=np.stack(fs) # fam,arm,layer,variant,64,features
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
def setup_locked(e,seed):
 tag=e.name+'_'+str(seed); d=Path('calib')
 cfg=json.loads((d/(tag+'.json')).read_text())
 assert cfg['cal_hash']==ip.fingerprint(ip.data(seed,8,'cal'))
 delta=T(np.load(d/(tag+'.npz'))['delta'])
 selected=cfg['selected']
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
   ds=torch.stack([torch.zeros_like(sub[0][1])]+[v for k,v in sub])
   vals=chunks(e,p,ds,h[l],kv,l,None,replays)
   row['null_'+str(l)]=vals[0]
   row.update({k:vals[j+1] for j,(k,v) in enumerate(sub)})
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
 arms={}
 for arm in ['C','A','U','M','N','W','swap','edit','other']:
  if arm in ('C','A'):
   a={k:v.repeat(8,axis=0) for k,v in data.items()}
   ids=p.ids(a,arm,np.tile(np.arange(8),256))
  else:ids=p.ids(data,arm)
  if arm in ('C','A','U','M'):
   keys,v=bank(e,p,ids,batch,replays,terms)
  else:
   v=np.concatenate([arr(e.base(ids[s],p)) for s in parts(len(ids),batch)])[None]
  for k,x in save_preds(v).items():
   arms[arm+'_'+k]=x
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
    rows.append(y.view(len(pair)+1,len(base),-1))
   patches.append(arr(torch.stack(rows)));del h,kv,pair
  pk[target+'_keys']=[target]+donors
  for key,rows,axis in [('patch',patches,2),('base',uncut,1)]:
   for k,val in save_preds(np.concatenate(rows,axis)).items():pk[target+'_'+key+'_'+k]=val
 record(file,dataset=ip.fingerprint(a),bare=p.bare,space=p.space,**pk)
 log('causal',file)
def run(e,phase,seed,batch,replays,items=None):
 if phase=='calib':
  if not Path('calib',f'{e.name}_{seed}.json').is_file():calibrate(e,seed,batch,replays)
 if phase=='base':
  for n in (items or ip.NS):
   baseline(e,seed,min(batch,32) if int(n)>8 else batch,int(n))
 if phase=='causal':
  for f in (items or F):causal(e,seed,min(batch,32) if e.name=='l8' else batch,f)
 if phase=='verify':
  for item in (items or [f'{b}{f}' for b in range(4) for f in F]):
   b,f=int(item[0]),item[1:]
   verify(e,seed,batch,replays,min(b,2),f,'colon' if b==3 else 'space')
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--model',choices=['mm','q4','l8'],required=True)
 ap.add_argument('--phase',default='calib,base,causal,verify')
 ap.add_argument('--seed',type=int,required=True)
 ap.add_argument('--batch',type=int,default=32)
 ap.add_argument('--replays',type=int,default=128)
 ap.add_argument('--items',nargs='*')
 args=ap.parse_args()
 e=Engine(args.model)
 for phase in args.phase.split(','):run(e,phase,args.seed,args.batch,args.replays,args.items)
 log('done',args.model,args.seed,'GB peak',torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':main()
