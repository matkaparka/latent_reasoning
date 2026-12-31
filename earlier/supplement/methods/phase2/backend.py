"""Check reference vs accelerated native kernels on discovery prompts only."""
from pathlib import Path
import sys,json,time
import numpy as np
import inputs_phase as ip
def collect(name):
 from engine import Engine,arr,parts,torch
 with torch.inference_mode():
  torch.set_num_threads(2)
  e=Engine('q27')
  a=ip.data(0,8,'dir')
  alt={k:v.copy() for k,v in a.items()}
  alt['P']=ip.tables(a,'swap')[0];alt['Q']=ip.tables(a,'W')[1]
  scores=[]
  for family in ip.FAM:
   p=e.pr(8,family)
   base,h,pref=e.pre(p.ids(a,'A'),p)
   other,hh=e.pre(p.ids(alt,'A'),p,False)
   out=[base,other]
   for l in (24,32,40,48,56):
    target=h[l].clone()
    target[:,-1]=hh[l][:,-1]
    out.append(e.read(e.replay(target,l,pref),p))
   del h,pref,hh
   out.extend([e.base(p.ids(a,arm),p) for arm in ('C','M')])
   scores.append(arr(torch.stack(out)))
   print(name,family,flush=True)
  np.savez('kernel_'+name+'.npz',score=np.stack(scores))
def report():
 a,b=[np.load('kernel_'+k+'.npz')['score'] for k in ('torch','fla')]
 assert a.shape==b.shape==(3,9,64,17)
 keys=['A','rewrite','L24','L32','L40','L48','L56','C','M']
 def strict(x):
  scores=x[...,1:9]
  return np.where((scores==scores.max(-1,keepdims=True)).sum(-1)==1,scores.argmax(-1),-1)
 r={}
 for i,k in enumerate(keys):
  u,v=a[:,i],b[:,i]
  r[k]=dict(count=192,token_match=int((u[...,0]==v[...,0]).sum()),rank_match=int((strict(u)==strict(v)).sum()),bare_mae=float(np.abs(u[...,1:9]-v[...,1:9]).mean()))
 print(json.dumps(r,indent=1))
 Path('kernel_check.json').write_text(json.dumps(r,indent=1))
if __name__=='__main__':
 if sys.argv[1]=='report':report()
 else:collect(sys.argv[1])
