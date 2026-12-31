"""BF16 full-sequence replay for Qwen3.8-27B with both full and recurrent attention.
Keep the full residual at each block. Re-run all positions from the intervened
block through the native model layers with the same batch shape and causal SDPA.
No cached attention or shortened matrix multiplications enter the estimates.
"""
from pathlib import Path
import os,sys,json,time,math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration,AutoTokenizer
import inputs_phase as ip
def log(*args):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*args,flush=True)
def T(x):return torch.as_tensor(x,device='cuda')
def arr(x):return x.detach().cpu().numpy()
def parts(n,b):
 for i in range(0,n,b):yield slice(i,min(n,i+b))
def record(file,**z):
 file=Path(file);file.parent.mkdir(parents=True,exist_ok=True)
 temp=file.with_suffix('.tmp')
 with temp.open('wb') as f:
  if file.suffix=='.npz':np.savez_compressed(f,**z)
  else:f.write(json.dumps(z,indent=1,allow_nan=False).encode())
 temp.replace(file)
def normsham(x,seed,l):
 g=np.random.default_rng(815900+1000*seed+l)
 D=x.shape[-1]
 return x[:,T(g.permutation(D))]*T(g.choice([-1.,1.],D).astype('f4'))
class Engine:
 def __init__(self,name):
  self.name=name
  root='model_'+name
  torch.backends.cuda.matmul.allow_tf32=False
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
  self.tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
  assert name=='q27'
  self.lm=Qwen3_5ForConditionalGeneration.from_pretrained(root,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
  self.m=self.lm.model.language_model;self.layers=self.m.layers;self.D=len(self.layers)
  self.types=self.m.config.layer_types
  assert self.D==64 and self.types.count("full_attention")==16
  self.width=self.m.config.hidden_size
  assert self.width==5120
  self.tail=self.pr().tail
  self.cache={}
  self.layers[-1].register_forward_hook(self.cap)
  log(name,'ready',self.D,self.width,self.tail,torch.__version__)
 def pr(self,n=8,fam='num',book=0,cue='space'):
  return ip.Prompt(self.tok,n,fam,book,model=self.name,cue=cue)
 def cap(self,m,a,y):
  self.last=(y[0] if isinstance(y,tuple) else y)[:,-self.tail:].contiguous()
 def read(self,h,p):
  logits=self.lm.lm_head(self.m.norm(h[:,-1:]))[:,0].float()
  keys=(p.bare.tobytes(),p.space.tobytes())
  if keys not in self.cache:
   self.cache[keys]=T(p.bare),T(p.space)
  bare,space=self.cache[keys]
  lc=logits.index_select(1,bare)
  ls=logits.index_select(1,space.clamp(min=0)).masked_fill(space[None]<0,float('-inf'))
  return torch.cat((logits.argmax(-1,keepdim=True).float(),lc,ls),dim=-1)
 def base(self,ids,p):
  self.m(input_ids=T(ids),use_cache=False)
  return self.read(self.last,p)
 def pre(self,ids,p,kv=True):
  # Save each incoming block state before the intervention, without changing native position handling.
  layers=[];handles=[]
  def tap(module,args,kwargs):
   x=args[0] if args else kwargs['hidden_states']
   layers.append(x if kv else x[:,-self.tail:].contiguous())
  try:
   handles=[layer.register_forward_pre_hook(tap,with_kwargs=True) for layer in self.layers]
   self.m(input_ids=T(ids),use_cache=False)
  finally:
   for hook in handles:hook.remove()
  assert len(layers)==self.D
  hs=[s[:,-self.tail:,:].contiguous() for s in layers]+[self.last]
  score=self.read(self.last,p)
  if not kv:return score,hs
  return score,hs,layers
 def replay(self,h,l,pref):
  if l==self.D:return h
  b,t,d=h.shape
  assert t==self.tail and b==len(pref[l])
  full=torch.cat([pref[l][:,:-t],h],dim=1)
  try:
   self.m.layers=self.layers[l:]
   self.m.config.layer_types=self.types[l:]+self.types[:l]
   self.m(inputs_embeds=full,use_cache=False)
   return self.last
  finally:
   self.m.layers=self.layers
   self.m.config.layer_types=self.types

def rawids(y,p):
 return (y[...,0].long()[...,None]==T(p.bare)).to(torch.int32)
def save_preds(x):
 z=arr(x) if torch.is_tensor(x) else x
 assert np.isfinite(z[...,0]).all()
 return {'token':z[...,0].astype('i4'),'score':z[...,1:].astype('f4')}
@torch.inference_mode()
def check(name,bs=8):
 e=Engine(name)
 p=e.pr();a=ip.data(0,8,np.arange(bs))
 ids=p.ids(a,'C')
 t=T(ids)
 direct=e.lm.lm_head(e.m(input_ids=t,use_cache=False).last_hidden_state[:,-1:])[:,0].float()
 base,h,cache=e.pre(ids,p)
 print('full vs base',arr((direct.argmax(-1)!=base[:,0]).sum()))
 assert torch.equal(direct.argmax(-1),base[:,0].long())
 t0=time.perf_counter()
 for l in [1,e.D//2,e.D-1,e.D]:
  x=e.replay(h[l],l,cache)
  score=e.read(x,p)
  diff=(score[:,1:9]-base[:,1:9]).abs()
  print(l,'null',diff.max().item(),diff.mean().item(),(base[:,0]!=score[:,0]).sum().item(), 'last norm',x.float().norm(dim=-1).mean().item())
  assert torch.equal(base,score), 'nonzero null intervention'
  # full replay including a known nonzero shift
  g=torch.Generator(device='cuda').manual_seed(1188+l)
  shift=torch.randn(h[l].shape,generator=g,device='cuda')*h[l].float().square().mean().sqrt()*.1
  def intervene(m,a,y):
   y[:,-e.tail:]=(y[:,-e.tail:].float()+shift).bfloat16()
  hook=e.layers[l-1].register_forward_hook(intervene,prepend=True)
  true=e.base(ids,p);hook.remove()
  pred=e.read(e.replay((h[l].float()+shift).bfloat16(),l,cache),p)
  print(l,'nonnull', (true[:,1:9]-pred[:,1:9]).abs().max().item(),(true[:,0]!=pred[:,0]).sum().item())
  assert torch.equal(true,pred), 'nonzero patch mismatch'
 print('time',time.perf_counter()-t0,'GiB',torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':check('q27',int(sys.argv[1]) if len(sys.argv)>1 else 8)
