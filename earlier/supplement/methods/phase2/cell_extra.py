"""Additional targeted S edits for clean and masked senders. Scores the same held-out programs."""
from pathlib import Path
import numpy as np
import argparse,sys,time,os
from types import SimpleNamespace
import inputs_phase as ip
import downstream as ds
import down_report as dr

NAMES=['blank']+[k+'_'+mode for k in ('A','M') for mode in ('raw','raw_peer','hard','soft')]
def worker(seed):
 import torch,transformers
 ds.torch=torch
 torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 torch.manual_seed(4000+seed)
 base=Path('down_run',f'down_q27_{seed}.npz')
 z=dr.verified(base,'q27',seed)
 assert ds.sha('downstream.py')==str(z['source'])
 tok=transformers.AutoTokenizer.from_pretrained('model_q27',local_files_only=True)
 net=transformers.Qwen3_5ForConditionalGeneration.from_pretrained('model_q27',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0}).eval().requires_grad_(False)
 dest=Path('supp',f'cell_{seed}.npz');dest.parent.mkdir(exist_ok=True)
 data=ip.data(seed,8,'test')
 dirs=list(base.parent.glob('_parts_'+base.stem+'_*'))
 assert len(dirs)==1
 with torch.inference_mode():
  pr,source=ds.source_ids(ip,tok,SimpleNamespace(model='q27'),8,data)
  packets=ds.send(net,source,{},[],z['depths'].tolist(),ds.device_ids(net,pr.bare),32,dirs[0])
  for i,arm in enumerate(('A','M','C')):
   for field in ('token','logits'):
    assert np.array_equal(ds.cpu(packets[arm][field]),z['src_'+field][i].reshape(ds.cpu(packets[arm][field]).shape))
  tables=ds.make_tables(data)
  reader=ds.Receiver(net,pr,32,z['depths'].tolist())
  prompts=[reader.prompt(tables[k],tables['so']) for k in ('S','edit','sham')]
  assert all(torch.all((p!=prompts[0]).sum(-1)==1) for p in prompts[1:])
  peers=ds.device_ids(net,np.concatenate([tables['peer']+256*f for f in range(3)]))
  rows=[]
  for name in NAMES:
   if name=='blank':state=None
   else:
    arm,mode=name.split('_',1)
    state=reader.encode(packets[arm],mode.split('_')[0])
    if mode.endswith('_peer'):state=state[peers]
   out=[]
   for i,p in enumerate(prompts):
    if state is not None:p=p.repeat(3,1)
    token,score=reader.query(p,state)
    if state is None:token,score=np.tile(token,3),np.tile(score,(3,1))
    token,score=token.reshape(3,256),score.reshape(3,256,8)
    if i==0:
     j=z['arms'].tolist().index(name)
     assert np.array_equal(token,z['token'][j]) and np.array_equal(score,z['logits'][j]),name
    out.append((token,score))
   rows.append(out);ds.log(seed,name)
  tmp=dest.with_suffix('.part')
  with tmp.open('wb') as h:
   np.savez_compressed(h,names=NAMES,edits=['S','edit','sham'],token=np.array([[t for t,s in row] for row in rows]),logits=np.array([[s for t,s in row] for row in rows]),seed=seed,base=ds.sha(base),script=ds.sha(__file__))
  tmp.replace(dest)
  ds.log('saved',dest,ds.sha(dest))

def claim(i):
 import fcntl
 while True:
  f=Path(f'farm_{i}.log')
  if f.is_file() and 'Z exit' in f.read_text(errors='ignore')[-128:]:break
  time.sleep(12)
 time.sleep(7)
 for s in ip.SEEDS:
  with Path(f'cell_{s}.lock').open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if Path('supp',f'cell_{s}.npz').is_file():continue
   ds.log('begin',i,s)
   worker(s)
   return
 ds.log('all claimed')
if __name__=='__main__':
 if sys.argv[1]=='claim':claim(int(sys.argv[2]))
 else:worker(int(sys.argv[1]))
