"""Inventory and cross-run integrity checks for all Phase 1 result files."""
from pathlib import Path
import hashlib,json,itertools,sys
import numpy as np
import inputs_phase as ip
root=Path('results')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def expected():
 for m in ('mm','q4','l8'):
  for i in range(3):
   tag=f'{m}_{i}'
   for ext in ('json','npz'):yield f'calib/{tag}.{ext}'
   for f in ip.FAM:
    yield f'causal/{tag}_{f}.npz'
    for j in range(3):
     yield f'verify/{tag}_{j}_{f}.npz'
    yield f'verify/{tag}_2_{f}_colon.npz'
   for n in ip.NS:yield f'base/{tag}_{n}.npz'
   yield f'probe_run/probe_{tag}.npz'
   yield f'down_run/down_{tag}.npz'
 for m,seed,arm in itertools.product(['d4','d8','d12','d16','m4','m12','m16'],[7301,7302,7303],['answer','middle','recover']):
  for ext in ('json','npz'):
   yield f'mm_run/{m}_{seed}_{arm}.{ext}'
   if arm=='middle':yield f'warm_run/{m}_{seed}_{arm}.{ext}'
def main():
 partial='--partial' in sys.argv
 idx,missing,summary={},[],{}
 for file in expected():
  p=root/file
  if not p.exists():
   missing.append(file)
   continue
  folder=p.parent.name
  summary[folder]=summary.get(folder,0)+1
  idx[file]=dict(size=p.stat().st_size,sha256=sha(p))
  if p.suffix=='.json':
   j=json.loads(p.read_text('utf-8'))
   if folder in ('mm_run','warm_run'):
    assert j['source']==sha('train_mm.py' if folder=='mm_run' else 'train_warm.py') and j['steps']==3072 and j['tokens']==100663296
    assert len(j['curve'])==10 and j['curve'][-1]['step']==3072
   continue
  with np.load(p,allow_pickle=False) as results:
   if folder in ('base','causal','verify'):
    a=p.stem.split('_')
    n=int(a[2]) if folder=='base' else 8
    assert str(results['dataset'])==ip.fingerprint(ip.data(int(a[1]),n,'test')),file
   if folder=='probe_run':
    meta=json.loads(str(results['meta']))
    assert meta['inputs']==sha('inputs_phase.py') and meta['code']==sha('probe_phase.py')
   if folder=='down_run':
    assert str(results['source'])==sha('downstream.py') and str(results['inputs'])==sha('inputs_phase.py')
    assert str(results['calibration'])==sha(root/'calib'/(p.stem[5:]+'.json'))
   for k in results:
    x=results[k]
    if x.dtype.kind!='f':continue
    if folder in ('calib','causal','base','verify') and k.endswith('score'):
     n=x.shape[-1]//2
     assert np.isfinite(x[...,:n]).all() and not np.isnan(x).any(),(file,k)
    elif folder in ('mm_run','warm_run'):
     assert np.isfinite(x).all(),(file,k)
 missing_count=len(missing)
 print('completed',len(idx),'pending',missing_count,summary,'bytes',sum(x['size'] for x in idx.values()))
 if not partial:
  assert not missing,missing[:4]
  remote=json.loads((root/'completion.json').read_text('utf-8'))
  assert len(remote['jobs'])==237 and remote['score_files']=={k:v['sha256'] for k,v in idx.items()}
  (root/'inventory.json').write_text(json.dumps({'files':idx,'counts':summary},indent=1)+'\n','utf-8')
if __name__=='__main__':main()
