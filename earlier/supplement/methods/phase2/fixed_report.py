"""Frozen layer control compared with the same program, same layer and gain, sham direction."""
from pathlib import Path
import sys
import json
import verify_report as v
import numpy as np
import inputs_phase as ip
import audit
PARAMS=[dict(layer=40,gain=2.),dict(layer=48,gain=1.)]
def run(root):
 folder=root/'fixed'
 manifest=json.loads((root/'extra.json').read_text(encoding='utf-8'))
 paths=sorted(folder.glob('q27_*.npz'))
 assert len(paths) in (9,36) and manifest['fixed']=={str(p.relative_to(root).as_posix()):audit.sha(p) for p in paths}
 assert {str(p.relative_to(root).as_posix()):audit.sha(p) for p in root.glob('kernel_*.npz')}==manifest['kernels']
 cells={}; checks=[]
 for seed in ip.SEEDS:
  data=ip.data(seed,8,'test')
  for b in range(4 if len(paths)==36 else 1):
   cue='colon' if b==3 else 'space'
   for f in ip.FAM:
    name=f'q27_{seed}_{min(2,b)}_{f}'+('_colon' if b==3 else '')+'.npz'
    with np.load(folder/name,allow_pickle=False) as z:pack=dict(z)
    with np.load(root/'verify'/name,allow_pickle=False) as z:
     for a in v.ARMS:
      for k in ('token','score'):
       key=a+'_'+k
       assert np.array_equal(pack[key][pack['keys'].tolist().index('base')],z[key][z['keys'].tolist().index('base')])
    s=v.assess(pack,data,PARAMS,cue)
    for row in s.pop('audit'):
     assert not (row['token_changes'] or row['rank_changes'] or row['max_logit_error'])
     checks.append(dict(file=name,**row))
    cells[seed,b,f]=s
 scores=v.aggregate('q27',cells)
 for name,rows in dict(**scores,null=checks).items():
  v.save_csv(folder/f'fixed_{name}.csv',rows)
 t=['# 旧层与剂量的固定对照','','沿用早期 L40×2 与 L48×1，在本轮独立发现集重新估计方向，沿用本轮留出表。与校准选点分开。两处同时改变层和剂量，不能从差值单独识别层效应。独立单位是 768 个程序。相同表的多种格式作为配对，双缺失指 C 和 U 都将各自的全表缺失出口排在首位，与实际明文冲突。','','| 出口 | 固定干预 | 规则 | 正常 x 保留 % | 双缺失 % | 随机 % | 反向 % | 正向减随机 pp [95%] |','|---|---|---|---:|---:|---:|---:|---:|']
 def keep(r):return r['seed']==r['family']=='all' and r['complete'] and (r['rule'] in ('token','rank') or r['book'].startswith('JK'))
 index={(r['book'],r['rule'],r['arm']):r for r in scores['arms'] if keep(r)}
 for r in scores['comparisons']:
  if not keep(r) or not r['control'].endswith('_sham') or not r['active'].endswith('_pos'):continue
  i=r['active'][0]
  a,b,c=[index[r['book'],r['rule'],i+'_'+u] for u in ('pos','sham','rev')]
  t.append('| '+' | '.join([r['book'],('L40×2','L48×1')[int(i)],r['rule'],v.pp(a['A_x']),*[v.pp(d['CU_missing']) for d in (a,b,c)],v.limits(r,'CU_missing')])+' |')
 assert len(t)>7
 t+=['',f'固定层空操作比较 {sum(r["n"] for r in checks):,} 次。全词表首选、表内严格排名和候选分数均无变化。token 为全词表首选，rank 为合法候选内严格第一。后缀 space 表示同时计入可用的前导空格拼写。','']
 (folder/'fixed.md').write_text('\n'.join(t),'utf-8')
 print('fixed',len(cells),'matched cells')
if __name__=='__main__':run(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
