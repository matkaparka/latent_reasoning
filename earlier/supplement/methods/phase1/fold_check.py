"""Exploratory leave-one-data-seed-out analysis of the unchanged-answer donor contrast."""
from pathlib import Path
import csv
import numpy as np
import inputs_phase as ip
root=Path('results')
def load(model):
 jobs=[]
 for i in range(3):
  a=ip.data(i,8,'test');r=np.arange(len(a['x']))
  b=a['Q'][r,a['P'][r,a['j']]]
  byfamily=[]
  for fam in ip.FAM:
   with np.load(root/'causal'/f'{model}_{i}_{fam}.npz',allow_pickle=False) as z:
    assert str(z['dataset'])==ip.fingerprint(a)
    assert list(z['A_keys'])==['A','swap','rewrite','edit','other']
    byfamily.append((z['A_patch_token'][:-1]==z['bare'][b]).astype('f8'))
  jobs.append(np.stack(byfamily))
 return np.stack(jobs) # seed, family, block excluding terminal, donor, program

def main():
 out=[]
 for model in ['q4','l8']:
  vals=load(model)
  for k in range(3):
   tr=vals[np.arange(3)!=k].mean((0,1,-1))
   layer=(tr[:,2]-tr[:,4]).argmax()
   for label,j in [('pooled',slice(None)),*zip(ip.FAM,range(3))]:
    y=vals[k,:,layer][j].reshape(-1,5,256).mean(0)
    diff=y[2]-y[4]
    boot=np.random.default_rng(8113+k).integers(0,32,(10000,32))
    lo,hi=np.quantile(diff.reshape(32,8).mean(1)[boot].mean(1),[.025,.975])
    r=dict(model=model,heldout=int(ip.ENTROPY[k]),family=label,block=layer+1,
       null=y[0].mean(),swap=y[1].mean(),rewrite=y[2].mean(),other=y[4].mean(),
       difference=diff.mean(),lo=lo,hi=hi)
    out.append(r)
 with (root/'fold_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 lines=['# 同答案移植的分批复核','',
 '这是看过总体曲线后增加的探索性分析，未追加模型调用。分别对两个正常表表现充足的模型轮流留出一批，以另外两批、三种符号等权的 rewrite 减 other 首词元命中差选择非末层，平分取较早者。随后在留出的 256 张表上读该层的差值。目标 b 是供体的新房间按受体第二张表查出的出口，两个完整提示的明文答案均为 a。other 改的是非查询行。所有结果都保留，无正确性筛题。','',
 '区间按该批连续八张表为一块，重抽一万次，固定另外两批的选择。三轮相互复用数据，不能当作三个独立模型、独立重做的实验或多重校正后的显著性检验。逐符号数据在 fold_check.csv。','',
 '| 模型 | 评估种子 | 块 | 空操作 % | 等价改写 % | 无关修改 % | 差值 pp [95%] |','|---|---:|---:|---:|---:|---:|---:|']
 for r in out:
  if r['family']=='pooled':
   lines.append('| {model} | {heldout} | {block} | {null:.2f} | {rewrite:.2f} | {other:.2f} | {difference:+.2f} [{lo:+.2f}, {hi:+.2f}] |'.format(**{k:float(v)*100 if k in ('null','rewrite','other','difference','lo','hi') else v for k,v in r.items()}))
 (root/'fold_check.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('\n'.join(lines[-6:]))
if __name__=='__main__':main()
