"""Exploratory sensitivity checks on the original fold choices, with no further selection."""
from pathlib import Path
import sys
import cross_model as cm
import fold_check as fc
import inputs_phase as ip
import numpy as np

MODELS=('q27','q4','l8')
def collect(root,m):
 values=fc.load(root,m,cm.DEPTH[m])
 selected=fc.choose(values)
 states,_,clean,donor=map(np.stack,zip(*(cm.on_query(root,m,s) for s in ip.SEEDS)))
 layers=[]
 for shift in (-1,0,1,2):
  assert ((selected+shift>=0)&(selected+shift<values.shape[2])).all()
  patch=np.stack([values[i,:,j+shift] for i,j in enumerate(selected)])
  null,swap,rw,_,other=np.moveaxis(patch,2,0)
  probe=np.stack([states[i,:,j+shift] for i,j in enumerate(selected)])
  layers.append(dict(layer='+'.join(str(v+1+shift) for v in selected),offset=shift,
      x=np.stack([probe,rw,other,swap,rw.astype('i1')-other,swap.astype('i1')-other,rw&swap],-1)))
 return clean&donor,layers

def run(folder,reference):
 data={m:collect(folder if m=='q27' else reference,m) for m in MODELS}
 allok=np.logical_and.reduce([z[0] for z in data.values()])
 allread=np.logical_and.reduce([z[1][1]['x'][...,0].astype(bool) for z in data.values()])
 masks=dict(all=np.ones_like(allok),both=allok,both_probe=allok&allread)
 rng=np.random.default_rng(125193)
 w=rng.multinomial(32,np.full(32,1/32),size=(10000,3)).reshape(-1,96)
 records=[];ratios={};pct=lambda x:f'{100*x:.2f}'
 for group,mask in masks.items():
  cnt=mask.sum(1).reshape(3,32,8).sum(2).flatten()
  for m,(_,layers) in data.items():
   for sub in layers:
    if group!='all' and sub['offset']:continue
    v=(sub['x']*mask[...,None]).sum(1).reshape(3,32,8,-1).sum(2).reshape(96,-1).astype('f8')
    obs=v.sum(0)/mask.sum()
    bs=(w@v)/(w@cnt)[:,None]
    r=dict(subset=group,model=m,blocks=sub['layer'],offset=sub['offset'],pairs=int(mask.sum()),programs=int(mask.any(1).sum()))
    for j,k in enumerate(('probe','rewrite','other','swap','rewrite_minus_other','swap_minus_other','both_b')):
     r[k]=obs[j]
     r[k+'_lo'],r[k+'_hi']=np.quantile(bs[:,j],[.025,.975])
    if sub['offset']==0:
     assert np.all(bs[:,5]>0)
     ratio=obs[4]/obs[5];draws=bs[:,4]/bs[:,5]
     r['relative']=ratio;r['relative_lo'],r['relative_hi']=np.quantile(draws,[.025,.975])
     ratios[group,m]=ratio,draws
    records.append(r)
 header=list(dict.fromkeys(k for r in records for k in r))
 fc.csv_write(folder/'sensitivity.csv',header,records)
 report=['# 敏感性分析 · 共同答对的题与同层正对照','',
 '以下为看到第二阶段主效应后追加的描述性分析。固定三折在完整样本上选出的层，不重新用子集选层。下表依次比较全部、三个模型均答对原题和改写供体的共同样本、再要求三模型同层探针均正确读出原题房间。单位为同一个程序与一种房间记号的配对观测。不同记号共享逻辑程序。子集筛选可能引入选择偏差。','',
 '改写同时交换两表，保持完整答案不变。只换 P 会让供体直接答 b。两者均观察移植后命中 b 的比例，均扣除无关改动。比值为前一净量除以后者，便于检查绝对幅度是否随同层正对照一起变化。后者允许传递答案，不能充当纯房间信息的标尺。比值没有机制占比的含义。','',
 '| 条件 | 模型 | 观测 | 房间读出 % | 改写净量 pp | 只换 P 净量 pp | 比值 [95%] |',
 '|---|---|---:|---:|---:|---:|---:|']
 for r in records:
  if r['offset']:continue
  report.append('| '+' | '.join([r['subset'],r['model'],str(r['pairs']),*[pct(r[k]) for k in ('probe','rewrite_minus_other','swap_minus_other')],f"{r['relative']:.3f} [{r['relative_lo']:.3f}, {r['relative_hi']:.3f}]"])+' |')
 a,b=ratios['all','q27'];c,d=ratios['all','q4'];lo,hi=np.quantile(b-d,[.025,.975])
 report+=['',f'全样本下，27B 与 4B 的比值差为 {a-c:+.3f}，95% 区间 [{lo:+.3f}, {hi:+.3f}]。三模型与所有条件同步重抽，每批按 8 张表成组，有放回抽取 32 组，重复一万次。此处区间固定选中层，不计层选择的不确定性。跨模型绝对差的主分析另行在每次重抽中重新选层。','',
 '## 选中层附近的变化','',
 '| 模型 | 块 | 相对选层 | 房间读出 % | 改写净量 pp | 只换 P 净量 pp |',
 '|---|---|---:|---:|---:|---:|']
 for r in records:
  if r['subset']!='all':continue
  report.append('| '+' | '.join([r['model'],r['blocks'],str(r['offset']),*[pct(r[k]) for k in ('probe','rewrite_minus_other','swap_minus_other')]])+' |')
 report+=['','选层特意最大化改写净量。相邻层下降的形状涉及这一选择，只是定位后续实验的线索，不能直接拿来推断单层计算的必要性。','']
 (folder/'sensitivity.md').write_text('\n'.join(report),'utf-8')
 print('Sensitivity analyses',len(records))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
