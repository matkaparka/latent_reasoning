"""Post-hoc diagnostics: implied key in the receiving permutation, stratified by true key."""
from pathlib import Path
import numpy as np
import inputs_phase as ip
import down_report as dr
import fold_check as fc

def run():
 root=Path('results')
 arrays=[]; masks=[]
 for s in ip.SEEDS:
  z=dr.verified(root/'down_run'/f'down_q27_{s}.npz','q27',s)
  with np.load(root/'supp'/f'cell_{s}.npz') as c:
   assert c['names'].tolist()[:3]==['blank','A_raw','A_raw_peer']
   y,t,h=dr.decode(c['token'][:3],z['book']).transpose(1,0,2,3)
  S,a,order,peer=z['S'],z['a'],z['so'],z['peer']
  i=np.arange(len(a))
  goal=S[i,a];changed=S[i,z['c']]
  hit=y==goal
  joint=hit&(t==changed)&(h==goal)
  x=np.stack([hit,joint,y==S[:,0],y==S[i,order[:,0]],(t==changed).astype('i1')-(h==changed)],axis=-1)
  arrays.append(x)
  by_key={str(k):a==k for k in range(8)}
  masks.append(dict(all=np.ones_like(a,bool),nonzero=a!=0,nonzero_pair=(a!=0)&(a[peer]!=0),
                    zero_not_first=order[:,0]!=0,**by_key))
 x=np.stack(arrays)
 rng=np.random.default_rng(642901)
 weights=rng.multinomial(32,np.full(32,1/32),size=(10000,3)).reshape(-1,96)
 rows=[]
 for label in masks[0]:
  mask=np.stack([m[label] for m in masks])
  den=mask.reshape(96,8).sum(1)*3
  sums=(x*mask[:,None,None,:,None]).sum(2).reshape(3,3,32,8,5).sum(3).transpose(0,2,1,3).reshape(96,15)
  total=sums.sum(0).reshape(3,5)
  obs=total/den.sum()
  boot=(weights@sums).reshape(-1,3,5)/(weights@den)[:,None,None]
  row=dict(key=label,programs=int(mask.sum()),observations=int(den.sum()))
  for j,metric in enumerate(('hit','joint','S0','first','specific')):
   for k,name in enumerate(('blank','raw','peer')):
    row[metric+'_'+name]=obs[k,j]
    row[metric+'_'+name+'_count']=int(total[k,j])
   delta=metric+'_raw_minus_peer'
   row[delta]=obs[1,j]-obs[2,j]
   row[delta+'_lo'],row[delta+'_hi']=np.quantile(boot[:,1,j]-boot[:,2,j],[.025,.975])
  rows.append(row)
 fc.csv_write(root/'supp/key_bias.csv',list(rows[0]),rows)
 def fmt(r,k):return f'{r[k]*100:.2f}'
 def diff(r,m):
  key=m+'_raw_minus_peer'
  return f"{fmt(r,key)} [{fmt(r,key+'_lo')}, {fmt(r,key+'_hi')}]"
 lines=['# 第三跳的键偏好','',
 '在审阅目标格补测后追加。按前两步正确出口 a 分层，接收方的目标是 S[a]。每个 S 都是置换，因此可以从答案唯一反推同值的键。回答等于 S[0] 是可观察的结果，单凭相等不能确定模型内部实际访问了第 0 行。键顺序随机，第一行经常不是 0。','',
 '| a 或子集 | 配对观测 | 命中 % | 打乱 % | 命中差 pp [95%] | 严格跟随次数 | 打乱次数 | 严格跟随差 pp [95%] | 答 S[0] % | 答首行值 % |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  lines.append('| '+' | '.join([r['key'],str(r['observations']),fmt(r,'hit_raw'),fmt(r,'hit_peer'),diff(r,'hit'),str(r['joint_raw_count']),str(r['joint_peer_count']),diff(r,'joint'),fmt(r,'S0_raw'),fmt(r,'first_raw')])+' |')
 lines+=['','nonzero 排除本题键 0。nonzero_pair 同时排除错配题键 0。zero_not_first 仅保留 S 的第一行不是 0 的题。打乱在同一批、同一房间符号内交换相邻程序状态，题目、S 以及真值寻址的两种编辑保持不变。严格跟随要求原题答对、目标格编辑后跟随新值、仅改旁格仍答对。旁格的构造取决于 a，不宜把不同 a 的编辑效应直接归因于数字本身。','',
 '每个程序包含三种房间记号。配对区间按每批 32 组八表重抽一万次，重算子集分母，未校正事后分组与多重比较。该分析复用同一批题。','']
 (root/'supp/key_bias.md').write_text('\n'.join(lines),encoding='utf-8')
 print('\n'.join(lines[6:11]))
if __name__=='__main__':run()
