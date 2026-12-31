"""Post-hoc check of paired S edits under clean sender, masked sender, shuffled sender and blank."""
from pathlib import Path
import json,sys
import cell_extra as ce
from cell_extra import ds,ip,dr,NAMES,np
import fold_check as fc

def read(folder,s,manifest):
 p=folder/'supp'/f'cell_{s}.npz'
 base=folder/'down_run'/f'down_q27_{s}.npz'
 assert manifest['cell'][p.relative_to(folder).as_posix()]==ds.sha(p)
 with np.load(p,allow_pickle=False) as z:v=dict(z)
 assert str(v['base'])==ds.sha(base) and str(v['script'])==ds.sha('cell_extra.py')
 z=dr.verified(base,'q27',s)
 assert int(v['seed'])==s and v['names'].tolist()==NAMES and v['edits'].tolist()==['S','edit','sham']
 assert v['token'].shape==(9,3,3,256) and v['logits'].shape==(9,3,3,256,8)
 assert np.isfinite(v['logits']).all() and (v['token']>=0).all()
 for field in ('token','logits'):
  assert np.array_equal(v[field][:,0],z[field][[z['arms'].tolist().index(k) for k in NAMES]])
 n=256
 a,c=z['S'][np.arange(n),z['a']],z['S'][np.arange(n),z['c']]
 val=dr.decode(v['token'],z['book'])
 y,t,h=np.moveaxis(val,1,0)
 u=((y==a)&(t==c)&(h==a))
 same=(z['a']==z['a'][z['peer']])
 return np.stack([y==a,t==c,h==c,(t==c).astype(float)-(h==c),u,y==z['a']],-1),same

def main(folder):
 manifest=json.loads((folder/'extra.json').read_text('utf-8'))
 assert len(manifest['cell'])==3
 values,same=map(np.stack,zip(*(read(folder,s,manifest) for s in ip.SEEDS)))
 assert values.shape==(3,9,3,256,6)
 rng=np.random.default_rng(819458)
 w=rng.multinomial(32,np.full(32,1/32),size=(10000,3)).reshape(-1,96)/96
 rows=[]
 for lab,ix in [('all',slice(None)),*[(str(e),slice(s,s+1)) for s,e in enumerate(ip.ENTROPY)]]:
  obs=values[ix]
  sub=obs.mean((0,2,3))
  draw=None
  if lab=='all':
   v=obs.mean(2).reshape(3,9,32,8,6).mean(3).transpose(0,2,1,3)
   draw=(w@v.reshape(96,-1)).reshape(len(w),9,6)
  for i,name in enumerate(NAMES):
   controls=[None]
   if name in ('A_raw','M_raw'):controls.extend([NAMES.index(name+'_peer'),0])
   for ctrl in controls:
    d=sub[i]-(sub[ctrl] if ctrl is not None else 0)
    r=dict(arm=name,control=NAMES[ctrl] if ctrl is not None else '',seed=lab)
    for j,metric in enumerate(('base','target','other','specific','joint','copy')):
     r[metric]=d[j]
     if draw is not None:
      change=draw[:,i,j]-(draw[:,ctrl,j] if ctrl is not None else 0)
      r[metric+'_lo'],r[metric+'_hi']=np.quantile(change,[.025,.975])
    rows.append(r)
 fc.csv_write(folder/'supp'/'cell.csv',list(rows[0]),rows)
 t=['# 第三跳的目标格检验','',
 '在观察到正常题末层原始状态写入 L16 相对跨题有小幅优势后追加。使用同一 768 个程序的封存状态，接收者只改一枚词元。所有原表输出和候选分数都与主实验逐项一致。发送者没有接触 S。A 为正常题，M 为遮挡题。raw 为原始状态，peer 为相邻程序的状态，hard 和 soft 使用外部候选读出。','',
 '固定原目标键 a，目标条件把 S[a] 改为 S[c]，旁格条件只把另一无关行 S[d] 改为同一个 S[c]。寻址使用真值。目标减旁格衡量两种编辑下首词元为 S[c] 的概率差。严格跟随要求原答 S[a]、改目标后答 S[c]、仅改旁格后仍答 S[a]。跨题仍按本题的 a 计分。所有程序都进入分母。','',
 '| 条件 | 原题 S[a] % | 改目标 S[c] % | 改旁格 S[c] % | 目标减旁格 pp [95%] | 严格跟随 % [95%] |',
 '|---|---:|---:|---:|---:|---:|']
 def ci(r,k):return f"{100*r[k]:.2f} [{100*r[k+'_lo']:.2f}, {100*r[k+'_hi']:.2f}]"
 for r in rows:
  if r['seed']=='all' and not r['control']:
   t.append('| '+' | '.join([r['arm'],*[f"{100*r[k]:.2f}" for k in ('base','target','other')],ci(r,'specific'),ci(r,'joint')])+' |')
 t+=['','## 配对净增量','',
 '| 状态 | 减去的对照 | 原表 S[a] | 目标减旁格的差 | 严格跟随的差 |',
 '|---|---|---:|---:|---:|']
 for r in rows:
  if r['seed']=='all' and r['control']:
   t.append('| '+' | '.join([r['arm'],r['control'],*[ci(r,k) for k in ('base','specific','joint')]])+' |')
 t+=['',f'上述增量为百分点。每批按原始八表组有放回重抽，配对保留三种符号和全部编辑，一万次点态 95% 区间。错配后中间键偶然相同的 {int(same.sum())} 个程序也保留。S 本身存在位置与符号偏好，原始严格跟随率需要结合错配和空槽来解释。此项为事后诊断，不能当成独立复验。','']
 (folder/'supp'/'cell.md').write_text('\n'.join(t),'utf-8')
 print('cell edits verified, all main token and score replays matched')
if __name__=='__main__':main(Path('results'))
