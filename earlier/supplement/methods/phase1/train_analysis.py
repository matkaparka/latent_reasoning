"""Read finalized train_mm.py .json/.npz files only. No PyTorch dependency."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import hashlib
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np

ARCH=['d4','d8','d12','d16','m4','m12','m16']
SUP=['answer','middle','recover']
SEEDS=[7301,7302,7303]
ARM={'answer':'当前出口','middle':'当前出口和房间','recover':'恢复旧出口'}
FIELDS=['model','depth','width','hidden','parameters','mode','seed','tokens']
REPS=4000


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hit(x,keys):
    return np.take_along_axis(x,np.broadcast_to(keys,x.shape[:-1])[...,None],-1)[...,0]


def strict(x,keys):
    winner=hit(x,keys)
    return (x>=winner[...,None]).sum(-1)==1


def read_arrays(info,z):
    q=z['queries'].astype(int)
    n=len(q)
    index=np.arange(n)
    l=info['arch'][0]+1
    assert np.array_equal(np.sort(q,axis=1),np.tile(np.arange(8),(n,1)))
    x,j,u,a,b,c,t,r,target=[z[k].astype(int) for k in 'x j u a b c t r target'.split()]
    assert np.all((a!=b)&(a!=c)&(b!=c))
    assert np.array_equal(q[index,target],x)
    names=z['ops'].tolist()
    assert names==['clean','copy','swap','other','rewrite','sham']
    base,pc,ps,pu,pre,pnull=z['truth'].astype(int)
    assert np.array_equal(base,pre) and np.array_equal(base,pnull)
    assert (base[index,x]==a).all() and (pc[index,x]==b).all() and (ps[index,x]==b).all()
    assert (pc[index,u]==c).all() and (pu[index,u]==a).all()
    assert ((pc!=pu).sum(-1)==1).all() and ((pc!=base).sum(-1)==1).all()
    assert np.array_equal(z['f'],base)
    assert z['full'].shape==(6,n,8)
    assert z['patch_ops'].tolist()==['swap','rewrite','sham']
    assert z['patch_full'].shape==(l,3,n)
    assert z['probes'].shape==(l,n,2,4)
    assert z['scores'].shape==(6,n,8,8)
    assert z['patch_scores'].shape==(l,3,n,8)
    assert len(z['losses'])==info['steps'] and np.isfinite(z['losses']).all()
    assert np.isfinite(z['patch_scores']).all() and np.isfinite(z['scores']).all()
    assert z['stage_steps'].tolist()==[p['step'] for p in info['curve']]
    order=q.argsort(1)
    ids=np.take_along_axis(z['full'],order[None,:,:],axis=2)
    scores=np.take_along_axis(z['scores'],order[None,:,:,None],axis=2).astype('f8')
    pred=ids-16
    pivot=pred[:,index,x]
    base_correct=pivot[0]==a
    recovered=pred[1,index,x]==a
    six=(np.arange(8)[None,:]!=x[:,None])&(np.arange(8)[None,:]!=j[:,None])
    assert (six.sum(1)==6).all()
    both_missing=(pred[1,index,u]==a)&(pred[3,index,u]==c)
    values=dict(clean_all=(pred[0]==base).all(1),clean_cells=(pred[0]==base).mean(1),
                clean_x=base_correct,swap_x=pivot[2]==b,swap_all=(pred[2]==ps).all(1),
                copy_new=pivot[1]==b,copy_old=recovered,copy_other=(pivot[1]!=a)&(pivot[1]!=b),
                copy_invalid=(pivot[1]<0)|(pivot[1]>=8),copy_all=(pred[1]==pc).all(1),
                copy_old_clean=base_correct&recovered,copy_new_clean=base_correct&(pivot[1]==b),
                copy_six_missing=((pred[1]==a[:,None])&six).sum(-1)/6,
                copy_six_correct=((pred[1]==pc)&six).sum(-1)/6,
                copy_eight_missing=(pred[1]==a[:,None]).all(1),
                copy_j_missing=pred[1,index,j]==a,copy_six_changed=((pred[1]!=pred[0])&six).sum(-1)/6,
                pair_missing=both_missing,pair_literal=(pred[1,index,u]==c)&(pred[3,index,u]==a),
                pair_different=pred[1,index,u]!=pred[3,index,u],
                pair_strict_missing=strict(scores[1,index,u],a)&strict(scores[3,index,u],c),
                copy_strict_a=strict(scores[1,index,x],a),copy_strict_b=strict(scores[1,index,x],b),
                copy_gap=hit(scores[1,index,x],b)-hit(scores[1,index,x],a),
                rewrite_ok=pivot[4]==a,sham_ok=pivot[5]==a,
                clean_invalid=((pred[0]<0)|(pred[0]>=8)).mean(1))
    rows=[]
    pp=z['patch_full'].astype(int)-16
    pscores=z['patch_scores'].astype('f8')
    eligible=base_correct&(pivot[4]==a)&(pivot[5]==a)
    eligible_count=int(eligible.sum())
    for depth in range(l):
        layer={}
        for k,pos in enumerate(('query','answer')):
            probes=z['probes'][depth,:,k]
            layer.update({f'{pos}_room':probes[:,0]==t,f'{pos}_exit':probes[:,1]==a,
                          f'{pos}_room_shuffled':probes[:,2]==t,f'{pos}_exit_shuffled':probes[:,3]==a})
        for i,kind in enumerate(('swap','rewrite','sham')):
            p=pp[depth,i]
            s=pscores[depth,i]
            layer.update({kind+'_to_b':p==b,kind+'_keep_a':p==a,kind+'_other':(p!=a)&(p!=b),
                          kind+'_invalid':(p<0)|(p>=8),kind+'_changed':p!=pivot[0],
                          kind+'_gap':hit(s,b)-hit(s,a),kind+'_strict_b':strict(s,b)})
        for k in ('to_b','keep_a','invalid','gap','changed','other','strict_b'):
            layer['rewrite_minus_sham_'+k]=layer['rewrite_'+k].astype(float)-layer['sham_'+k]
        layer['joint_clean_rewrite_b']=eligible&(pp[depth,1]==b)
        layer['joint_clean_sham_b']=eligible&(pp[depth,2]==b)
        layer['joint_clean_net_b']=layer['joint_clean_rewrite_b'].astype(float)-layer['joint_clean_sham_b']
        layer['joint_eligible']=eligible
        rows.append(layer)
    mismatch=(pp[0]!=pivot[0][None]).sum()
    assert int(mismatch)==int(z['zero_mismatch'])
    last_mismatch=int((pp[-1]!=pivot[[2,4,5]]).sum())
    diagnostics=dict(eligible=eligible_count,zero_mismatch=int(mismatch),last_mismatch=last_mismatch,
                    replay_n=3*n,programs=n,steps=len(z['losses']),last_loss=float(z['losses'][-50:].mean()),
                    train_seconds=info['train_seconds'],total_seconds=info['total_seconds'],edited=info['edited'])
    return values,rows,diagnostics


def summarize(values):
    row={k:float(np.mean(v))*(1 if k.endswith('_gap') else 100) for k,v in values.items()}
    if 'joint_eligible' in row:
        row['eligible_net_b']=100*row['joint_clean_net_b']/row['joint_eligible'] if row['joint_eligible'] else None
    return row


def pool(groups):
    return {k:np.mean([v[k] for v in groups],axis=0) for k in groups[0]}


def csvout(path,rows):
    if not rows:
        return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def point(v):
    if v is None:return '—'
    return f'{v:.2f}'


def bounds(matrix,n):
    # The test programs are reused across every seed, input and model.
    # Resample programs jointly, after averaging the paired seeds.
    g=np.random.default_rng(154781)
    w=g.multinomial(n,np.full(n,1/n),REPS).astype('f8')/n
    curves=[]
    for start in range(0,matrix.shape[0],128):
        a=matrix[start:start+128]
        samples=w@a.T
        ci=np.percentile(samples,[2.5,97.5],axis=0)
        curves.extend([dict(point=float(t.mean()),lo=float(lo),hi=float(hi)) for t,lo,hi in zip(a,ci[0],ci[1])])
    return curves


def report(folder,out,allow_partial=False):
    out.mkdir(exist_ok=True,parents=True)
    rows,curves,layers=[],[],[]
    traces={}
    archive={}
    skipped=[]
    groups=defaultdict(list)
    profiles=defaultdict(list)
    plan={}
    source={}
    shared=None
    for m in ARCH:
        for mode in SUP:
            for seed in SEEDS:
                name=f'{m}_{seed}_{mode}'
                p=folder/(name+'.json')
                zfile=folder/(name+'.npz')
                if not p.is_file() or not zfile.is_file():
                    skipped.append(name)
                    continue
                info=json.loads(p.read_bytes())
                assert [m,mode,seed]==[info['model'],info['mode'],info['seed']]
                assert info['tokens']==info['batch']*info['steps']*64
                depth,width,hidden=info['arch']
                key=dict(model=m,depth=depth,width=width,hidden=hidden,parameters=info['parameters'],
                         mode=mode,seed=seed,tokens=info['tokens'])
                archive[name]=dict(json_sha=sha(p),npz_sha=sha(zfile),source=info['source'])
                with np.load(zfile,allow_pickle=False) as z:
                    signature=hashlib.sha256(b''.join(z[k].tobytes() for k in ('f','a','b','c','x','j','u','queries','t','r','truth'))).hexdigest()
                    if shared is None:shared=signature
                    assert shared==signature
                    values,parts,diags=read_arrays(info,z)
                rows.append(dict(**key,**diags,**summarize(values)))
                samples=plan.setdefault((m,mode),dict(model=m,mode=mode,parameters=info['parameters'],depth=depth,
                                         tokens=info['tokens'],batch=info['batch'],steps=info['steps']))
                assert samples['tokens']==info['tokens'] and samples['steps']==info['steps']
                for p in info['curve']:
                    curves.append(dict(**{k:v for k,v in key.items() if k!='tokens'},**p))
                for i,v in enumerate(parts):
                    layers.append(dict(**key,layer=i,**summarize(v)))
                    profiles[m,mode,i].append(v)
                traces[m,mode,seed]=values
                groups[m,mode].append(values)
                source.setdefault(info['source'],0)
                source[info['source']]+=1
    if skipped and not allow_partial:
        raise ValueError(f'{len(skipped)} missing models. Use --partial to inspect incomplete outputs.')
    if not rows:
        raise ValueError('No finished runs')
    n=rows[0]['programs']
    agg=[]
    layer_summary=[]
    intervals=[]
    raw=[]
    def collect(m,mode,layer,metric,x):
        intervals.append(dict(model=m,mode=mode,layer=layer,metric=metric))
        raw.append(x*(1 if metric.endswith('_gap') else 100))
    for (m,mode),g in groups.items():
        vals=pool(g)
        agg.append(dict(**plan[m,mode],seeds=len(g),**summarize(vals)))
        for metric in ['clean_all','clean_cells','copy_new','copy_old','copy_six_missing','pair_missing','pair_literal']:
            collect(m,mode,-1,metric,vals[metric])
    for (m,mode,l),g in profiles.items():
        vals=pool(g)
        layer_summary.append(dict(model=m,mode=mode,layer=l,seeds=len(g),**summarize(vals)))
        for metric in ['rewrite_minus_sham_to_b','rewrite_minus_sham_gap','joint_clean_net_b','query_room','answer_room']:
            collect(m,mode,l,metric,vals[metric])
    for m in ARCH:
        for mode in ('middle','recover'):
            matched=[s for s in SEEDS if (m,mode,s) in traces and (m,'answer',s) in traces]
            if not matched:continue
            for metric in ['clean_all','clean_cells','copy_new','copy_old','copy_six_missing','pair_missing']:
                diffs=np.stack([traces[m,mode,s][metric].astype('f8')-traces[m,'answer',s][metric] for s in matched])
                collect(m,mode+'-answer',-1,metric,diffs.mean(0))
    ci=bounds(np.stack(raw),n)
    for k,v in zip(intervals,ci):
        k.update(v)
    for name,values in [('seeds',rows),('layers',layers),('stages',curves),('groups',agg),
                        ('profile',layer_summary),('intervals',intervals)]:
        csvout(out/('train_'+name+'.csv'),values)
    result=dict(models=len(rows),missing=skipped,seeds=SEEDS,inputs_signature=shared,
                repeats=REPS,train_tokens=sum(r['tokens'] for r in rows),
                gpu_hours=sum(r['total_seconds'] for r in rows)/3600,sources=source,
                mismatches_0=sum(r['zero_mismatch'] for r in rows),mismatches_end=sum(r['last_mismatch'] for r in rows),
                replay_observations=sum(r['replay_n'] for r in rows),groups=agg,profile=layer_summary,archive=archive)
    (out/'train_results.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n',encoding='utf8')
    (out/'train_report.md').write_text(render(result,rows),encoding='utf8')
    return result

def render(result,rows):
    d=result
    complete='已结束' if d['models']==len(SUP)*21 else '未完成'
    lines=['# 短序列查表训练' if len(SUP)>1 else '# 补救训练 · 仅在训练前半段给部分正常题房间提示，所有评测均不提示','',
        f'{complete}，{d["models"]}/{len(SUP)*21} 次。累计训练 {d["train_tokens"]:,} 个合成词元，完成记录合计 {d["gpu_hours"]:.2f} 单卡小时。小时数按各次日志计时，未计排队、启动和意外中断丢弃的进度。','',
        '## 正常表和冲突表','',
        '整表正确要求同一序列八个输出全对，逐问先在每例八格内平均。复制后按 x 的明文出口记新答，按被覆盖的原出口记旧答。六行旧答取其余六个未改非重复槽的均值。'
        '配对只改变同一非重复行 u 的房间。两次按各自整表缺失给出出口称双缺失，读各自本行称双明文。这些是两个互斥的行为指标，不把旧答计为明文正确。','',
        '|模型|监督|种子|整表|逐问|交换 x|复制新答|复制旧答|六行旧答|双缺失|双明文|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in d['groups']:
        fields=['clean_all','clean_cells','swap_x','copy_new','copy_old','copy_six_missing','pair_missing','pair_literal']
        lines.append('|'+'|'.join([r['model'],ARM[r['mode']],str(r['seeds'])]+[point(r[k]) for k in fields])+'|')
    lines+=['','## 房间信息能否被下游使用','',
        '用校准程序在每层拟合独立岭回归读出，报告查询位置及答案位置恢复原房间的准确率和打乱标签对照。'
        '因果测试把两个位置同时换成另一种等价表述中的残差。供体交换 x 与 j 的房间，并同步调整第二张表，保持所有最终答案不变。'
        '如果接收方通过自己的第二张表使用新房间，则转答 b。对照供体改写 j 与 u，保持 x 的房间不变。'
        '转答差为两种供体的 b 命中率相减。正对照只交换第一张表，供体本身答 b。','',
        '下表固定读取第 L/2 层，不搜索最优层。各层数据保留在 train_profile.csv。标记达标种子数仅作解释性筛查，以各自原题和交换题 x 准确率均达 90% 为准，所有种子均进入各率的均值。'
        '未达标模型的干预不能判断某种算法不存在。','',
        '|模型|监督|达标种子|层|查询读出|查询乱标|答案读出|答案乱标|改写转 b|无关转 b|差值|正对照转 b|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in d['groups']:
        profile=next(u for u in d['profile'] if (u['model'],u['mode'],u['layer'])==(r['model'],r['mode'],r['depth']//2))
        cohort=[u for u in rows if u['model']==r['model'] and u['mode']==r['mode']]
        passed=sum(min(u['clean_x'],u['swap_x'])>=90 for u in cohort)
        cells=[r['model'],ARM[r['mode']],f'{passed}/{len(cohort)}',str(profile['layer'])]
        fields=['query_room','query_room_shuffled','answer_room','answer_room_shuffled','rewrite_to_b',
                'sham_to_b','rewrite_minus_sham_to_b','swap_to_b']
        lines.append('|'+'|'.join(cells+[point(profile[k]) for k in fields])+'|')
    lines+=['','## 边界与复核','',
       f'嵌入层移植后与接收方原始首选比较，有 {d["mismatches_0"]}/{d["replay_observations"]} 项不同。'
       f'末层移植后与供体首选比较，有 {d["mismatches_end"]}/{d["replay_observations"]} 项不同。'
       '同一计算改用不同批量时 BF16 数值可能变化。','',
       '评测输入按随机顺序包含全部八个查询，每个答案只用到当前及此前位置。评测时不提供中间标签或正确答案。'
       '早先的查询可能已经影响后续位置，八格不能视为独立测试。'
       '训练条件使用三个配对种子，每个种子分别确定初始化和在线合成数据流。下列区间不包含初始化和训练样本顺序的变异。'
       '区间采用 4,000 次按测试程序重抽，在给定的训练结果下描述性解释，未校正层间多重比较。','',
       '所有率为百分数，差为百分点，gap 指 b 相对 a 的原始 logit 差。'
       '训练是从头学符号任务，不能据此推断通用语言预训练或冻结大模型的层间机制。'
       '同一供体的两个位置也可能携带其他变化信息，单一移植差无法证明只有房间被编码。']
    return '\n'.join(lines)+'\n'


def selftest():
    # In-memory verification only. No training and no files.
    n=16
    keys=np.tile(np.arange(8),(n,1))
    x=np.zeros(n,dtype=int)
    b=x+1
    c=x+2
    f=keys.copy()
    pc=f.copy()
    pc[:,0]=1
    pu=pc.copy()
    pu[:,2]=0
    ps=f.copy()
    ps[:,:2]=[1,0]
    truth=np.stack([f,pc,ps,pu,f,f])
    raw=truth+16
    names=np.array(['clean','copy','swap','other','rewrite','sham'])
    q=keys[:,::-1]
    patch=np.tile((x+16)[None,None,:],(3,3,1))
    patch[1,:2]+=1
    patch[2,0]+=1
    z=dict(queries=q,ops=names,truth=truth,f=f,x=x,j=b,u=c,a=x,b=b,c=c,t=x,r=b,target=x+7,
           probes=np.zeros((3,n,2,4)),full=raw[:,:,::-1],scores=np.eye(8)[truth[:,:,::-1]],
           patch_ops=np.array(['swap','rewrite','sham']),patch_full=patch,patch_scores=np.eye(8)[patch-16],
           zero_mismatch=0,stage_steps=np.array([0,1]),losses=np.array([.3]))
    config=dict(arch=[2,64,128],steps=1,curve=[dict(step=0),dict(step=1)],train_seconds=.1,total_seconds=.2,edited=2)
    v,profiles,checks=read_arrays(config,z)
    assert v['clean_all'].all() and v['pair_literal'].all() and not v['copy_old'].any()
    assert checks['zero_mismatch']==checks['last_mismatch']==0
    assert summarize(profiles[1])['rewrite_minus_sham_to_b']==100
    assert bounds(np.array([[0.,1.,1.,0.]]),4)[0]['point']==.5
    print('PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=Path('mm_run'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--selftest',action='store_true')
    args=parser.parse_args()
    if args.folder.name=='warm_run':SUP=['middle']
    if args.selftest:selftest()
    else:
        data=report(args.folder,args.out or args.folder,args.partial)
        print('Finished',data['models'],'models',data['gpu_hours'],'GPU hours')
