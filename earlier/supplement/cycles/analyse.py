"""Paired inference for three-cycle and suffix experiments. Only NumPy is required."""
from pathlib import Path
import os,csv,json,subprocess,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from design import *
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=ROOT/'results'
EPS=1e-9
ARM=A_KEYS+C_KEYS
def write(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def ranking(y):
    mx=y.max(-1,keepdims=True)
    return np.where((y==mx).sum(-1)==1,y.argmax(-1),-1)
def decode(tok,codes):
    same=tok[...,None]==codes
    return np.where(same.any(-1),same.argmax(-1),-1)
def read():
    fields=[]
    for seed in ip.SEEDS:
        programs=ip.data(seed,8,'test')
        tables,v=make(programs,seed)
        r=np.arange(256)
        labels=np.stack([compose(*tables[k])[r,programs['u' if k in C_KEYS else 'x']] for k in ARM])
        abc=compose(programs['P'],programs['Q'])[r[None,:],np.stack([programs[k] for k in ('x','j','u')])]
        for f in ip.FAM:
            with np.load(DATA/'patch'/f'q27_{seed}_{f}.npz') as z:
                assert np.array_equal(z['v'],v)
                def concat(s,axis):
                    return np.concatenate([z[k+'_'+s] for k in ('A','C')],axis)
                raw=concat('patch_token',2)
                rawbase=concat('base_token',0)
                sc=concat('patch_score',2)[...,:8].astype(float)
                bs=concat('base_score',0)[...,:8]
                fields.append(dict(abc=abc,labels=labels,raw=raw,token=decode(raw,z['bare']),strict=ranking(sc),score=sc.swapaxes(-1,-2),
                                   base=decode(rawbase,z['bare']),base_strict=ranking(bs)))
    return {k:np.concatenate([o[k] for o in fields],-1) for k in fields[0]}
def compute(z,mode):
    a,b,c=z['abc']
    ix={k:i for i,k in enumerate(ARM)}
    raw=z['raw']
    y=z[mode]
    def hit(k,t):return (y[:,:,ix[k]]==t).astype(float)
    def logits(k,t):return np.take_along_axis(z['score'][:,:,ix[k]],t[None,None,None,:],axis=2)[:,:,0]
    m=dict()
    for k in ARM:
        m['base_'+k]=np.broadcast_to((z['base' if mode=='token' else 'base_strict'][ix[k]]==z['labels'][ix[k]]).astype(float),y.shape[:2]+(len(a),))
    for sign,r,q in [('plus',b,c),('minus',c,b)]:
        g=lambda k,v:m.__setitem__(sign+'_'+k,v)
        for suffix,name in [('', ''),('O','ctrl_')]:
            k=sign+suffix
            for tag,goal in [('room',r),('rule',q),('original',a)]:
                g(name+tag,hit(k,goal))
            g(name+'outside_three',1-hit(k,r)-hit(k,q)-hit(k,a))
            g(name+'invalid',(y[:,:,ix[k]]<0).astype(float))
            g(name+'change',(raw[:,:,ix[k]]!=raw[:,:,ix['A']]).astype(float))
        g('P_only',hit(sign+'P',r))
        g('Q_only',hit(sign+'Q',q))
        g('room_net',hit(sign,r)-hit(sign+'O',r))
        g('rule_net',hit(sign,q)-hit(sign+'O',q))
        g('D',m[sign+'_room_net']-m[sign+'_rule_net'])
        g('logit_D',(logits(sign,r)-logits(sign,q))-(logits(sign+'O',r)-logits(sign+'O',q)))
        # Relative movement vs unchanged answer, compared with matched control.
        for name,t in [('room',r),('rule',q)]:
            g('logit_'+name,(logits(sign,t)-logits(sign,a))-(logits(sign+'O',t)-logits(sign+'O',a)))
    for k in list(m):
        if k.startswith('plus_'):
            m[k[5:]]=(m[k]+m['minus_'+k[5:]])/2
    for prefix in ('','ctrl_'):
        assert np.all(sum(m[prefix+k] for k in ('room','rule','original','outside_three'))==1)
    m.update(rewrite=hit('rewrite',b),other=hit('other',b),swap=hit('swap',b),swapO=hit('swapO',b),
             replay=hit('A',b),edit=hit('edit',(a+1)%8),
             G=hit('rewrite',b)-hit('other',b),G_match=hit('rewrite',b)-hit('swapO',b),
             H=hit('swap',b)-hit('other',b),
             rewrite_change=(raw[:,:,ix['rewrite']]!=raw[:,:,ix['A']]).astype(float),
             C_a=hit('C',a),CU_a=hit('U',a),CU_c=hit('U',c),CU_net=hit('U',a)-hit('C',a),
             both_room=hit('plus',b)*hit('minus',c),both_rule=hit('plus',c)*hit('minus',b),
             orientation_change=(raw[:,:,ix['plus']]!=raw[:,:,ix['minus']]).astype(float),
             either=m['room']+m['rule'],direction_same_exit=hit('plus',b)*hit('minus',b)+hit('plus',c)*hit('minus',c))
    return m
def samples():
    # 96 clusters. Columns remain paired across seeds' renderings, layers, scopes, and edits.
    rng=np.random.default_rng(20261230)
    return np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000) for _ in range(3)])/96.
def groups(arr,fam=None):
    # Last axis order = seed, rendering, test block, example in block.
    t=arr.reshape(*arr.shape[:-1],3,3,32,8)
    t=t.mean(axis=-3) if fam is None else np.take(t,fam,axis=-3)
    return t.mean(axis=-1).reshape(*arr.shape[:-1],96)
def ci(vals,w):
    n=vals.shape[:-1]
    means=vals.mean(axis=-1)
    sim=w@vals.reshape(-1,96).T
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    return np.stack([means,lo.reshape(n),hi.reshape(n)],axis=-1)
def get_boot(m,keys,w,fam):
    inp=np.stack([m[k] for k in keys])
    reduced=groups(inp,fam)
    # levels, paired differences across scopes, then adjacent layer differences and interaction
    dl=reduced[:,2]-reduced[:,1] # L52 minus L51
    dx=reduced[:,:,2]-reduced[:,:,0] # all minus last
    rows=[]
    f='pooled' if fam is None else ip.FAM[fam]
    def emit(v,tag,names):
        stats=ci(v,w)
        for i,k in enumerate(keys):
            unit='logits' if 'logit_' in k else 'pp'
            scale=1 if unit=='logits' else 100
            for j,(l,s) in enumerate(names):
                q=stats[i,j]*scale
                rows.append(dict(family=f,contrast=tag,layer=l,scope=s,measure=k,unit=unit,mean=q[0],lo=q[1],hi=q[2]))
    emit(reduced.reshape(len(keys),12,96),'level',[(str(l),s) for l in LAYERS for s in SCOPES])
    emit(dx,'scope',[(str(l),'all-last') for l in LAYERS])
    emit(dl,'layer',[('52-51',s) for s in SCOPES])
    emit((dx[:,2]-dx[:,1])[:,None],'interaction',[('52-51','all-last')])
    return rows
def summary(z,mode,m):
    rows=[]
    basehit=z['base']==z['labels']
    ok=basehit[[ARM.index(k) for k in ('A','plus','minus','plusO','minusO')]].all(0)
    clean=basehit[[ARM.index(k) for k in ('A','plus','minus')]].all(0)
    byz=np.broadcast_to(np.arange(3)[:,None,None],(3,3,256)).ravel()
    byf=np.broadcast_to(np.arange(3)[None,:,None],(3,3,256)).ravel()
    masks={'pooled':byz>=0,'clean':clean,'clean_matched':ok}
    masks.update({fam:byf==j for j,fam in enumerate(ip.FAM)})
    masks.update({f'seed{i}':byz==i for i in ip.SEEDS})
    masks.update({f'seed{i}_{fam}':(byz==i)&(byf==j) for i in ip.SEEDS for j,fam in enumerate(ip.FAM)})
    for sub,mask in masks.items():
        for li,l in enumerate(LAYERS):
            for si,s in enumerate(SCOPES):
                row=dict(mode=mode,subset=sub,layer=l,scope=s,renderings=int(mask.sum()),cycle_trials=int(2*mask.sum()))
                for k,v in m.items():
                    row[k]=v[li,si,mask].mean()*(1 if 'logit_' in k else 100)
                rows.append(row)
    return rows
def main():
    audit=json.loads(subprocess.check_output([sys.executable,'-B',str(ROOT/'audit3.py'),'--require-exact']))
    assert audit['complete'] and audit['manifest_shards_verified']==9
    OUT.mkdir(exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=1))
    w=samples()
    z=read()
    m=compute(z,'token')
    rows=summary(z,'token',m)+summary(z,'strict',compute(z,'strict'))
    for row in rows:
        if row['mode']=='token' and row['subset']=='pooled':
            site=audit['pooled']['sites'][f"L{row['layer']}_{row['scope']}"]
            assert abs(row['D']-site['P_minus_Q_net_pp'])<EPS
            assert abs(row['room']*46.08-site['P_hits'])<EPS
            assert abs(row['rule']*46.08-site['Q_hits'])<EPS
            assert abs(row['rewrite']*23.04-site['controls']['rewrite_b'])<EPS
    write('outcomes',rows)
    metrics=['room','rule','ctrl_room','ctrl_rule','room_net','rule_net','D','G','G_match','H','P_only','Q_only',
             'edit','CU_net','change','both_room','both_rule','logit_D','logit_room','logit_rule','plus_D','minus_D']
    estimates=[]
    for fam in (None,0,1,2):
        estimates+=get_boot(m,metrics,w,fam)
    write('estimates',estimates)
    print('All checks passed. Full-vocabulary rates and differences in percentage points.')
    for r in rows[:12]:
        print(r['layer'],r['scope'],*[f"{k}={r[k]:.3f}" for k in ('room','rule','D','G','H')])
if __name__=='__main__':main()
