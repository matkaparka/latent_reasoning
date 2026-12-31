"""Recount the new-label and shared-rule experiments using Python and NumPy.

    python -B analysis5.py                  # all checkpoints
    python -B analysis5.py q4 l8 --root results

The input root must contain patch/{model}_{seed}_{family}.npz. Run audit5.py
to verify the original prompts and file digests. No inference is run here.

summary5_MODEL.csv
  Each row uses the same two candidate rows t,w for all donors. "target"
  matches the designated orientation. "opposite" edits the other one.
  "off" edits a third unrelated row. Every comparison keeps the replacement
  label fixed. The column X_pp is target minus opposite in percentage points,
  with no requirement on the unedited winner. The primary rows use the full
  vocabulary (mode token), subset pooled, site main, edit novel, and the
  cycle and tie donors. Mode strict is a sensitivity analysis requiring a
  unique winner among ten digit logits. This is separate from strict tracking.

  "duplicate" writes an existing label d. "d1" and "d2" write distinct
  labels absent from the table. "novel" pools the latter, giving 9,216
  label-specific trials on 4,608 oriented transfers. Unedited and baseline
  responses repeat in that pooled count. Use the duplicate row for unedited
  counts once per transfer. Columns pair_* count program-rendering-label
  triples for which both orientations qualify. The clean subset requires
  unpatched correctness on A, both assigned donors and all three edits for
  each included label (both d1 and d2 for novel). Clean selection always
  uses full-vocabulary winners. Donors P and Q have different correct answers.

  old_room and old_opposite count the corresponding original exits b and c,
  reversed in the opposite orientation. old_opposite predicts a transplanted
  rule only for the ordinary cycle. For the tie donors q'(r)=b in both signs.
  old_direction_pp is old_room minus old_opposite as a rate difference. Its
  control-adjusted value for the cycle is the previous direction D. A follow
  requires old_room and a response equal to the replacement d at the specified
  edit. specific also requires retaining the old room exit under the off edit.
  primary_pp and aligned_pp give strict differences against off and opposite.
  marginal_pp drops the old-response requirement for target minus off.
  X_logit gives the same comparison as X_pp on the d-versus-a logit margin,
  with X_d and X_a reporting each component separately. off_logit, off_d_logit
  and off_a_logit use the unrelated edit as reference.

sweep5_MODEL.csv
  One oriented transfer contributes once (4,608 total). both_* requires
  following d1 AND d2 at the same row for that donor. double_X_pp and
  double_off_pp compare both_target to both_opposite and both_off. The
  label_* statistics compare the matched vs swapped labels at each fixed
  row, averaging the two replacement choices. label_X_pp is this difference
  for target minus opposite, a three-way interaction. Ignoring the inserted
  value gives zero at each fixed row. These sensitivity checks use no gate.

ci5_MODEL.csv
  All estimates are percentages, percentage points or logits. In addition
  to the levels, donor, layout, block and replacement differences use the
  same paired bootstrap. A hyphen denotes left minus right. The same 10,000
  draws sample 32 groups of eight programs within each of the three seeds.
  Orientation, layout, replacement, alphabet, block and donor stay paired
  with a program. Pointwise percentile intervals describe program variation.
  For the original donor and intact baseline X_pp is zero by construction.
"""
import argparse
import csv
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

BASE = Path(__file__).resolve().parent / 'results'
SEED = 20270105
BLOCKS = {'q27': (51,52,51), 'q4': (24,25,24), 'l8': (16,17,16)}
SITES = ('main','next','reverse')
FAMILIES = ('num','cn','gr')
DONORS = ('A','plus','minus','plusO','minusO','plusP','minusP','plusQ','minusQ',
          'tiePlus','tieMinus','tiePlusO','tieMinusO')
RECIPIENTS = ('A',) + tuple(f'{d}_{k}' for d in ('d','d1','d2') for k in ('t','w','o'))
PAIRS = {'cycle':(1,2),'unrelated':(3,4),'P':(5,6),'Q':(7,8),
         'tie':(9,10),'tieO':(11,12),'A':(0,0),'intact':(0,0)}
EDITS = {'duplicate':slice(0,1),'d1':slice(1,2),'d2':slice(2,3),'novel':slice(1,3)}
N = 3 * 3 * 256
SEEDS, FAMS, _ = np.indices((3,3,256)).reshape(3,-1)
UNITS = {'pooled': SEEDS >= 0, **{f: FAMS == i for i,f in enumerate(FAMILIES)},
         **{f'seed{i}': SEEDS == i for i in range(3)}}
SIGN = np.arange(2)


def write(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read(root, model):
    pieces = {}
    bare = None
    for seed in range(3):
        for fam in FAMILIES:
            path = root/'patch'/f'{model}_{seed}_{fam}.npz'
            with np.load(path, allow_pickle=False) as z:
                assert tuple(z['layers']) == BLOCKS[model]
                assert tuple(z['donors']) == DONORS
                assert tuple(z['recipients']) == RECIPIENTS
                if bare is None:
                    bare = z['bare']
                    assert bare.shape == (10,) and len(set(bare)) == 10
                assert np.array_equal(bare,z['bare'])
                for name, shape in [('Y',(3,10,13,256)), ('base',(2,22,256))]:
                    y, score = z[name+'_token'], z[name+'_score']
                    assert y.shape == shape and score.shape == shape+(10,)
                    assert np.isfinite(score).all()
                    pieces.setdefault(name+'_token',[]).append(y)
                    pieces.setdefault(name+'_score',[]).append(score)
                for key in ('a','b','c','d','d1','d2'):
                    digits = z[key]
                    assert digits.shape == (256,) and ((0 <= digits) & (digits < 10)).all()
                    pieces.setdefault(key,[]).append(digits)
    data = {k:np.concatenate(v, axis=-2 if k.endswith('score') else -1) for k,v in pieces.items()}
    assert (np.diff(np.sort([data[k] for k in ('a','b','c','d','d1','d2')],axis=0),axis=0) > 0).all()
    data['bare'] = bare
    return data


def index_digits(y,bare):
    match = y[...,None] == bare
    return np.where(match.any(-1),match.argmax(-1),-1).astype('i1')


def unique_digit(score):
    top = score.max(-1,keepdims=True)
    return np.where((score == top).sum(-1) == 1,score.argmax(-1),-1).astype('i1')


def get_panel(data,site,name):
    """For each sign collect responses to unedited, target, opposite and off."""
    cols = np.array(PAIRS[name])
    base_i = int(site==2)
    base = data['base_token'][base_i]
    raw_a = index_digits(base,data['bare'])
    order = [0,*range(13,22)]
    if name == 'intact':
        values = tuple(np.repeat(data['base_'+key][base_i,order][:,None],2,axis=1)
                       for key in ('token','score'))
    else:
        values = tuple(data['Y_'+key][site][:,cols] for key in ('token','score'))
    tokens, scores = values
    scores = scores.astype(float)
    assert tokens.shape == (10,2,N)
    assert scores.shape == (10,2,N,10)
    a = data['a']
    room = np.stack([data['b'],data['c']])
    d = np.stack([data['d'],data['d1'],data['d2']])[:,None]
    expected = {'P':room,'Q':room[::-1]}.get(name,a)
    correct = raw_a[cols] == expected
    unpatched = raw_a[order] == a
    clean = (correct.all(0) & unpatched[0] &
             unpatched[1:].reshape(3,3,N).all(1))
    # Shape [three replacements, two orientations, N, (digit)].
    def align(x):
        y = x[1:].reshape(3,3,2,N,*x.shape[3:])
        return y[:,SIGN,SIGN], y[:,1-SIGN,SIGN], y[:,2]
    t,w,o = align(scores)
    def column(x,label):
        return np.take_along_axis(x,label[...,None],axis=-1)[...,0]
    logs = {}
    for pref,other in [('X',w),('off',o)]:
        shift = t-other
        rd,ra = column(shift,d),column(shift,a[None,None])
        logs[pref+'_logit'] = rd-ra
        logs['X_d' if pref=='X' else 'off_d_logit'] = rd
        logs['X_a' if pref=='X' else 'off_a_logit'] = ra
    for mode,y in [('token',index_digits(tokens,data['bare'])),('strict',unique_digit(scores))]:
        old = y[0]
        hit = old == room
        match, opp, off = align(y)
        target_ok, other_ok, off_ok = match==d, opp==d, off==d
        shape = target_ok.shape
        common = dict(base_A=unpatched[0], base_donor=correct, old_room=hit,old_opposite=old==room[::-1],
                      old_answer=old==a,old_b=old==room[0],old_c=old==room[1],old_invalid=old<0,
                      old_donor_answer=old==expected)
        common = {k:np.broadcast_to(v,shape) for k,v in common.items()}
        unpatched_edits = unpatched[1:].reshape(3,3,N)
        counts = dict(**common,base_target=unpatched_edits[:,SIGN],base_opposite=unpatched_edits[:,1-SIGN],
                      base_off=np.broadcast_to(unpatched_edits[:,2,None],shape),
                      old_d=old==d,target_d=target_ok,opposite_d=other_ok,off_d=off_ok,
                      target_old=match==room,off_old=off==room,target_answer=match==a,
                      opposite_answer=opp==a,off_answer=off==a,
                      follow_target=hit & target_ok, follow_opposite=hit & other_ok,follow_off=hit & off_ok,
                      specific=hit & target_ok & (off==room),
                      gain=hit & target_ok & ~off_ok, loss=hit & ~target_ok & off_ok)
        diff = lambda x,y: 100 * (x.astype(np.int16)-y)
        measures = dict(X_pp=diff(target_ok,other_ok), marginal_pp=diff(target_ok,off_ok),
                        aligned_pp=diff(counts['follow_target'],counts['follow_opposite']),
                        primary_pp=diff(counts['gain'],counts['loss']),
                        old_direction_pp=diff(counts['old_room'],counts['old_opposite']),
                        old_pct=100*common['old_room'], target_pct=100*target_ok,
                        follow_pct=100*counts['follow_target'],specific_pct=100*counts['specific'])
        if mode == 'token':
            measures.update(logs)
        assert np.array_equal(measures['primary_pp'],diff(counts['follow_target'],counts['follow_off']))
        assert np.all(counts['specific'] <= counts['gain'])
        if name in ('A','intact'):
            for key in ('X_pp','X_logit'):
                if key in measures:
                    assert np.all(measures[key].sum(1)==0)
        # Over two novel labels with the same donor and same edited location.
        sweep, derived = {}, {}
        for label,response in [('target',match),('opposite',opp),('off',off)]:
            same = response[1:] == d[1:]
            swapped = response[1:] == d[1:][::-1]
            sweep['both_'+label] = same.all(0)
            sweep['both_'+label+'_strict'] = same.all(0) & hit
            sweep['both_'+label+'_swapped'] = swapped.all(0)
            derived['label_'+label+'_pp'] = diff(same,swapped).mean(0)
        sweep['specific'] = sweep['both_target_strict'] & (off[1:]==room).all(0)
        for label,ref in [('X','opposite'),('off','off')]:
            derived['double_'+label+'_pp'] = diff(sweep['both_target'],sweep['both_'+ref])
            derived['double_'+label+'_strict_pp'] = diff(sweep['both_target_strict'],
                                                        sweep['both_'+ref+'_strict'])
        derived['label_X_pp'] = derived['label_target_pp']-derived['label_opposite_pp']
        derived['label_vs_off_pp'] = derived['label_target_pp']-derived['label_off_pp']
        # Use raw token IDs to distinguish two different invalid winners.
        oldpair = tokens[0] if mode == 'token' else old
        changed = oldpair[0]!=oldpair[1]
        yield mode,counts,measures,clean,changed,sweep,derived


def groups(x):
    """Sum labels, orientations, renderings and eight programs within each cluster."""
    return x.reshape(-1,3,3,32,8).sum(axis=(0,2,4),dtype=float).ravel()


def masks(clean,edit,mode):
    ix = EDITS[edit]
    clean_pair = clean[ix].all(axis=0)
    include = {**UNITS,'clean':clean_pair}
    if mode=='token':
        include.update({f'seed{i}_{f}': (SEEDS==i)&(FAMS==j)
                        for i in range(3) for j,f in enumerate(FAMILIES)})
        include.update(plus=SIGN[:,None]==0,minus=SIGN[:,None]==1)
    for name,mask in include.items():
        active = np.broadcast_to(mask,(2,N))
        if active.any():
            yield name,active


def collect(model,site,donor,mode,edit,subset,mask,counts,stats,changed,ledger):
    """Input panels have shape [replacement, orientation, program-rendering]."""
    is_sweep = edit=='sweep'
    row=dict(model=model,site=SITES[site],block=BLOCKS[model][site],donor=donor,
             mode=mode,edit=edit,subset=subset)
    m = np.broadcast_to(mask,next(iter(counts.values())).shape)
    paired = m[:,0] & m[:,1]
    row.update(n=int(m.sum()),pair_n=int(paired.sum()),transfers=int(mask.sum()),
               old_pair_change=int((paired & changed).sum()))
    row.update({k:int(np.count_nonzero(v & m)) for k,v in counts.items()})
    keys = ('both_target','specific') if is_sweep else ('old_room','target_d','follow_target','specific')
    for key in keys:
        pos,neg=counts[key][:,0],counts[key][:,1]
        row['pair_both_'+key]=int((paired & pos & neg).sum())
        row['pair_single_'+key]=int((paired & (pos ^ neg)).sum())
    for metric,panel in stats.items():
        row[metric]=float((panel*m).sum(dtype=float)/row['n'])
    if is_sweep:
        assert np.isclose(row['double_X_pp'],100*(row['both_target']-row['both_opposite'])/row['n'])
    else:
        assert np.isclose(row['X_pp'],100*(row['target_d']-row['opposite_d'])/row['n'])
        assert np.isclose(row['primary_pp'],100*(row['follow_target']-row['follow_off'])/row['n'])
        if mode=='token':
            assert np.isclose(row['X_logit'],row['X_d']-row['X_a'])
        else:
            row.update({k:'' for k in ('X_logit','X_d','X_a','off_logit','off_d_logit','off_a_logit')})
    if subset=='pooled' or (mode=='token' and subset in (*FAMILIES,'clean') and
                           edit in ('novel','duplicate','sweep') and donor in ('cycle','tie','unrelated','tieO')):
        denom = groups(m)
        for key,panel in stats.items():
            if mode=='strict' and key not in ('X_pp','primary_pp','double_X_pp'):
                continue
            num = groups(panel*m)
            assert np.isclose(num.sum()/denom.sum(),row[key])
            ledger[(SITES[site],donor,mode,edit,subset,key)] = (num,denom)
    return row


def comparisons(ledger):
    """All paired differences are within the same observations before resampling."""
    for key,(x,n) in ledger.items():
        yield key,'level',x,n
        site,donor,mode,edit,sub,metric=key
        if sub=='clean' or mode!='token':
            continue
        for i,val,what in [(1,k,'donor') for k in {
                'cycle':['unrelated','A','intact'],'tie':['tieO','cycle','A','intact']
                }.get(donor,[])] + [(0,'main','site'),(3,'duplicate','edit')]:
            if i==0 and (site=='main' or donor not in ('tie','cycle','unrelated','tieO')):
                continue
            if i==3 and edit!='novel':
                continue
            other=key[:i]+(val,)+key[i+1:]
            if other not in ledger:
                continue
            y,m=ledger[other]
            # Normalize by repetitions. Novel pools two labels, duplicate one.
            assert np.array_equal(m*n.sum(),n*m.sum())
            diff=key[:i]+(key[i]+'-'+val,)+key[i+1:]
            yield diff,what,x-y*(n.sum()/m.sum()),n
        if donor in ('cycle','tie') and sub=='pooled' and edit=='novel':
            control='unrelated' if donor=='cycle' else 'tieO'
            y,m=ledger[(site,control,mode,edit,sub,metric)]
            u,p=ledger[(site,donor,mode,'duplicate',sub,metric)]
            v,q=ledger[(site,control,mode,'duplicate',sub,metric)]
            assert np.array_equal(n,m) and np.array_equal(n,p*2) and np.array_equal(p,q)
            yield (site,donor+'-'+control,mode,'novel-duplicate',sub,metric),'donor-edit',x-y-2*(u-v),n


def bootstrap(model,ledger):
    rng=np.random.default_rng(SEED)
    weights=np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000) for _ in range(3)]).astype(float)
    rows=[]
    items=list(comparisons(ledger))
    for start in range(0,len(items),128):
        page=items[start:start+128]
        x=np.stack([p[2] for p in page])
        n=np.stack([p[3] for p in page])
        vals=x.sum(axis=1)/n.sum(axis=1)
        draws=x@weights.T
        denom=n@weights.T
        ok=denom>0
        np.divide(draws,denom,out=draws,where=ok)
        if ok.all():
            lo,hi=np.quantile(draws,[.025,.975],axis=1)
        else:
            draws[~ok]=np.nan
            lo,hi=np.nanquantile(draws,[.025,.975],axis=1)
        for i,(key,what,_,_) in enumerate(page):
            site,donor,mode,edit,sub,metric=key
            row=dict(model=model,site=site,donor=donor,mode=mode,edit=edit,subset=sub,
                     measure=metric,contrast=what,n=int(n[i].sum()),draws=int(ok[i].sum()),
                     mean=vals[i],lo=lo[i],hi=hi[i],lo_bonf='',hi_bonf='')
            if (site,mode,edit,sub,metric)==('main','token','novel','pooled','X_pp') and donor in ('cycle','tie'):
                row['lo_bonf'],row['hi_bonf']=np.quantile(draws[i],[.025/6,1-.025/6])
            rows.append(row)
    assert sum(row['lo_bonf']!='' for row in rows)==2
    return rows


def run(root,model):
    data=read(root,model)
    summaries,sweeps,ledger=[],[],{}
    for si in range(3):
        for donor in PAIRS:
            for mode,counts,stats,clean,changed,sweep,derived in get_panel(data,si,donor):
                for edit,ix in EDITS.items():
                    raw={k:x[ix] for k,x in counts.items()}
                    values={k:x[ix] for k,x in stats.items()}
                    for subset,mask in masks(clean,edit,mode):
                        summaries.append(collect(model,si,donor,mode,edit,subset,mask,raw,values,changed,ledger))
                for subset,mask in masks(clean,'novel',mode):
                    raw={k:x[None] for k,x in sweep.items()}
                    values={k:x[None] for k,x in derived.items()}
                    sweeps.append(collect(model,si,donor,mode,'sweep',subset,mask,raw,values,changed,ledger))
    intervals=bootstrap(model,ledger)
    for prefix,rows in [('summary5',summaries),('sweep5',sweeps),('ci5',intervals)]:
        write(root/f'{prefix}_{model}.csv',rows)
    for row in intervals:
        if row['lo_bonf']!='':
            r,=[x for x in summaries if all(x[k]==row[k] for k in ('model','site','donor','mode','subset','edit'))]
            assert r['n']==9216 and r['transfers']==4608
            assert np.isclose(row['mean'],r['X_pp'])
            print(f"{model} {r['donor']} L{r['block']} novel n={r['n']} "
                  f"{r['target_d']}/{r['opposite_d']} X={row['mean']:.4f} pp "
                  f"[{row['lo']:.4f}, {row['hi']:.4f}] "
                  f"Bonferroni [{row['lo_bonf']:.4f}, {row['hi_bonf']:.4f}] "
                  f"margin={r['X_logit']:.4f}",flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    parser=argparse.ArgumentParser(description='Paired analysis of stored phase-five predictions')
    parser.add_argument('models',nargs='*',metavar='model')
    parser.add_argument('--root',type=Path,default=BASE)
    args=parser.parse_args()
    for model in args.models or BLOCKS:
        if model not in BLOCKS:
            parser.error('Expected q27 q4 l8')
        run(args.root,model)
