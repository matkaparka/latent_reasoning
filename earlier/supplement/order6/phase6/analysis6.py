"""Factorial analysis of table order in paired, full-suffix transplants.

    python -B analysis6.py [q4 l8 q27] [--old ../phase5/results] [--root results]
        [--out OTHER_DIRECTORY]

Requires NumPy and the two patch/ directories. With no explicit paths the
input directories are relative to this script. The output directory defaults
to --root. Each call replaces cells6.csv and effects6.csv for the requested
models (all three by default). The data are the same programs throughout.
Use audit6.py separately for independent reconstruction and rerun checks.

Index 0 means PQ, 1 means QP. The first digit of a cell denotes the donor.
Treat cell names as strings. The 00 and 11 cells use archived phase-five
winners and scores. The 01 and 10 cells use the new crossed transplants.
Phase-six unpatched predictions supply the competence checks and intact
control. No repeated measurement is counted as an extra program.

cells6.csv has one row per condition. All winners are full-vocabulary token
IDs, including illegal outputs. A unit is a program rendered in one alphabet.
Counts base_A and base_donor use units and 2*units respectively. The former
uses recipient order, the latter uses donor order and each donor's correct
answer. The A donor repeats the same prompt in both orientations. The
intact reference repeats the recipient's unpatched response instead.
base_edited uses nbase = 3*labels*units. old_hit, old_opposite and
old_answer count unedited outcomes over nold = 2*units. The opposite is the
ordinary cycle's rule prediction, but not in general the tied donor's.

For unused replacements (edit novel), n = 4*units combines both orientations
and both unused digits. The duplicate row uses 2*units. X_pp is target minus
opposite in pp. T_pp is strict old-hit to new-hit against the off edit.
X_logit is target minus opposite on the replacement-versus-gold margin.
X_d and X_a are the two component differences. Rates ending in _pct use
percent; contrasts ending in _pp use percentage points. The 14 checks are
both designated unedited exits, all four matching replacements, and all
eight old exits retained under opposite and unrelated edits. coherent42
requires all 14 for all three alphabets of one program. Its denominator n42
counts programs with all three renderings eligible. Coherence fields are
blank where the corresponding event is not defined.

All layouts use the SAME membership mask within a sample. all retains every
unit. common_clean requires unpatched correctness in both orders for A,
the two donors and all edited recipients for the specified replacement set.
common_support requires all 22 unpatched prompts correct in BOTH orders
within the checkpoint, including both the novel and duplicate prompts.
all_models_clean (available in a three-model run) intersects common_clean for
that donor and edit across all checkpoints. Selection uses no patched winner.

effects6.csv gives paired levels and contrasts. D_R0 and D_R1 change donor
order holding recipient order fixed. R_D0 and R_D1 change recipient order.
donor and recipient average their respective simple effects. interaction is
11-10-01+00 and cross is 10-01. When donor is tie-tieO or cycle-unrelated
the matched control is subtracted on the same units before the comparison.
These differences are given only for masks shared by the two donor pairs.

The three primary contrasts for X_pp on all novel tied pairs in each model
have extra lo_bonf and hi_bonf bounds at quantiles .025/9 and 1-.025/9.
Other intervals are pointwise 95% paired percentile intervals. For subsets
the denominator is recomputed per draw. Resampling uses groups of eight
programs within each seed, pairing all repeated observations. The results
describe variation on the observed tasks, conditional on the chosen blocks.
"""
from pathlib import Path
import argparse
import csv
import os
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
DEPTH = {'q27':51, 'q4':24, 'l8':16}
FAM = ('num','cn','gr')
PAIRS = {'cycle':('plus','minus'), 'tie':('tiePlus','tieMinus'),
         'unrelated':('plusO','minusO'), 'tieO':('tiePlusO','tieMinusO'),
         'P':('plusP','minusP'), 'Q':('plusQ','minusQ'),
         'A':('A','A'), 'intact':('A','A')}
EDITS = {'novel':('d1','d2'), 'duplicate':('d',)}
CELLS = ('00','01','10','11')
D = np.array([0,0,1,1])
R = np.array([0,1,0,1])
N = 256
CONTRASTS = {
    **dict(zip(CELLS,np.eye(4))),
    'D_R0':(-1,0,1,0), 'D_R1':(0,-1,0,1),
    'R_D0':(-1,1,0,0), 'R_D1':(0,0,-1,1),
    'donor':(-.5,-.5,.5,.5), 'recipient':(-.5,.5,-.5,.5),
    'interaction':(1,-1,-1,1), 'cross':(0,-1,1,0),
    'diagonal':(-1,0,0,1)}
PRIMARY = ('donor','recipient','interaction')


def write(dest, rows):
    tmp = dest.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def read(old, root, model, seed, fam):
    filename = f'{model}_{seed}_{fam}.npz'
    with np.load(old/'patch'/filename,allow_pickle=False) as first, \
            np.load(root/'patch'/filename,allow_pickle=False) as second:
        keys = ('a','b','c','d','d1','d2','bare','donors','recipients')
        z = {k:second[k] for k in keys}
        for key in (*keys,'dataset','ids_sha256','table_sha256','length','tail'):
            assert np.array_equal(first[key],second[key]), (filename,key)
        block = DEPTH[model]
        assert tuple(first['layers'])==(block,block+1,block)
        assert tuple(second['layers'])==(block,block)
        assert tuple(second['cross_order'])==('PQ_to_QP','QP_to_PQ')
        assert len(set(z['bare']))==10
        for kind in ('token','score'):
            key = 'Y_'+kind
            before, crossed = first[key],second[key]
            z[key] = np.stack((before[0],crossed[0],crossed[1],before[2]))
            k = 'base_'+kind
            z[k] = second[k]
            if not np.array_equal(first[k],z[k]):
                print(f'Warning: different {k} between runs for {filename}. Check audit6.',file=sys.stderr)
        assert z['Y_token'].shape==(4,10,13,N)
        assert z['Y_score'].shape==(4,10,13,N,10)
        assert z['base_token'].shape==(2,22,N)
        assert z['base_score'].shape==(2,22,N,10)
        assert np.isfinite(z['Y_score']).all() and np.isfinite(z['base_score']).all()
    return z


def collect(z):
    """Compute numerators for each program-rendering before any selection."""
    donors, recs = list(z['donors']),list(z['recipients'])
    arms = donors + recs[1:]
    assert donors[0]==recs[0]=='A' and len(set(arms))==22
    bare = z['bare']
    answer = bare[z['a']]
    room = np.stack([bare[z[k]] for k in ('b','c')])
    base = z['base_token']
    accuracy = base==answer
    # Only the single-table donors change the correct answer at x.
    for key,expected in [('plusP',room[0]),('minusP',room[1]),
                         ('plusQ',room[1]),('minusQ',room[0])]:
        accuracy[:,arms.index(key)] = base[:,arms.index(key)]==expected
    panels = {}
    for name,pair in PAIRS.items():
        cols = [donors.index(k) for k in pair]
        def responses(kind):
            if name=='intact':
                raw=z['base_'+kind][R][:,[arms.index(k) for k in recs]]
                return np.repeat(raw[:,:,None],2,axis=2)
            return z['Y_'+kind][:,:,cols]
        token = responses('token')
        score = responses('score').astype(float)
        assert token.shape==(4,10,2,N)
        base_donor = accuracy[R if name=='intact' else D][:,cols]
        old = token[:,0]==room
        for edit,labels in EDITS.items():
            names = [k+'_'+j for k in labels for j in ('t','w','o')]
            rows = [recs.index(k) for k in names]
            tags = np.stack([z[k] for k in labels])[None,:,None,:]
            target_ids = bare[tags]
            edited = accuracy[R][:,[arms.index(k) for k in names]]
            # Arrays after selecting a role: cell x label x orientation x unit.
            def extract(raw):
                x = raw[:,rows].reshape(4,len(labels),3,2,N,*raw.shape[4:])
                return (np.stack([x[:,:,0,0],x[:,:,1,1]],axis=2),
                        np.stack([x[:,:,1,0],x[:,:,0,1]],axis=2),x[:,:,2])
            t,w,o = extract(token)
            h,g,f = t==target_ids,w==target_ids,o==target_ids
            is_old = old[:,None]
            matched = h & is_old
            all_old = old.all(1)
            all_target = h.all((1,2))
            stable = (o==room).all((1,2)) & (w==room).all((1,2))
            coherent = all_old & all_target & stable
            clean = accuracy[R,0] & base_donor.all(1) & edited.all(1)
            measures = dict(base_A=accuracy[R,0],base_donor=base_donor.sum(1),
                            base_edited=edited.sum(1),base_all=clean,
                            old_hit=old.sum(1),old_opposite=(token[:,0]==room[::-1]).sum(1),
                            old_answer=(token[:,0]==answer).sum(1),both_old=all_old,
                            all_target=all_target,all_opposite=g.all((1,2)),
                            all_off=f.all((1,2)),joint=coherent)
            for key,event in dict(target=h,opposite=g,off=f,
                                  follow_target=matched,follow_opposite=g & is_old,
                                  follow_off=f & is_old,specific=matched & (o==room),
                                  target_answer=t==answer,off_answer=o==answer).items():
                measures[key]=event.sum((1,2))
            tlog,wlog,olog=extract(score)
            def comp(delta,indices):
                return np.take_along_axis(delta,indices[...,None],axis=-1)[...,0].sum((1,2))
            for key,reference in [('X',wlog),('off',olog)]:
                difference=tlog-reference
                measures[key+'_d']=comp(difference,tags)
                measures[key+'_a']=comp(difference,z['a'][None,None,None])
            if name in ('A','intact'):
                assert np.array_equal(measures['target'],measures['opposite'])
                for key in ('X_d','X_a'):
                    assert np.allclose(measures[key],0,atol=1e-10)
            assert np.all(measures['joint']<=measures['all_target'])
            panels[name,edit]=measures
    return panels,accuracy.all((0,1))


def read_model(old,root,model):
    pairs,complete=zip(*(collect(read(old,root,model,s,f)) for s in range(3) for f in FAM))
    # [cell, seed, alphabet, group, program in group].
    grid={}
    for key in pairs[0]:
        fields={}
        for measure in pairs[0][key]:
            fields[measure]=np.stack([p[key][measure] for p in pairs],axis=1).reshape(4,3,3,32,8)
        grid[key]=fields
    return grid,np.stack(complete).reshape(3,3,32,8)


def masks(m, own, support, shared, edit):
    all_units=np.ones_like(support,dtype=bool)
    clean=own['base_all'].all(0)
    for sample,base in [('all',all_units),('common_clean',clean)]:
        yield 'pooled',sample,base
        for f,family in enumerate(FAM):
            yield family,sample,base & (np.arange(3)[None,:,None,None]==f)
        for seed in range(3):
            yield f'seed{seed}',sample,base & (np.arange(3)[:,None,None,None]==seed)
    yield 'pooled','common_support',support
    if shared is not None:
        yield 'pooled','all_models_clean',shared[m,edit]


def aggregate(own,mask,novel):
    """Return paired group numerators and counts with outcome-specific denominators."""
    nlabels=2 if novel else 1
    n=2*nlabels
    units=int(mask.sum())
    programs=int(mask.any(axis=1).sum())
    den=mask.sum(axis=(1,3)).reshape(96).astype(float)
    g={k:(x*mask).sum(axis=(2,4)).reshape(4,96) for k,x in own.items()}
    totals={k:v.sum(axis=1) for k,v in g.items()}
    rates={}
    def add(name,value,divisor=1,factor=100):
        rates[name]=(factor*value,den*divisor)
    add('X_pp',g['target']-g['opposite'],n)
    add('T_pp',g['follow_target']-g['follow_off'],n)
    add('aligned_pp',g['follow_target']-g['follow_opposite'],n)
    add('off_pp',g['target']-g['off'],n)
    add('old_direction_pp',g['old_hit']-g['old_opposite'],2)
    for prefix in ('X','off'):
        d,a=g[prefix+'_d'],g[prefix+'_a']
        add(prefix+'_logit',d-a,n,1)
        add(prefix+'_d',d,n,1)
        add(prefix+'_a',a,n,1)
    for name,divisor in [('base_A',1),('base_donor',2),('base_edited',3*nlabels),
                         ('base_all',1),('old_hit',2),('old_answer',2),('old_opposite',2),
                         ('both_old',1),('all_target',1),('target',n),('opposite',n),
                         ('off',n),('follow_target',n),('specific',n),('target_answer',n)]:
        add(name+'_pct',g[name],divisor)
    # A single-alphabet view has no complete alphabet triplets.
    eligible=mask.all(axis=1)
    n42=int(eligible.sum()) if novel else 0
    if novel:
        add('coherent14_pct',g['joint'])
    if n42:
        programs42=(own['joint'].all(axis=2) & eligible).sum(axis=3).reshape(4,96)
        rates['coherent42_pct']=(100*programs42,eligible.sum(axis=2).reshape(96).astype(float))
    rows=[]
    for c,cell in enumerate(CELLS):
        row=dict(cell=cell,D=int(D[c]),R=int(R[c]),units=units,programs=programs,
                 n=units*n,nold=units*2,nbase=units*3*nlabels,n42=n42)
        row.update({k:int(v[c]) for k,v in totals.items() if k not in ('X_d','X_a','off_d','off_a','joint')})
        row.update(coherent14=int(totals['joint'][c]) if novel else '',
                   coherent42=int(programs42[c].sum()) if n42 else '',
                   coherent14_pct='',coherent42_pct='')
        row.update({k:float(v[c].sum()/d.sum()) for k,(v,d) in rates.items()})
        assert np.isclose(row['X_logit'],row['X_d']-row['X_a'])
        assert np.isclose(row['X_pp'],100*(row['target']-row['opposite'])/row['n'])
        rows.append(row)
    return rows,rates


def select_measures(family,sample,edit,donor):
    # Detailed counts for all panels are in cells6. Limit secondary interval
    # products for the many supplementary breakdowns.
    if family!='pooled':
        if donor not in ('cycle','tie') or edit!='novel' or sample!='all':
            return ()
        return ('X_pp','X_logit','T_pp','coherent14_pct','coherent42_pct')
    core=('X_pp','T_pp','off_pp','X_logit','coherent14_pct','coherent42_pct')
    if sample!='all':
        if donor in ('tie','cycle','tie-tieO','cycle-unrelated'):
            return core
        return ('X_pp','X_logit')
    if edit=='duplicate':
        return ('X_pp','T_pp','off_pp','X_logit')
    return core+('aligned_pp','old_direction_pp','old_hit_pct','old_answer_pct',
                 'target_pct','opposite_pct','off_pct','all_target_pct','specific_pct',
                 'X_d','X_a','off_logit','base_A_pct','base_donor_pct','base_edited_pct')


def append_effects(requests,meta,rates,subtract=None):
    matrix=np.array(list(CONTRASTS.values()),dtype=float)
    for key in select_measures(meta['family'],meta['sample'],meta['edit'],meta['donor']):
        if key not in rates:
            continue
        numerator,den=rates[key]
        if subtract is not None:
            assert np.array_equal(den,subtract[key][1])
            numerator=numerator-subtract[key][0]
        stacked=matrix@numerator
        assert np.allclose(stacked[8]-stacked[9],stacked[11])
        for name,groups in zip(CONTRASTS,stacked):
            item=dict(**meta,measure=key,contrast=name,n=int(den.sum()))
            requests.append((item,groups,den))


def bootstrap(requests):
    rng=np.random.default_rng(20270106)
    draws=np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000)
                     for _ in range(3)]).astype(float)
    rows=[]
    for start in range(0,len(requests),96):
        part=requests[start:start+96]
        nums=np.stack([x[1] for x in part])
        den=np.stack([x[2] for x in part])
        means=nums.sum(1)/den.sum(1)
        d=den@draws.T
        ok=d>0
        vals=nums@draws.T
        np.divide(vals,d,out=vals,where=ok)
        if ok.all():
            lo,hi=np.quantile(vals,[.025,.975],axis=1)
        else:
            vals[~ok]=np.nan
            lo,hi=np.nanquantile(vals,[.025,.975],axis=1)
        for i,(item,_,_) in enumerate(part):
            adjusted=(item['donor']=='tie' and item['family']=='pooled'
                      and item['sample']=='all' and item['edit']=='novel'
                      and item['measure']=='X_pp' and item['contrast'] in PRIMARY)
            low,high=np.quantile(vals[i],[.025/9,1-.025/9]) if adjusted else ('','')
            rows.append(dict(**item,mean=means[i],lo=lo[i],hi=hi[i],lo_bonf=low,
                             hi_bonf=high,draws=int(ok[i].sum())))
    assert sum(row['lo_bonf']!='' for row in rows)==3
    return rows


def analyze(model,grid,support,shared):
    cells,requests=[],[]
    for edit in EDITS:
        retained={}
        for donor in PAIRS:
            own=grid[donor,edit]
            for family,sample,mask in masks(donor,own,support,shared,edit):
                if not mask.any():
                    continue
                meta=dict(model=model,block=DEPTH[model],donor=donor,
                          family=family,sample=sample,edit=edit)
                rows,rates=aggregate(own,mask,edit=='novel')
                cells.extend(dict(**meta,**r) for r in rows)
                append_effects(requests,meta,rates)
                if family=='pooled' and sample in ('all','common_support'):
                    retained[donor,sample]=rates
        for donor,ref in [('tie','tieO'),('cycle','unrelated')]:
            for sample in ('all','common_support'):
                if (donor,sample) not in retained:
                    continue
                meta=dict(model=model,block=DEPTH[model],donor=donor+'-'+ref,
                          family='pooled',sample=sample,edit=edit)
                append_effects(requests,meta,retained[donor,sample],retained[ref,sample])
    effects=bootstrap(requests)
    for r in effects:
        if r['lo_bonf']!='':
            print(f"{model} tie {r['contrast']} {r['mean']:.4f} "
                  f"[{r['lo']:.4f}, {r['hi']:.4f}] "
                  f"Bonferroni [{r['lo_bonf']:.4f}, {r['hi_bonf']:.4f}] pp",flush=True)
    return cells,effects


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser(description='Table order analysis. Always pair the same programs.')
    p.add_argument('models',nargs='*')
    p.add_argument('--root',type=Path,default=HERE/'results')
    p.add_argument('--old',type=Path,default=HERE.parent/'phase5'/'results')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    models=args.models or list(DEPTH)
    if not set(models)<=set(DEPTH) or len(set(models))!=len(models):
        p.error('Use q4 l8 q27, at most once each')
    out=args.out or args.root
    all_models={m:read_model(args.old,args.root,m) for m in models}
    shared=None
    if set(models)==set(DEPTH):
        shared={key:np.logical_and.reduce([groups[key]['base_all'].all(0)
                                           for groups,_ in all_models.values()])
                for key in all_models[models[0]][0]}
    cells,effects=[],[]
    for model,(grid,support) in all_models.items():
        a,b=analyze(model,grid,support,shared)
        cells.extend(a)
        effects.extend(b)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'cells6.csv',cells)
    write(out/'effects6.csv',effects)
    print(f'{len(cells)} cells and {len(effects)} estimates, including paired contrasts')


if __name__=='__main__':
    main()
