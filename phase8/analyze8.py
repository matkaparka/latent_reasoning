"""Offline six-donor query rotation analysis. NumPy only.

Use python -B analyze8.py [q27 q4 l8] [--root results] [--out results].
One logical program is rendered in all three alphabets. All estimates give
the same weight to every included rendering. The resampler keeps the three
renderings, all conditions and all checkpoints together within the original
eight-program blocks, resampled separately within each of the three seeds.
Never treat individual donors, edges, edits or text forms as independent.

M swaps the receiver's P entries at x and the current query. F uses a fixed
receiver with x, m and z all pointing to r. The six donor tables are common.
All unpatched answers are a, including edited receivers. Unused replacements
d1 and d2 define 'novel'. 'duplicate' uses one other existing digit d.
Every winner is the full-vocabulary exact token. Digit probabilities in
donor8.csv are conditional on the ten stored bare digits only.

In matrix8.csv Dqm_pp uses the two edges changing the m entry when querying q.
Each edge assigns equal weight to the two directions and replacement labels.
X is the difference in inserted-digit wins between matching and opposite edits.
D averages X across two edges. K = ((Dmm-Dmz)+(Dzz-Dzm))/2 omits x entirely.
Cx, Cm and Cz are the diagonal entry minus the two other entries in that row.
diag_off is their mean. Suffixes _pp and _pct denote percentage points and
percent. Logit contrasts compare the inserted digit minus a across edits.
Primary K intervals for M and validation K intervals for F use two separate
families of six comparisons, one per model and table order within each panel.
These panels share inputs and their sampling errors can be correlated.
In matrix8.csv max_q concatenates ties and all_rows_strict requires a unique
diagonal winner in each row of the mean matrix. In overview8.csv, patched
rates use the two on-query edges, while intact donor summaries use all six
edges, weighting all six donors equally. TV is total variation times 100.
JS is Jensen-Shannon divergence in nats. Accuracy and outside-digit rates
always use the full-vocabulary winner.
All other intervals are pointwise. Pooled, unfiltered unused-digit trials
are primary. The secondary clean subset requires unpatched correctness of
all relevant edits and all six donors under all three queries in BOTH PQ and
QP for the same receiver type, model, rendering, program and edit family.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import csv
from pathlib import Path
import numpy as np
from schema7 import BLOCKS, RECS, SIX, LAYOUTS, CELLS, ip
from design7 import EDGES
from design8 import VARIANTS, ARMS8

HERE = Path(__file__).resolve().parent
CORE = ('PQ', 'QP')
LABELS = {'novel': ('d1', 'd2'), 'duplicate': ('d',)}
SEED = 2026123108
DRAWS = 10000
ROLES = 'xmz'
AUX = ('a', 'b', 'c', 'd', 'd1', 'd2', 'x', 'm', 'z')
assert tuple(VARIANTS) == tuple(r+q for r in 'MF' for q in ROLES)
assert tuple(ARMS8) == RECS+SIX and RECS[0] == 'A'
assert tuple(e[2] for e in EDGES) == (0,0,1,1,2,2)
IND = np.array([[SIX.index(a),SIX.index(b)] for a,b,_ in EDGES])
EDGE_NAMES = [ROLES[k]+str(1+i%2) for i,(_,_,k) in enumerate(EDGES)]
assert tuple(ip.SEEDS)==(0,1,2) and len(ip.FAM)==3
assert LAYOUTS[:2]==CORE and CELLS[:2]==CORE


def save(path, rows):
    assert rows
    keys = list(dict.fromkeys(k for item in rows for k in item))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_shards(root, model):
    """Flatten by seed, alphabet, program. Validate against canonical x outputs."""
    pieces = []
    bare = n = None
    for seed in ip.SEEDS:
        for fam in ip.FAM:
            name = f'{model}_{seed}_{fam}_0.npz'
            with np.load(root/'rotate'/name,allow_pickle=False) as r, \
                 np.load(root/'work'/name,allow_pickle=False) as w:
                p = {k:w[k] for k in AUX}
                for k in (*AUX,'bare'):
                    if k in r:
                        assert np.array_equal(w[k],r[k]),(name,k)
                if bare is None:
                    bare = w['bare']
                    n = len(w['a'])
                    assert bare.shape==(10,) and np.unique(bare).size==10 and n>0 and n%8==0
                assert np.array_equal(bare,w['bare'])
                assert all(v.shape==(n,) for v in p.values())
                for names,size in ((AUX[:6],10),(AUX[6:],8)):
                    codes = np.stack([p[k] for k in names])
                    assert codes.min()>=0 and codes.max()<size
                    assert (np.diff(np.sort(codes,axis=0),axis=0)>0).all()
                for k,expected in [('cells',CELLS),('layouts',LAYOUTS),('variants',VARIANTS),
                                   ('recipients',RECS),('donors',SIX),('arms',ARMS8)]:
                    if k in r:
                        assert tuple(r[k])==tuple(expected),(name,k,r[k])
                assert tuple(w['cells'])==CELLS and tuple(w['layouts'])==LAYOUTS
                assert tuple(w['recipients'])==RECS
                dcols = [tuple(w['donors']).index(k) for k in SIX]
                acols = [tuple(w['arms']).index(k) for k in ARMS8]
                for kind,shape in [('Y',(len(CELLS),6,10,6,n)),('base',(len(LAYOUTS),6,16,n))]:
                    a = p[kind+'_token'] = r[kind+'_token']
                    b = p[kind+'_score'] = r[kind+'_score']
                    assert a.shape==shape and b.shape==shape+(10,),(name,kind,a.shape,b.shape)
                    # All M cells and both F core cells must be complete.
                    for u,v in ((a[:,:3],b[:,:3]),(a[:2,3:],b[:2,3:])):
                        assert (u>=0).all() and np.isfinite(v).all(),(name,kind)
                    assert (a[2:,3:]==-1).all() and np.isnan(b[2:,3:]).all(),(name,kind)
                    for key in ('token','score'):
                        z = p[kind+'_'+key]
                        old = w[kind+'_'+key]
                        if kind=='Y':
                            assert np.array_equal(z[:2,0],old[:2][:,:,dcols]), (name,key,'Mx in PQ/QP')
                        else:
                            assert np.array_equal(z[:,0],old[:,acols]), (name,key,'Mx unpatched')
                            assert np.array_equal(z[:2,:3,10:],z[:2,3:,10:]), (name,key,'donors M/F')
                pieces.append(p)
    z = {'n':n,'bare':bare}
    for k in tuple(pieces[0]):
        z[k] = np.concatenate([p.pop(k) for p in pieces],axis=-2 if k.endswith('_score') else -1)
    for k in AUX:
        a = z[k].reshape(3,3,n)
        assert (a==a[:,:1]).all(),(model,k)
    return z


def layouts(cell):
    if 'to' in cell and '_' not in cell:
        return tuple(cell.split('to'))
    if cell.startswith('s'):
        return cell[1:],cell
    name = cell.split('_')[0]
    return name,name


def groups(n):
    seed,fam,_ = np.indices((3,3,n)).reshape(3,-1)
    d = {'pooled':np.ones(9*n,dtype=bool)}
    d.update({f:fam==j for j,f in enumerate(ip.FAM)})
    d.update({f'seed{s}':seed==s for s in ip.SEEDS})
    return d


def sizes(mask):
    useful = mask.reshape(3,3,-1)
    return dict(units=int(mask.sum()),programs=int(useful.any(1).sum()),
                groups=int(useful.any(1).reshape(-1,8).any(1).sum()))


class Bootstrap:
    """Use one multinomial draw matrix for every condition."""
    def __init__(self,n):
        g = n//8
        rng = np.random.Generator(np.random.PCG64(SEED))
        self.draws = np.hstack([rng.multinomial(g,np.full(g,1/g),size=DRAWS)
                                for _ in ip.SEEDS]).T.copy().astype(float)
        self.rows = []

    @staticmethod
    def aggregate(a):
        return a.reshape(len(a),3,3,-1,8).sum((2,4),dtype=float).reshape(len(a),-1)

    def add(self,meta,values,mask):
        if not mask.any():
            return
        keys = list(values)
        x = np.stack(list(values.values()))
        assert np.isfinite(x).all() and x.shape==(len(keys),mask.size)
        num = self.aggregate(x*mask)
        den = self.aggregate(mask[None])
        point = num.sum(1)/den.sum()
        weights = (den @ self.draws).ravel()
        ok = weights>0
        a = (num @ self.draws)[:,ok]/weights[ok]
        lo,hi = np.quantile(a,[.025,.975],axis=1)
        for i,k in enumerate(keys):
            row = dict(**meta,measure=k,**sizes(mask),mean=point[i],lo=lo[i],hi=hi[i],
                       draws=int(ok.sum()),adjusted_family='',comparisons='',lo_bonf='',hi_bonf='')
            if (k=='K_pp' and meta['group']=='pooled' and meta['sample']=='all'
                and meta['edit']=='novel' and meta['cell'] in CORE):
                assert ok.all()
                l,h = np.quantile(a[i],[.025/6,1-.025/6])
                row.update(adjusted_family='rotation_'+meta['receiver'],comparisons=6,lo_bonf=l,hi_bonf=h)
            self.rows.append(row)


def unpatched(z,sl,layout):
    """Return [query,edge,unit] donor diagnostics from intact inputs."""
    i = LAYOUTS.index(layout)
    base = z['base_token'][i,sl,10:]
    logits = z['base_score'][i,sl,10:].astype(float)
    scored = logits-logits.max(-1,keepdims=True)
    logp = scored - np.log(np.exp(scored).sum(-1,keepdims=True))
    p = np.exp(logp)
    correct = base==z['bare'][z['a']]
    # [query,edge,side,unit] with t side first, w side second.
    winners = base[:,IND]
    l,r = p[:,IND[:,0]],p[:,IND[:,1]]
    ll,lr = logp[:,IND[:,0]],logp[:,IND[:,1]]
    mid = np.logaddexp(ll,lr)-np.log(2.)
    rows = np.arange(z['a'].size)
    raw = logits[:,:,rows,z['a']]
    truth = p[:,:,rows,z['a']]
    assert truth.shape==base.shape
    def gap(v):
        return np.abs(v[:,IND[:,0]]-v[:,IND[:,1]])
    alt = logits.copy()
    alt[:,:,rows,z['a']] = -np.inf
    margin = raw-alt.max(-1)
    return dict(equal_winner_pct=100.*(winners[:,:,0]==winners[:,:,1]),
                both_correct_pct=100.*correct[:,IND].all(2),
                accuracy_pct=100.*correct[:,IND].mean(2),
                outside_digits_pct=100.*(~np.isin(winners,z['bare'])).mean(2),
                tv_pct=50.*np.abs(l-r).sum(-1),
                js_nats=.5*((l*(ll-mid)).sum(-1)+(r*(lr-mid)).sum(-1)),
                truth_digit_probability_pct=100.*truth[:,IND].mean(2),
                abs_truth_probability_gap_pp=100.*gap(truth),
                abs_truth_logit_gap=gap(raw),abs_margin_gap=gap(margin),
                truth_minus_best_alternative=margin[:,IND].mean(2))


def events(z,sl,cell,edit):
    """Each value has query, edge, unit axes with sides and labels averaged."""
    labels = LABELS[edit]
    digits = np.stack([z[k] for k in labels])
    new = z['bare'][digits]
    answer = z['bare'][z['a']]
    rooms = z['bare'][np.stack((z['b'],z['c']))]
    d,r = layouts(cell)
    dl,rl = LAYOUTS.index(d),LAYOUTS.index(r)
    base = z['base_token'][rl,sl,:10]
    donor_ok = z['base_token'][dl,sl,10:]==answer
    y = z['Y_token'][CELLS.index(cell),sl]
    s = z['Y_score'][CELLS.index(cell),sl].astype(float)
    assert np.all(y>=0)
    old = y[:,0][:,IND]==rooms
    row = np.array([[RECS.index(k+'_'+pos) for k in labels] for pos in 'two'])
    # First three axes are query, edge and oriented donor. The last two are
    # replacement digit k and program-rendering.
    def pick(v,rec):
        return v[:,rec,IND[:,:,None]]
    def mean(v):
        return 100.*v.mean((2,3))
    def logit(v,index):
        want = np.take_along_axis(v,index[None,None,None,...,None],axis=-1)[...,0]
        return want.mean((2,3))
    t,o,f = (pick(y,i) for i in (row[:2],row[1::-1],row[2]))
    t_hit,o_hit,f_hit = t==new,o==new,f==new
    gated = old[:,:,:,None]
    vals = dict(target_pct=mean(t_hit),opposite_pct=mean(o_hit),off_pct=mean(f_hit),
                follow_target_pct=mean(gated & t_hit),follow_off_pct=mean(gated & f_hit),
                follow_opposite_pct=mean(gated & o_hit),
                old_hit_pct=100.*old.mean(2),old_answer_pct=100.*(y[:,0][:,IND]==answer).mean(2),
                base_donor_pct=100.*donor_ok[:,IND].mean(2),
                changed_pct=mean(t!=o[:,:,::-1]),
                base_receiver_pct=np.broadcast_to(100.*(base[:,0]==answer)[:,None],old.shape[:2]+old.shape[3:]),
                base_edited_pct=np.broadcast_to(100.*(base[:,row.ravel()]==answer).mean(1)[:,None],
                                                old.shape[:2]+old.shape[3:]),
                base_new_pct=np.broadcast_to(100.*(base[:,row]==new).mean((1,2))[:,None],
                                             old.shape[:2]+old.shape[3:]))
    vals['X_pp'] = vals['target_pct']-vals['opposite_pct']
    vals['T_pp'] = vals['follow_target_pct']-vals['follow_off_pct']
    vals['aligned_pp'] = vals['follow_target_pct']-vals['follow_opposite_pct']
    vals['off_pp'] = vals['target_pct']-vals['off_pct']
    ts,os = pick(s,row[:2]),pick(s,row[1::-1])
    for label,ix in [('d',digits),('a',z['a'][None])]:
        for name,v in [('target',ts),('opposite',os)]:
            vals[name+'_'+label+'_logit'] = logit(v,ix)
        vals['X_'+label] = vals['target_'+label+'_logit']-vals['opposite_'+label+'_logit']
    vals['X_logit'] = vals['X_d']-vals['X_a']
    if edit=='novel':
        vals['coherent14_pct'] = 100.*(old.all(2) & t_hit.all((2,3)) &
                                  (o==rooms[:,None,:]).all((2,3)) & (f==rooms[:,None,:]).all((2,3)))
        vals['label_X_pp'] = vals['X_pp']-mean(t==new[::-1])+mean(o==new[::-1])
    assert all(v.shape==(3,6,new.shape[-1]) and np.isfinite(v).all() for v in vals.values())
    return vals


def matrix(values):
    """Coordinate means and within-program contrasts for each measure."""
    D = values.reshape(3,3,2,-1).mean(2)
    diag = D[np.arange(3),np.arange(3)].mean(0)
    off = D[~np.eye(3,dtype=bool)].mean(0)
    result = {'D'+q+k:D[i,j] for i,q in enumerate(ROLES) for j,k in enumerate(ROLES)}
    result.update({'C'+q:D[i,i]-D[i,np.arange(3)!=i].mean(0) for i,q in enumerate(ROLES)})
    mm_mz,zz_zm = D[1,1]-D[1,2],D[2,2]-D[2,1]
    result.update(diag=diag,off=off,diag_off=diag-off,xx_xm=D[0,0]-D[0,1],xx_xz=D[0,0]-D[0,2],
                  mm_mz=mm_mz,zz_zm=zz_zm,
                  mm_mx=D[1,1]-D[1,0],zz_zx=D[2,2]-D[2,0],
                  K=(mm_mz+zz_zm)/2,vs_x=(D[1,1]-D[1,0]+D[2,2]-D[2,0])/2,
                  move_m=(D[1,1]-D[1,0]+D[0,0]-D[0,1])/2,
                  move_z=(D[2,2]-D[2,0]+D[0,0]-D[0,2])/2)
    assert np.allclose(result['diag_off'],(result['Cx']+result['Cm']+result['Cz'])/3)
    return result


def contrasts(v):
    out = {}
    for k,suffix in [('X_pp','pp'),('X_logit','logit'),('T_pp','T_pp'),
                     ('label_X_pp','label_pp'),('aligned_pp','aligned_pp')]:
        if k not in v:
            continue
        for measure,val in matrix(v[k]).items():
            if k in ('X_pp','X_logit') or measure in ('K','diag_off'):
                out[measure+'_'+suffix]=val
    return out


def per_edge(meta,values,mask,edit=None):
    """Edge rates plus raw integer denominators. Omit 42-checks for partial triples."""
    n = int(mask.sum())
    u = sizes(mask)
    allthree = mask.reshape(3,3,-1).all(1)
    rates = {k:v[:,:,mask].mean(-1) for k,v in values.items()}
    for i,q in enumerate(ROLES):
        for j,(left,right,k) in enumerate(EDGES):
            row = dict(**meta,query=q,coordinate=ROLES[k],edge=EDGE_NAMES[j],left=left,right=right,**u)
            row.update({name:v[i,j] for name,v in rates.items()})
            if edit:
                m = len(LABELS[edit])
                row.update(n=2*m*n,nold=2*n,nbase=3*m*n)
                for name in ('target','opposite','off','follow_target','follow_off','follow_opposite',
                             'changed','old_hit','old_answer','base_donor','base_receiver','base_edited','base_new'):
                    den = (row['nold'] if name in ('old_hit','old_answer','base_donor') else
                           row['nbase'] if name in ('base_edited','base_new') else n if name=='base_receiver'
                           else row['n'])
                    count = row[name+'_pct']*den/100.
                    assert abs(round(count)-count)<1e-8
                    row[name] = round(count)
                assert np.isclose(row['X_pp'],100.*(row['target']-row['opposite'])/row['n'])
                assert np.isclose(row['T_pp'],100.*(row['follow_target']-row['follow_off'])/row['n'])
                if edit=='novel':
                    joint = values['coherent14_pct'][i,j].reshape(3,3,-1).all(1)
                    row.update(coherent14=round(row['coherent14_pct']*n/100.),n42=int(allthree.sum()),
                               coherent42=int((allthree & joint).sum()),
                               coherent42_pct=100.*joint[allthree].mean() if allthree.any() else '')
            yield row


def verify(z,model):
    """Report equality checks for causally identical suffix/prefix interventions."""
    def compare(name,left,right):
        rows = {}
        for key in ('token','score'):
            y = z['Y_'+key][:,:3]
            a,b = left(y),right(y)
            rows[key+'_mismatches']=int((a!=b).sum())
            rows[key+'_n']=a.size
            if key=='score':
                rows['max_abs_difference']=np.abs(a-b).max()
        return dict(model=model,check=name,**rows)
    ci = CELLS.index
    yield compare('PQ_keepQ',lambda y:y[ci('PQ_keepQ')],lambda y:y[ci('PQ')])
    yield compare('PQ_restoreQ',lambda y:y[ci('PQ_restoreQ')],lambda y:y[ci('PQ'),:,:1])
    for order in CORE:
        for op in ('keepQ','restoreQ'):
            yield compare(order+'_'+op+'_original',lambda y:y[ci(order+'_'+op),:,0],lambda y:y[ci(order),:,0])


def analyze(model,z):
    macros = groups(z['n'])
    boot = Bootstrap(z['n'])
    reports = {k:[] for k in ('matrix','edges','donor','unpatched','overview')}
    paired = {}
    for rec,sl in [('M',slice(3)),('F',slice(3,6))]:
        intact = {}
        base = dict(model=model,block=BLOCKS[model][0],receiver=rec)
        for layout in (LAYOUTS if rec=='M' else CORE):
            rows = intact[layout] = unpatched(z,sl,layout)
            for group,mask in macros.items():
                meta = dict(**base,layout=layout,group=group)
                reports['donor'].extend(per_edge(meta,rows,mask))
                for i,q in enumerate(ROLES):
                    for j,arm in enumerate(ARMS8):
                        wins = z['base_token'][LAYOUTS.index(layout),sl,j][i,mask]
                        ok = wins==z['bare'][z['a'][mask]]
                        reports['unpatched'].append(dict(**meta,query=q,arm=arm,**sizes(mask),
                            correct=int(ok.sum()),outside_digits=int((~np.isin(wins,z['bare'])).sum()),
                            accuracy_pct=100.*ok.mean()))
        for edit,labels in LABELS.items():
            # Core clean is common to both orders and all queries. Never
            # define it from any transplanted prediction.
            common = ['A']+[k+'_'+col for k in labels for col in 'two']+list(SIX)
            ix = [ARMS8.index(k) for k in common]
            clean = (z['base_token'][:2,sl][:,:,ix]==z['bare'][z['a']]).all((0,1,2))
            for cell in (CELLS if rec=='M' else CORE):
                ev = events(z,sl,cell,edit)
                cts = contrasts(ev)
                paired[rec,edit,cell] = cts
                selections = [('all',g,m) for g,m in macros.items()]
                if cell in CORE and clean.any():
                    selections.append(('core_clean','pooled',clean))
                for sample,group,mask in selections:
                    meta = dict(**base,cell=cell,edit=edit,group=group,sample=sample)
                    dl,rl = layouts(cell)
                    info = dict(**meta,donor_layout=dl,recipient_layout=rl,
                                actual_block=base['block']+int(cell.endswith('_next')))
                    reports['edges'].extend(per_edge(info,ev,mask,edit))
                    # Diagonal predictions average over two edges specific to
                    # each query. Intact donor means include all six edges,
                    # each of the six donors appearing exactly twice.
                    if group=='pooled':
                        for i,q in enumerate(ROLES):
                            hits = slice(2*i,2*i+2)
                            overview = dict(**info,query=q,**sizes(mask),
                                            n_per_coordinate=int(mask.sum())*4*len(labels))
                            for k in ('target_pct','opposite_pct','off_pct','old_hit_pct','X_pp',
                                      'T_pp','X_d','X_a','X_logit','coherent14_pct','base_receiver_pct',
                                      'base_edited_pct','base_new_pct'):
                                if k in ev:
                                    overview[k] = ev[k][i,hits][:,mask].mean()
                            for k,v in intact[dl].items():
                                overview['donor_'+k] = v[i][:,mask].mean()
                            reports['overview'].append(overview)
                    summary = dict(**info,**sizes(mask),n_per_coordinate=int(mask.sum())*4*len(labels))
                    summary.update({k:v[mask].mean() for k,v in cts.items()})
                    for q in ROLES:
                        estimates = {k:summary['D'+q+k+'_pp'] for k in ROLES}
                        summary['max_'+q] = ''.join(k for k,x in estimates.items() if x==max(estimates.values()))
                    summary['all_rows_strict'] = int(all(summary['max_'+q]==q for q in ROLES))
                    reports['matrix'].append(summary)
                    if cell in CORE and group=='pooled' and sample=='all':
                        ci = cts
                    elif group=='pooled' or cell in CORE:
                        ci = {k:v for k,v in cts.items() if k in ('K_pp','K_logit','diag_off_pp','K_T_pp',
                               'Cm_pp','Cz_pp','Cx_pp','xx_xm_pp','xx_xz_pp','mm_mx_pp','zz_zx_pp','mm_mz_pp','zz_zm_pp')}
                    else:
                        continue
                    boot.add(meta,ci,mask)
    # Paired comparisons use exactly the same logical observations and draw
    # weights in each arm, including comparisons between receiver variants.
    changes = [('M','QP','M','PQ'),('F','QP','F','PQ')]
    changes += [('M',c,'F',c) for c in CORE]
    changes += [('M',a,'M',b) for a,b in [('sQP','QP'),('sPQ','PQ'),('FQP','PQF'),
                ('QPF','FQP'),('PQF','FPQ'),('PQtoQP','QP'),('QPtoPQ','PQ')]]
    changes += [('M',c,'M',c.split('_')[0]) for c in CELLS if '_' in c]
    for edit in LABELS:
        for r,a,s,b in changes:
            side = r if r==s else r+'-'+s
            name = a+'-'+b if r==s else r+'_'+a+'-'+s+'_'+b
            meta = dict(model=model,block=BLOCKS[model][0],receiver=side,
                        cell=name,edit=edit,group='pooled',sample='all')
            vals = {k:paired[r,edit,a][k]-paired[s,edit,b][k] for k in
                    ('K_pp','K_logit','K_T_pp','diag_off_pp','Cx_pp','Cm_pp','Cz_pp')}
            boot.add(meta,vals,macros['pooled'])
    reports['effects'] = boot.rows
    reports['primary'] = [x for x in boot.rows if x['adjusted_family']]
    assert len(reports['primary'])==4
    reports['equality'] = list(verify(z,model))
    return reports


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    cli = argparse.ArgumentParser(description='Matched six-donor query rotations')
    cli.add_argument('models',nargs='*')
    cli.add_argument('--root',type=Path,default=HERE/'results')
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    models = args.models or list(BLOCKS)
    if not set(models)<=set(BLOCKS) or len(set(models))!=len(models):
        cli.error('Use q27 q4 l8 at most once each')
    out = args.out or args.root
    out.mkdir(parents=True,exist_ok=True)
    reports,ref = {},{}
    for model in models:
        z = read_shards(args.root,model)
        for k in AUX:
            assert np.array_equal(ref.setdefault(k,z[k]),z[k]),(model,k)
        n = z['n']
        tables = analyze(model,z)
        for name,rows in tables.items():
            reports.setdefault(name,[]).extend(rows)
        for p in tables['primary']:
            print(f"{model} {p['receiver']} {p['cell']} K {p['mean']:.3f} pp "
                  f"[{p['lo_bonf']:.3f}, {p['hi_bonf']:.3f}] adjusted",flush=True)
        del z
    reports['bootstrap'] = [dict(generator='PCG64',seed=SEED,draws=DRAWS,
        groups_per_seed=n//8,programs_per_group=8,programs_per_seed=n,programs=n*3,
        units=n*9,alphabets=' '.join(ip.FAM),source_seeds=' '.join(map(str,ip.ENTROPY)),
        models=' '.join(models),comparisons_M=6,comparisons_F=6)]
    for name,rows in reports.items():
        path = out/(name+'8.csv')
        save(path,rows)
        print(path.name,len(rows),'rows',flush=True)


if __name__=='__main__':
    main()
