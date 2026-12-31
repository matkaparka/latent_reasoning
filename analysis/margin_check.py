"""Post-hoc answer-margin sensitivity on the independent 144-program bank.

Requires Python 3.12 and NumPy. Run after reconstructing the phase 8 archives
with combine8.py. Supply --root PATH_TO_PHASE8/results to use another location.
No inference, model access, or network connection needed. Run with --check
to compare with the distributed CSV and typeset section without writing files.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = {'q27': 'Qwen 27B', 'q4': 'Qwen 4B', 'l8': 'Llama 8B'}
ORDERS = ('QP', 'PQ')
SIX = ('ttw','twt','wtt','tww','wtw','wwt')
TWO = ('tiePlus','tieMinus')
QUERIES = 'xmz'
LEVELS = ('all', 'correct', '0.5', '1', '2')
PANELS = ('pair', 'six_x', 'six_all')
MIN_PROGRAMS, MIN_RENDERINGS = 20, 30

def neighbors():
    for j in range(3):
        for i,A in enumerate(SIX):
            if A[j] == 't':
                B = A[:j] + 'w' + A[j+1:]
                if B in SIX:
                    yield j,i,SIX.index(B)

EDGES = tuple(neighbors())
assert [j for j,a,b in EDGES] == [0,0,1,1,2,2]

def ids(names, subset):
    source = tuple(names)
    return [source.index(k) for k in subset]

def chunk(root, model, seed, fam, pair):
    dnames = TWO if pair else SIX
    file = f'{model}_{seed}_{fam}_0.npz'
    with np.load(root / ('work' if pair else 'rotate') / file, allow_pickle=False) as raw:
        assert tuple(raw['layouts'][:2]) == tuple(raw['cells'][:2]) == ('PQ','QP')
        ix = ids(raw['arms'],dnames)
        jx = ids(raw['donors'],dnames)
        logits = raw['base_score'][:2]
        labels = raw['base_token'][:2]
        Y = raw['Y_token'][:2]
        if pair:
            logits,labels,Y = [np.expand_dims(x,1) for x in (logits,labels,Y)]
        else:
            assert tuple(raw['variants']) == ('Mx','Mm','Mz','Fx','Fm','Fz')
            for a in (logits,labels):
                assert np.array_equal(a[:,:3,ix],a[:,3:,ix])
            logits,labels = logits[:,:3],labels[:,:3]
        logits = np.take(logits,ix,axis=2).astype('f8')
        labels = np.take(labels,ix,axis=2)
        Y = np.take(Y,jx,axis=3)
        assert np.isfinite(logits).all() and (Y>=0).all()
        bare,a = raw['bare'],raw['a']
        n = len(a)
        assert n==48 and bare.shape==(10,) and len(np.unique(bare))==10
        truth = bare[a]
        correct = labels==truth
        alt = logits.copy()
        z = np.arange(n)
        alt[...,z,a] = -np.inf
        margin = logits[...,z,a]-alt.max(-1)
        ep = np.exp(logits-logits.max(-1,keepdims=True))
        prob = ep/ep.sum(-1,keepdims=True)
        # For each donor, average the t-minus-w insertion rate over the two
        # novel digits. Subtract donors within an oriented edge below.
        signed = np.zeros((2,Y.shape[1],len(dnames),n))
        for code in ('d1','d2'):
            i,j = ids(raw['recipients'],(code+'_t',code+'_w'))
            digit = bare[raw[code]]
            assert (truth!=digit).all()
            signed += 50.*(Y[:,:,i]==digit)-50.*(Y[:,:,j]==digit)
    left,right = zip(*([(0,1)] if pair else [(a,b) for _,a,b in EDGES]))
    tv = .5*np.abs(prob[:,:,left]-prob[:,:,right]).sum(-1)
    gap = np.abs(margin[:,:,left]-margin[:,:,right])
    same = labels[:,:,left]==labels[:,:,right]
    both = correct[:,:,left]&correct[:,:,right]
    # All returned arrays have the rendering as final axis.
    result = dict(tv=100*tv, gap=gap, correct=correct, same=same, both=both,
                  spread=np.ptp(margin,axis=2))
    delta = (signed[:,:,left]-signed[:,:,right])/2
    if pair:
        result['X'] = delta[:,0,0]
    else:
        D = delta.reshape(2,2,3,3,2,n).mean(4)
        for r,rx in enumerate('MF'):
            U = D[:,r]
            for i,j in product(range(3),repeat=2):
                result[f'{rx}_D{QUERIES[i]}{QUERIES[j]}'] = U[:,i,j]
            result[f'{rx}_C'] = U[:,0,0]-(U[:,0,1]+U[:,0,2])/2
            result[f'{rx}_K'] = (U[:,1,1]-U[:,1,2]+U[:,2,2]-U[:,2,1])/2
    return result

def load(root,model,pair):
    shards = [chunk(root,model,seed,f,pair) for seed in range(3) for f in ('num','cn','gr')]
    return {k:np.concatenate([shard[k] for shard in shards],axis=-1) for k in shards[0]}

def aggregate(data,model,order,panel):
    q = 3 if panel=='six_all' else 1
    k = ('PQ','QP').index(order)
    b = {v:a[k,:q] for v,a in data.items() if a.ndim>=3}
    good = b['correct'].all(axis=(0,1))
    width = b['spread'].max(axis=0)
    assert good.shape==width.shape==(432,)
    for cut in LEVELS:
        mask = np.ones_like(good) if cut=='all' else good.copy()
        if cut not in ('all','correct'):
            mask &= (width<=float(cut))
        units = int(mask.sum())
        programs = mask.reshape(3,3,48).any(1)
        eligible = (units>=MIN_RENDERINGS and programs.sum()>=MIN_PROGRAMS)
        row = dict(model=model,order=order,panel=panel,selection=cut,
                   n=units,programs=int(programs.sum()),groups=int(programs.reshape(-1,8).any(1).sum()),
                   enough=int(eligible))
        if eligible:
            def avg(v):
                return float(v[...,mask].mean())
            row.update(all_correct_pct=100*avg(good),pair_correct_pct=100*avg(b['both']),
                       same_winner_pct=100*avg(b['same']),tv_pct=avg(b['tv']),
                       abs_margin_gap=avg(b['gap']),mean_max_spread=avg(width))
            for v,a in data.items():
                if a.ndim != 2: continue
                if panel=='six_x' and (v.endswith('_K') or v[2:5] in ('Dmm','Dmx','Dmz','Dzz','Dzx','Dzm')):continue
                row[v+'_pp'] = avg(a[k])
        yield row

def archive(root,name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def original_checks(root,rows):
    def subset(name):
        return [r for r in archive(root,name) if r.get('sample')=='all' and r['edit']=='novel' and
                r.get('group',r.get('family'))=='pooled' and r['cell'] in ORDERS]
    pair = {(r['model'],r['cell']):r for r in subset('cells7.csv') if r['donor']=='tie'}
    rot = {(r['model'],r['cell'],r['receiver']):r for r in subset('matrix8.csv')}
    overview = subset('overview8.csv')
    count=0
    for m,c in product(MODELS,ORDERS):
        def same(a,b):
            nonlocal count
            assert abs(a-float(b))<1.e-9,(m,c,a,b)
            count+=1
        a = rows[m,c,'pair','all']
        same(a['X_pp'],pair[m,c]['X_pp'])
        for p in ('six_all','six_x'):
            r=rows[m,c,p,'all']
            for rx in 'MF':
                item=rot[m,c,rx]
                for v in ('C','K','Dxx','Dxm','Dxz','Dmx','Dmm','Dmz','Dzx','Dzm','Dzz'):
                    name=rx+'_'+v+'_pp'
                    if name in r:same(r[name],item[('Cx' if v=='C' else v)+'_pp'])
                ref=[x for x in overview if (x['model'],x['cell'],x['receiver'])==(m,c,rx)
                     and (p=='six_all' or x['query']=='x')]
                assert len(ref)==(3 if p=='six_all' else 1)
                for v,col in (('tv_pct','tv_pct'),('abs_margin_gap','abs_margin_gap'),
                              ('same_winner_pct','equal_winner_pct'),('pair_correct_pct','both_correct_pct')):
                    same(r[v],np.mean([float(x['donor_'+col]) for x in ref]))
    return count

def analyze(root):
    rows={}
    for m in MODELS:
        for pair in (True,False):
            data=load(root,m,pair)
            for c in ORDERS:
                for p in (PANELS[:1] if pair else PANELS[1:]):
                    for row in aggregate(data,m,c,p):
                        rows[m,c,p,row['selection']]=row
    assert len(rows)==90
    count=original_checks(root,rows)
    print('Unfiltered archive checks passed:',count)
    return rows


def tex(rows):
    raw = [r"""\FloatBarrier
\section{Sensitivity to the unpatched donor predictions}
\label{app:margin}

A shared answer vector constrains what the task requires. Donors that agree on every answer can still assign different scores to those answers. We examined this possibility in a post hoc analysis of the 144 fresh programs. Every program contributes three renderings, one per room alphabet. We retain the two unused replacement digits and both directions of every edge.

\lead{Predictions and margins.}
We score the predicted token over the full vocabulary. For each donor, let $\ell_d$ be the logit of bare digit $d$ and $a$ the correct digit. Its answer margin is $\ell_a-\max_{d\ne a}\ell_d$, with the maximum restricted to the other nine digits. We normalize the ten digit logits by softmax and report $100$ times the total variation distance between the resulting conditional distributions. These distances leave the probability mass outside the ten digits unspecified.

\lead{Selection.}
For a given model, order and query, we require every donor in the comparison to predict $a$. We then bound the range of their answer margins by $\epsilon\in\{0.5,1,2\}$ logits. The shared-rule pair contributes two margins. The single-entry design contributes all six, so each edge and control uses exactly the same renderings. The selection uses only the unpatched donor predictions. We weight surviving renderings equally. To flag sparse subsets, we show counts alone below 30 renderings or 20 distinct programs. All filtered estimates are descriptive.

\begin{table}[!htbp]
\centering\small
\caption{Selection for query $x$ on the fresh programs. Agreement (\%), conditional digit TV (\%) and absolute margin gap (logits) are unfiltered pair means, averaged over the six edges in the lower panel. All gives the effect on 432 renderings. The last four columns give the count retained and effect in percentage points. Correct requires all donors to answer correctly. Each numerical threshold also bounds the margin range.}
\label{margin:x}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrrrrrr@{}}
\toprule
Model & Order & Agree & TV & Gap & All & Correct & $\epsilon=0.5$ & $1$ & $2$ \\
\midrule"""]
    def fmt(x):return f"{x:.2f}"
    def join(*pieces):
        raw.append(" & ".join(map(str,pieces))+r" \\")
    for panel,title,key in [('pair',r'Shared-rule pair, $X$','X_pp'),
                            ('six_x',r'Six donors, $C$ with the matched recipient','M_C_pp')]:
        raw.append(r'\multicolumn{10}{@{}l}{\textit{'+title+r'}}\\')
        for m,c in product(MODELS,ORDERS):
            def read(level):return rows[m,c,panel,level]
            obs=read('all')
            def detail(r):
                return str(r['n'])+(r'\,/\, '+fmt(r[key]) if r['enough'] else '')
            join(MODELS[m] if c==ORDERS[0] else '', '$'+c+'$',
                 *[fmt(obs[t]) for t in ('same_winner_pct','tv_pct','abs_margin_gap',key)],
                 *[detail(read(s)) for s in LEVELS[1:]])
        if panel=='pair':raw.append(r'\midrule')
    assert min(rows[m,'QP','pair','0.5']['X_pp'] for m in MODELS)>83
    assert min(rows[m,'QP','six_x','2']['M_C_pp'] for m in MODELS)>83
    assert min(rows[m,'QP','six_x','2']['n'] for m in MODELS)==68
    raw.append(r"""\bottomrule
\end{tabular*}
\end{table}
\FloatBarrier

With exits first, the shared-rule effect exceeds 83 percentage points at all three checkpoints even at the tightest tolerance (Table~\ref{margin:x}). Requiring six correct donors with comparable margins retains fewer observations. At two logits, each checkpoint retains at least 68 renderings for $x$, and each matched-recipient contrast exceeds 83 points.

\clearpage
\lead{Common support across queries.}
For rotation, each rendering must pass the same test separately for $x$, $m$ and $z$. Thus all 18 unpatched donor predictions must be correct, and the range among the six margins must meet the bound within each query. This produces one common subset for all nine entries of the effect matrix and both recipient designs. The test allows a change in the overall margin level across queries.

\begin{table}[!htbp]
\centering\small
\caption{Query rotation on common support. All retains the full set. Correct requires 18 correct donor predictions. Each numerical filter also caps the within-query range in logits. Counts distinguish renderings ($n$) from underlying programs. TV (\%) and absolute margin gap (logits) average over six edges and three queries on the retained set. The last columns give $K$ in percentage points with matched (M) and fixed (F) recipient tables. Blank estimates indicate sparse support.}
\label{margin:rotation}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lclrrrrrr@{}}
\toprule
Model & Order & Filter & $n$ & Programs & TV & Gap & $K$ (M) & $K$ (F) \\
\midrule""")
    for i,(m,c) in enumerate(product(MODELS,ORDERS)):
        if i: raw.append(r'\midrule')
        for level in LEVELS:
            row=rows[m,c,'six_all',level]
            metrics=('tv_pct','abs_margin_gap','M_K_pp','F_K_pp')
            join(MODELS[m] if level=='all' else '','$'+c+'$' if level=='all' else '',
                 level.title() if level in ('all','correct') else r'$\epsilon='+level+'$',
                 row['n'],row['programs'],
                 *[fmt(row[t]) if row['enough'] else '' for t in metrics])
    first=[rows[m,'QP','six_all','2'] for m in ('q27','l8')]
    corr=rows['q4','QP','six_all','correct']
    sparse=rows['q4','QP','six_all','2']
    assert not sparse['enough']
    raw.append(r"""\bottomrule
\end{tabular*}
\end{table}
\FloatBarrier

At two logits with exits first, %s Qwen 27B and %s Llama 8B renderings remain (Table~\ref{margin:rotation}). Their fixed-recipient effects are %s and %s points, respectively. For Qwen 4B, requiring correct donor predictions leaves %s renderings with an effect of %s points. Adding the two-logit bound leaves only %s. The stricter rotation comparison therefore lacks support at this checkpoint. The subsets also differ across orders. Conditioning on the winner and a digit margin leaves other output differences and internal answer-related features unconstrained.
"""%(first[0]['n'],first[1]['n'],fmt(first[0]['F_K_pp']),fmt(first[1]['F_K_pp']),corr['n'],
     fmt(corr['F_K_pp']),sparse['n']))
    return '\n'.join(raw)

def save_or_compare(path,text,check):
    if check:
        assert text==path.read_text(encoding='utf-8'),path
    else:
        path.write_text(text,encoding='utf-8',newline='\n')
    print('Checked' if check else 'Wrote',path.name)

def main():
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    import io
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parent.parent/'phase8'/'results')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    rows=analyze(args.root)
    stream=io.StringIO(newline='')
    keys=list(dict.fromkeys(k for r in rows.values() for k in r))
    writer=csv.DictWriter(stream,fieldnames=keys,lineterminator='\n')
    writer.writeheader()
    for row in rows.values():
        writer.writerow({k:(f'{v:.9f}' if isinstance(v,float) else v) for k,v in row.items()})
    if not args.check:args.out.mkdir(parents=True,exist_ok=True)
    save_or_compare(args.out/'margin_check.csv',stream.getvalue(),args.check)
    save_or_compare(args.out/'margin-supp.tex',tex(rows),args.check)

if __name__=='__main__':main()
