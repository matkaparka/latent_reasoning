"""Post hoc paired modal bound at the fixed sites, using only NumPy.
Run python -B paired_bounds.py [q4 l8 q27] [--root tied/results]. The command
replaces paired_bounds.csv for the requested models (default all three).

A pair holds the exact edited recipient fixed (one of t,w overwritten by
d1 or d2). Compare the two donor orientations, calling the one matched to
the edited row first. Favors means only the matching donor elicits the
replacement. Opposes means only the other does. Other flips include all
different winners when neither is the replacement, including illegal tokens.
For M pairs, X=(favors-opposes)/M. A deterministic output constant within
each pair must miss each disagreement at least once among the 2M outputs.
A modal prediction attains disagreement/(2M), which is at least |X|/2.

Only tie and tieO share both the donor rule AND the entire composed function
within a pair. For them the bound applies even given these and the complete
edited recipient. This is error predicting observed patched winners, not a
bound on task accuracy or the fraction of times an algorithm is used. In
cycle the two rules differ. There the number concerns pair-constant predictions
and does not bound predictors that see the donor rule.

All-14 success means both old room hits, all four new target hits and all
eight off and opposite edits retaining the corresponding old room answer.
The last measure requires this separately in all three alphabets of the
same program. Intervals are exploratory pointwise 95% percentiles.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

DEPTH = dict(q4=24, l8=16, q27=51)
PAIRS = {'cycle':('plus','minus'), 'tie':('tiePlus','tieMinus'),
         'tieO':('tiePlusO','tieMinusO')}
FAM = ('num','cn','gr')

def visible_keys(z, fam):
    # In the tied conditions t,w are exactly the unordered pair of row
    # addresses sharing one donor exit. The removed digit is the unique
    # element of range(Q_donor) minus range(Q_edited). The unrelated row
    # displaced in the donor is outside t,w and both new digits are fresh.
    # Every key below is recoverable without seeing the donor first table.
    for r,a,t,w,b,c,d1,d2,book in zip(*(z[k] for k in 'r a t w b c d1 d2 book'.split())):
        support=set(book[:8])
        assert len(support)==8 and {a,b,c}<=support and set(book[8:])=={d1,d2}
        for d in (d1,d2):
            for removed,u,v in [(b,d,c),(c,b,d)]:
                yield (fam,r,a,removed,tuple(sorted(((t,u),(w,v)))),
                       tuple(sorted((support-{removed})|{d})))

def shard(z, site, donors):
    # Return per-program counts, reusing the same two orientations for both
    # novel digits and both edited rows. Compare raw, full-vocabulary IDs.
    y=z['Y_token'][site]
    rows,cols=list(z['recipients']),list(z['donors'])
    bare=z['bare']
    result=np.zeros((256,5),dtype=np.int64)
    coherent=np.ones(256,dtype=bool)
    for label,loc,alt,first,second in [('b','t','w',*donors),('c','w','t',*donors[::-1])]:
        old=bare[z[label]]
        i,j=cols.index(first),cols.index(second)
        coherent &= y[rows.index('A'),i]==old
        for name in ('d1','d2'):
            k=rows.index(name+'_'+loc)
            u,v=y[k,i],y[k,j]
            d=bare[z[name]]
            h,g=u==d,v==d
            result+=np.stack([h,g,h & ~g,g & ~h,u!=v],axis=1)
            coherent &= h & (y[rows.index(name+'_'+alt),i]==old) & (y[rows.index(name+'_o'),i]==old)
    return np.column_stack((result,coherent))

def estimate(model,layout,donor,pieces,weights):
    grid=np.stack(pieces).reshape(3,3,32,8,6)  # seed, glyph, group, program, counts
    totals=grid.sum(axis=(1,3)).reshape(96,6)
    joint=grid[...,5].all(axis=1).sum(axis=-1).ravel()
    q=np.vstack([np.ones(96,dtype=np.int64),weights]) @ np.column_stack((totals,joint))
    target,opposite,favors,opposes,flips,coherent,all3=q.T
    n=768*3*4
    assert np.array_equal(target-opposite,favors-opposes)
    assert np.all((favors+opposes<=flips) & (flips<=n))
    assert np.all(3*all3<=coherent)
    x=(target-opposite)*(100/n)
    bound=flips*(100/(2*n))
    assert np.all(bound>=abs(x)/2-1e-12)
    row=dict(model=model,block=DEPTH[model],layout=layout,donor=donor,
             shared_rule=int(donor!='cycle'),pairs=n,outputs=2*n,target=target[0],
             opposite=opposite[0],favors=favors[0],opposes=opposes[0],
             other_flips=flips[0]-favors[0]-opposes[0],disagree=flips[0],
             units=2304,coherent_both=coherent[0],programs=768,all3_coherent=all3[0])
    for key,v in [('X_pp',x),('pair_min_error_pct',bound),('coherent_pct',coherent*100/2304),
                  ('all3_pct',all3*100/768)]:
        row[key]=v[0]
        row[key+'_lo'],row[key+'_hi']=np.quantile(v[1:],[.025,.975])
    return row

def run(root,model,weights):
    panels={(label,donor):[] for label in ('PQ','QP') for donor in PAIRS}
    keys=set()
    for seed in range(3):
        for fam in FAM:
            with np.load(root/'patch'/f'{model}_{seed}_{fam}.npz',allow_pickle=False) as f:
                z={k:f[k] for k in ('a b c d1 d2 book r t w bare donors recipients layers Y_token').split()}
            assert tuple(z['layers'][[0,2]])==(DEPTH[model],)*2
            assert z['Y_token'].shape==(3,10,13,256)
            keys.update(visible_keys(z,fam))
            for layout,site in [('PQ',0),('QP',2)]:
                for name,donors in PAIRS.items():
                    panels[layout,name].append(shard(z,site,donors))
    # No additional equality constraints across pairs in either tied panel.
    # Each distinct observable key admits its own deterministic modal answer.
    assert len(keys)==9216, 'observable key collision; exact attainability needs a new check'
    return [estimate(model,*k,v,weights) for k,v in panels.items()]

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='*')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'tied'/'results')
    args=p.parse_args()
    models=args.models or list(DEPTH)
    if set(models)-set(DEPTH) or len(set(models))!=len(models):
        p.error('Expected q4 l8 q27, at most once each')
    rng=np.random.default_rng(20270105)
    weights=np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000) for _ in range(3)])
    rows=[r for model in models for r in run(args.root if (args.root/'patch').is_dir() else args.root.parent/'data',model,weights)]
    path=args.root/'paired_bounds.csv'
    with path.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    for r in rows:
        print('{model} {layout} {donor} X={X_pp:.3f} pp, disagreements {disagree}/{pairs}, '
              'pair minimum {pair_min_error_pct:.3f}% [{pair_min_error_pct_lo:.3f}, '
              '{pair_min_error_pct_hi:.3f}], all three {all3_coherent}/768'.format(**r))
