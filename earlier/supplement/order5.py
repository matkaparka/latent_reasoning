"""Exploratory fixed-depth order contrasts after the phase-five experiment.

Usage: python -B order5.py [q4 l8 q27] [--root results]
The input root contains patch/ or the archive is provided in tied/data. The command writes order5.csv for the
requested checkpoints, replacing any previous version. Omit model names
to process all checkpoints. No model, tokenizer or other script is needed.

PQ shows the package table then the exit table. QP exchanges those two
sections on BOTH sides of the intervention. All other prompt pieces and
the block stay fixed. Only full-vocabulary winners for the two new labels
are used. The duplicate condition and other depths do not enter this test.

One unit is a program rendered in one room alphabet. The same two signed
donors and same two novel replacements give four target, four opposite and
four off-address tests within each unit. The individual-event rates have
n=units times the number of component tests. For signed contrasts the
counts are signed numerators (e.g. target minus opposite for X_pp).
The pq and qp columns are percentages, or percentage points for signed
contrasts. For binary unit-level events n=units and the fields both, gain
and loss count units passing in both orders, only QP and only PQ.

base_A, base_donor and base_edited measure unpatched accuracy for the
original recipient, both donors and six edited recipients. base_all requires
all of them in the same layout. common_clean keeps only the units passing
base_all in BOTH layouts for that donor pair. Donors P and Q use their own
changed answers. A and intact share one original donor across orientations.
Their X_pp is identically zero under the symmetric scoring scheme.

old_hit requires the hybrid room answer in a single orientation. both_old
requires it in both. all_four_target requires both d1 and d2 hits for each
orientation at its matching row, without requiring an old hit. Analogous
controls require all four hits at the opposite or the unrelated row. Adding
both_old gives strict_four. coherent also requires all four unrelated edits
to retain the designated old room answer. coherent_both additionally requires
all four opposite edits to retain that answer. The latter two joint events
therefore use 10 or 14 predictions per unit. No condition on patched answers
is used for selecting units in the reported denominators.

Paired 95% percentile intervals only. Resample the 32 groups of eight
programs within each batch with 10,000 common multinomial draws. Every
program keeps its alphabets, orientations, edits, model and layout together.
Each draw recomputes the common-clean denominators. The order comparison
is post hoc, with no Bonferroni or other simultaneous-coverage claim.
"""
import argparse
import csv
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np

DEPTH = {'q27':51,'q4':24,'l8':16}
FAM = ('num','cn','gr')
PAIRS = {'cycle':('plus','minus'), 'tie':('tiePlus','tieMinus'),
         'unrelated':('plusO','minusO'), 'tieO':('tiePlusO','tieMinusO'),
         'P':('plusP','minusP'),'Q':('plusQ','minusQ'),'A':('A','A'),'intact':('A','A')}
N = 256


def read(path, model):
    with np.load(path,allow_pickle=False) as archive:
        z = {k:archive[k] for k in ('bare','a','b','c','d1','d2','donors',
                                   'recipients','layers','base_token','Y_token')}
    donors = tuple(z['donors'])
    recips = tuple(z['recipients'])
    prompts = donors + recips[1:]
    assert recips[0]=='A' and donors[0]=='A'
    assert len(set(prompts))==22 and len(donors)==13
    assert z['Y_token'].shape==(3,10,13,N)
    assert z['base_token'].shape==(2,22,N)
    assert tuple(z['layers'][[0,2]])==(DEPTH[model],)*2
    bare=z['bare']
    assert len(set(bare))==10
    a,b,c,d1,d2 = [bare[z[k]] for k in ('a','b','c','d1','d2')]
    assert (np.diff(np.sort([a,b,c,d1,d2],axis=0),axis=0)>0).all()
    answers = np.stack([b,c])
    replacements = np.stack([d1,d2])
    bs = z['base_token']
    ys = z['Y_token'][[0,2]]
    assert np.array_equal(ys[:,0,0],bs[:,0])
    original = bs[:,0] == a
    fresh = [f'{k}_{row}' for k in ('d1','d2') for row in ('t','w','o')]
    edited = bs[:,[prompts.index(k) for k in fresh]] == a
    out = {}
    for name, pair in PAIRS.items():
        base = bs[:,[prompts.index(k) for k in pair]]
        expected = {'P':answers,'Q':answers[::-1]}.get(name,a)
        donor_ok = base==expected
        clean = original & donor_ok.all(1) & edited.all(1)
        def response(sign,key):
            if name=='intact':
                return bs[:,prompts.index(key)]
            return ys[:,recips.index(key),donors.index(pair[sign])]
        old = np.stack([response(s,'A') for s in (0,1)],axis=1)
        old_ok = old==answers
        def by_role(which):
            # Capture [order, orientation, new label, program] without
            # reshaping across the repeated measurements of a program.
            return np.stack([np.stack([response(s,d+'_'+row) for d in ('d1','d2')],axis=1)
                             for s,row in enumerate(which)],axis=1)
        target = by_role('tw')
        opposite = by_role('wt')
        off = by_role('oo')
        hits = target==replacements
        opp = opposite==replacements
        other = off==replacements
        old_both = old_ok.all(1)
        four = hits.all((1,2))
        opp_four = opp.all((1,2))
        off_four = other.all((1,2))
        off_stable = (off==answers[:,None]).all((1,2))
        opp_stable = (opposite==answers[:,None]).all((1,2))
        strict = old_both & four
        coherent = strict & off_stable
        tight = coherent & opp_stable
        assert not (tight & (opp.any((1,2))|other.any((1,2)))).any()
        if name in ('A','intact'):
            assert np.array_equal(hits.sum((1,2)),opp.sum((1,2)))
            assert not old_both.any()
        diff = lambda x,y:x.astype(np.int16)-y
        # Signed and unsigned event numerators. The remaining dimensions
        # between order and program count component events within a unit.
        events = dict(base_A=original,base_donor=donor_ok,base_edited=edited,base_all=clean,
                      old_hit=old_ok,both_old=old_both,old_answer=old==a,
                      target=hits,opposite=opp,off=other,
                      X_pp=diff(hits,opp),marginal_pp=diff(hits,other),
                      follow_target=hits & old_ok[:,:,None],
                      primary_pp=diff(hits,other)*old_ok[:,:,None],
                      aligned_pp=diff(hits,opp)*old_ok[:,:,None],
                      all_four_target=four,all_four_opposite=opp_four,all_four_off=off_four,
                      four_X_pp=diff(four,opp_four),four_off_pp=diff(four,off_four),
                      strict_four=strict,coherent=coherent,coherent_both=tight)
        for key,event in events.items():
            values=event.reshape(2,-1,N)
            out[name,key,values.shape[1]]=values.sum(axis=1,dtype=np.int16)
    return out


def panels(root,model):
    records=[read(root/'patch'/f'{model}_{s}_{f}.npz',model) for s in range(3) for f in FAM]
    return {key:np.stack([r[key] for r in records]).reshape(3,3,2,32,8)
            for key in records[0]}


def statistics(root,model):
    data=panels(root,model)
    rng=np.random.default_rng(20270105)
    weights=np.hstack([rng.multinomial(32,np.full(32,1/32),size=10000)
                       for _ in range(3)]).astype(float)
    rows=[]
    for donor in PAIRS:
        common=data[donor,'base_all',1].all(2)
        for family in ('pooled',*FAM):
            available = np.ones(common.shape,dtype=bool)
            if family!='pooled':
                available[:,np.arange(3)!=FAM.index(family)]=False
            for sample,mask in [('all',available),('common_clean',available & common)]:
                units=int(mask.sum())
                if not units:
                    continue
                # One denominator per draw shared by the two layouts.
                den=mask.sum((1,3)).ravel()
                denom=weights@den
                keep=denom>0
                samples=denom[keep]
                pieces=[]
                meta=[]
                for (who,measure,multiplicity),values in data.items():
                    if donor!=who:
                        continue
                    z=values*mask[:,:,None]
                    by_group=z.sum((1,4)).transpose(1,0,2).reshape(2,96)
                    pieces.append(by_group*100/multiplicity)
                    pq,qp=map(int,by_group.sum(1))
                    j=(multiplicity==1 and not measure.endswith('_pp'))
                    both=gain=loss=''
                    if j:
                        both=int(z.all(2).sum())
                        gain=qp-both
                        loss=pq-both
                        assert both+gain+loss<=units and min(gain,loss)>=0
                    meta.append(dict(model=model,block=DEPTH[model],donor=donor,family=family,
                                     sample=sample,measure=measure,units=units,n=units*multiplicity,
                                     pq_count=pq,qp_count=qp,both=both,gain=gain,loss=loss,
                                     draws=len(samples)))
                pieces=np.array(pieces)
                center=pieces.sum(2)/units
                boot=(pieces.reshape(-1,96)@weights.T)[:,keep]/samples
                boot=boot.reshape(len(meta),2,-1)
                diff=boot[:,1]-boot[:,0]
                bounds=np.quantile(np.concatenate([boot,diff[:,None]],axis=1),[.025,.975],axis=-1)
                for i,row in enumerate(meta):
                    pq,qp=center[i]
                    row.update(pq=pq,pq_lo=bounds[0,i,0],pq_hi=bounds[1,i,0],
                               qp=qp,qp_lo=bounds[0,i,1],qp_hi=bounds[1,i,1],
                               delta_pp=qp-pq,delta_lo=bounds[0,i,2],delta_hi=bounds[1,i,2])
                    assert np.isclose(row['delta_pp'],100*(row['qp_count']-row['pq_count'])/row['n'])
                    rows.append(row)
    return rows


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description='Paired order effects and four-hit checks')
    parser.add_argument('models',nargs='*',metavar='model')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'tied'/'results')
    args=parser.parse_args()
    models=args.models or list(DEPTH)
    if not set(models)<=set(DEPTH) or len(set(models))!=len(models):
        parser.error('Use q27 q4 l8, at most once each')
    rows=[]
    for model in models:
        panel=statistics(args.root if (args.root/'patch').is_dir() else args.root.parent/'data',model)
        for x in panel:
            if (x['family']=='pooled' and x['donor'] in ('cycle','tie') and
                    x['measure'] in ('X_pp','all_four_target','coherent','coherent_both')):
                print(f"{model} {x['donor']} {x['sample']} {x['measure']} n={x['n']} "
                      f"PQ {x['pq_count']} ({x['pq']:.3f}), QP {x['qp_count']} ({x['qp']:.3f}), "
                      f"QP-PQ {x['delta_pp']:.3f} [{x['delta_lo']:.3f}, {x['delta_hi']:.3f}] pp")
        rows.extend(panel)
    dst=args.root/'order5.csv'
    tmp=dst.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dst)


if __name__=='__main__':
    main()
