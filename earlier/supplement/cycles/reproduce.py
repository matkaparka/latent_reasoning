"""Reproduce the four-block cycle and suffix experiments on CPU from saved scores."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for setting in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[setting]='1'
import numpy as np
import analyse
import paired
import inputs_phase as ip

ROOT=Path(__file__).resolve().parent


def check(ok, description):
    if not ok:
        raise ValueError(description)


def files():
    for rel,digest in json.loads((ROOT/'manifest.json').read_text(encoding='utf8')).items():
        p=ROOT/rel
        check(ROOT in p.resolve().parents and p.is_file(), rel)
        check(hashlib.sha256(p.read_bytes()).hexdigest()==digest, 'Digest mismatch for '+rel)


def match_programs():
    """Link these trials to the shared program file when the sibling package is present."""
    shared=ROOT.parent/'paired'
    if not shared.is_dir():
        print('Standalone audit. No sibling program archive found.')
        return
    with np.load(shared/'programs.npz') as programs, np.load(shared/'q27.npz') as q:
        check(tuple(programs['seeds'])==ip.ENTROPY,'different seed identifiers')
        for seed in ip.SEEDS:
            data=ip.data(seed,8,'test')
            for key in ('P','Q','S','so','x','j','u'):
                check(np.array_equal(programs[key][seed],data[key]), 'program mismatch '+key)
            for idx,fam in enumerate(ip.FAM):
                with np.load(ROOT/'data'/'patch'/f'q27_{seed}_{fam}.npz') as z:
                    earlier=q['patch'][seed,idx,49:53]
                    check(np.array_equal(z['A_patch_token'][:,0,:5], earlier),'shared winner mismatch')
                    check(np.array_equal(z['A_base_token'][[0,2]], q['clean'][seed,idx]),'shared donor mismatch')
    print('Matched all 768 programs and corresponding saved winners in the paired experiment.')


def check_csv(name):
    def read(d):
        with (ROOT/d/name).open(encoding='utf8',newline='') as f:
            return list(csv.reader(f))
    got,ref=read('results'),read('expected')
    check(len(got)==len(ref) and got[0]==ref[0], name+' shape or columns')
    for idx,(a,b) in enumerate(zip(got[1:],ref[1:]),2):
        check(len(a)==len(b),name+' row '+str(idx))
        for col,x,y in zip(ref[0],a,b):
            if x!=y:
                check(math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-8),
                      f'{name} line {idx} column {col}, got {x}, expected {y}')
    print('Recounted',len(got)-1,'rows of',name)


def independent_counts():
    """Compare direct orientation-pair response matrices to the vectorized estimates."""
    audit=json.loads((ROOT/'results/audit.json').read_text())
    check(audit['manifest_shards_verified']==audit['reference_shards']==9, 'incomplete overlap')
    check(audit['all_present_references_exact'] and audit['null_replays_exact']==18432,'replay drift')
    check(audit['preflight_ids_checked']==36864, 'missing input checks')
    totals=[sum(r[k] for f in audit['reference'].values() for r in f.values())
            for k in ('tokens','logits')]
    check(totals==[80640,645120],'unexpected number of overlap comparisons')
    groups=dict(pooled=audit['pooled'],**audit['by_family'])
    with (ROOT/'results/outcomes.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            if row['mode']!='token' or row['subset'] not in groups:
                continue
            group=groups[row['subset']]
            site=group['sites']['L'+row['layer']+'_'+row['scope']]
            n=group['renderings']
            check(int(row['renderings'])==n and int(row['cycle_trials'])==2*n,'denominator')
            def verify(col,count,denom):
                check(abs(float(row[col])*denom/100-count)<1e-7,'recount of '+col)
            for cond,prefix in [('plus_by_minus',''),('unrelated_plus_by_minus','ctrl_')]:
                table=np.array(site[cond])
                for i,k in enumerate(('original','room','rule','outside_three')):
                    verify(prefix+k,table[i,:].sum()+table[:,i].sum(),2*n)
                if not prefix:
                    verify('both_room',table[1,1],n)
                    verify('both_rule',table[2,2],n)
            for name,label in [('rewrite_change','rewrite_changes'),('rewrite','rewrite_b'),
                               ('swap','swap_b'),('swapO','swapO_b'),('other','other_b'),
                               ('edit','edit_new'),('CU_a','CU_a'),('CU_c','CU_c'),
                               ('C_a','C_a'),('P_only','P_only'),('Q_only','Q_only')]:
                verify(name,site['controls'][label],2*n if name.endswith('_only') else n)
            for name,count in group['intact_hits'].items():
                verify('base_'+name,count,n)
            check(abs(float(row['D'])-site['P_minus_Q_net_pp'])<1e-8,'direction contrast')
    print('Exact overlap for',totals[0],'winners and',totals[1],'candidate scores.')
    print('Verified all query-level controls and directional response matrices.')


def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        sys.exit('Use Python without optimization so all assertions run.')
    files()
    match_programs()
    analyse.main()
    paired.tab(analyse.read())
    independent_counts()
    for file in ('outcomes.csv','estimates.csv','paired.csv'):
        check_csv(file)
    print('Three-cycle and suffix checks passed.')


if __name__=='__main__':
    main()
