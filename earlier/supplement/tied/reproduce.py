"""Offline audit and paired recount of the unused-label and tied-rule tests."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parent
MODELS=('q27','q4','l8')
TABLES=[f'{stem}5_{m}.csv' for m in MODELS for stem in ('summary','sweep','ci')]


def check(condition,message):
    if not condition:
        raise ValueError(message)


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_files(fresh):
    paths=load(ROOT/'manifest.json')
    for name,signature in paths.items():
        p=(ROOT/name).resolve()
        check(ROOT in p.parents and p.is_file(),name)
        check(sha(p)==signature,'digest mismatch for '+name)
    original=load(ROOT/'data'/'complete.json')
    portable=load(ROOT/'portable'/'plan.json')['hashes']
    check(len(original['shards'])==27,'incomplete run record')
    for name,signature in original['shards'].items():
        check(paths['data/'+name]==signature,'original shard '+name)
    for name,signature in portable.items():
        if name=='precheck.py':
            check(paths['portable/precheck.py']==signature,name)
        else:
            check(paths[name]==signature==original['hashes'][name],name)
    print('Verified',len(paths),'archived files, including 27 prediction shards.',flush=True)
    if fresh:
        check(load(fresh/'complete.json')['hashes']==portable,'fresh run did not use the portable sources')
    return set(portable)-{'precheck.py'}


def compare(name,actual):
    def read(path):
        with path.open(encoding='utf8',newline='') as f:
            return list(csv.reader(f))
    ref=read(ROOT/'expected'/name)
    got=read(actual/name)
    check(len(got)==len(ref)>1 and got[0]==ref[0],name+' rows or columns')
    for i,(x,y) in enumerate(zip(got[1:],ref[1:]),2):
        check(len(x)==len(y)==len(ref[0]),f'{name} row length {i}')
        for col,u,v in zip(ref[0],x,y):
            if u!=v:
                check(math.isclose(float(u),float(v),rel_tol=0,abs_tol=1e-8),
                      f'{name} row {i} column {col} got {u}, expected {v}')
    return len(got)-1


def recount(fresh):
    checked=verify_files(fresh)
    import analysis5
    import audit5
    source=fresh or ROOT/'data'
    report=audit5.audit(source)
    check(report['complete'] and report['file_hashes_checked']==27,'incomplete audit')
    check(set(report['source_hashes_checked'])==checked,'archived source coverage')
    check(report['preflight_ids_checked']==304128,'input count')
    check(report['null_replays_exact']==207360,'identity replays')
    check(report['direct_validation_minibatches']==3 and report['full_hook_checks_reported']==2304,
          'forward-hook validation records')
    check(report['unique_new_pairs']==768 and report['prior_logical_pair_collisions']==0 and
          report['prior_rendered_pair_collisions']==0,'new cohort overlap')
    # The analysis writes tables to its input directory. Stage temporary links
    # (or copies) so the archived files stay read-only throughout the recount.
    output=(fresh or ROOT)/'results'
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as td:
        work=Path(td)
        (work/'patch').mkdir()
        for name in load(source/'complete.json')['shards']:
            try:
                os.link(source/name,work/name)
            except OSError:
                shutil.copyfile(source/name,work/name)
        for model in MODELS:
            analysis5.run(work,model)
        report['csv_comparison']=audit5.compare_rows(work,report['models'])
        if not fresh:
            total=sum(compare(name,work) for name in TABLES)
            print(f'Checked {total:,} analysis rows against the nine reference tables.')
        (work/'audit.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n',encoding='utf8')
        for name in TABLES+['audit.json']:
            (work/name).replace(output/name)
    print('Verified 304,128 input records and 207,360 identity replays.')
    print('Independent recount matched',report['csv_comparison']['entries'],'selected entries.')
    print('Results saved in',output)


if __name__=='__main__':
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise RuntimeError('Keep assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh',type=Path,help='Completed separate local inference directory')
    args=parser.parse_args()
    if args.fresh is not None:
        args.fresh=args.fresh.resolve()
        check(args.fresh!=ROOT and ROOT not in args.fresh.parents and args.fresh not in ROOT.parents,
              'Use a scratch directory separate from the supplement.')
    recount(args.fresh)
