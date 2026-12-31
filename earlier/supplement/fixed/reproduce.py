"""Reconstruct the fixed-donor and fresh-program results on CPU from saved outputs."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_inputs():
    files = json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))
    for name, ref in files.items():
        path = (ROOT/name).resolve()
        check(ROOT in path.parents and path.is_file(), name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == ref, 'digest mismatch for '+name)
    meta = json.loads((ROOT/'data/complete.json').read_text(encoding='utf8'))
    plan = json.loads((ROOT/'portable/plan.json').read_text(encoding='utf8'))
    check(len(meta['shards']) == 27, 'expected 27 data files')
    for name, ref in meta['shards'].items():
        check(files['data/'+name] == ref, name)
    for name, ref in plan['hashes'].items():
        if name == 'precheck.py':
            check(ref == files['portable/precheck.py'], name)
        else:
            check(ref == files[name] == meta['hashes'][name], name)
    print('Verified', len(files), 'archived files, including all 27 raw outputs.', flush=True)
    return {k for k in meta['hashes'] if k in files}


def check_table(name):
    def read(folder):
        with (ROOT/folder/name).open(encoding='utf8', newline='') as f:
            return list(csv.reader(f))
    got, ref = read('results'), read('expected')
    check(len(got) == len(ref) and got[0] == ref[0], name+' row count or header')
    for i,(actual, expected) in enumerate(zip(got[1:], ref[1:]), 2):
        check(len(actual) == len(expected), name+' row '+str(i))
        for key,x,y in zip(got[0], actual, expected):
            if x != y:
                check(math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-8),
                      f'{name} row {i} column {key} got {x}, expected {y}')
    return len(got)-1


def main():
    if not __debug__:
        raise RuntimeError('Run Python without optimization so checks stay enabled.')
    src = verify_inputs()
    import joint
    joint.run(list(joint.BLOCKS))
    result = json.loads((ROOT/'results/audit.json').read_text(encoding='utf8'))
    check(result['complete'] and result['manifest_shards_verified'] == 27, 'missing outputs')
    check(set(result['source_hashes_checked']) == src, 'archived model code')
    check(result['preflight_ids_checked'] == 131328, 'tokenized input checks')
    check(result['null_replays_exact'] == 138240, 'identity replays')
    check(result['unique_pair_count'] == 768 and result['prior_PQ_collisions'] == 0, 'program reuse')
    names = ['paired_models.csv']
    names.extend(f'{stem}_{model}.csv' for model in joint.BLOCKS
                 for stem in ('cycles','cycles_ci','payload','payload_ci'))
    n = sum(check_table(name) for name in names)
    check(n == 45576, 'table size')
    if '--plot' in sys.argv:
        from plot4 import plot
        plot(list(joint.BLOCKS))
    print('Verified 131,328 input records, 138,240 identity replays and 45,576 analysis rows.')


if __name__ == '__main__':
    main()
