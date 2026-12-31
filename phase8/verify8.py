"""Verify an extracted Phase 8 release offline using Python and NumPy."""
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ('q27', 'q4', 'l8')
SEEDS = (0, 1, 2)
FAMILIES = ('num', 'cn', 'gr')
GROUPS = ('PQ', 'QP', 'FPQ', 'PQF', 'FQP', 'QPF')
FROZEN = ('run8.py', 'rotate.py', 'design8.py', 'pre8.py', 'inputs8.json',
          'design7.py', 'pre7.py', 'schema7.py', 'engine.py', 'dense_engine.py',
          'design.py', 'inputs_phase.py', 'inputs7.json', 'weights.json',
          'l8_manifest.json', 'q4_manifest.json', 'protocol.md')
CPU = ('combine7.py', 'combine8.py', 'analyze7.py', 'position7.py', 'audit7.py',
       'compare8.py', 'analyze8.py', 'audit8.py', 'within8.py')
FILES = FROZEN + CPU + ('verify8.py', 'input_audit8.json', 'REPLICATION.md', 'PROVENANCE.json')
TABLES = ('cells7', 'six7', 'effects7', 'primary7', 'movement7', 'compatible7',
          'competence7', 'six_donors7', 'audit7', 'bootstrap7', 'position7',
          'position_edits7', 'position_ci7', 'audit7_counts', 'audit7_primary',
          'audit7_six', 'replication', 'matrix8', 'edges8', 'donor8', 'unpatched8',
          'overview8', 'effects8', 'primary8', 'equality8', 'bootstrap8', 'within8')
CSVS = tuple(k+'.csv' for k in TABLES)
REPORTS = ('audit7.json', 'audit8.json')
BATCHES = tuple(f'{m}_{s}_{f}_0' for m in MODELS for s in SEEDS for f in FAMILIES)
PARTS = tuple(f'parts/{b}_{g}.npz' for b in BATCHES for g in GROUPS)
MERGED = tuple(f'{folder}/{b}.npz' for folder in ('work', 'rotate') for b in BATCHES)
INVENTORY = sorted(list(FILES) + ['results/'+n for n in PARTS + CSVS + REPORTS +
                       ('verified.json','reference7.csv','replication.md')])


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def array_hash(path):
    """Hash array names, shapes, dtypes and values independently of ZIP compression."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as f:
        for key in sorted(f.files):
            a = f[key]
            check(a.dtype.kind in 'bifuU', 'Unsupported field '+key)
            z = a.astype(a.dtype.newbyteorder('<'), copy=False)
            h.update(json.dumps([key, z.shape, z.dtype.str], separators=(',',':')).encode()+b'\n')
            h.update(z.tobytes(order='C'))
    return h.hexdigest()


def check_files(root):
    manifest = (root/'SHA256SUMS.txt').read_text(encoding='ascii').splitlines()
    check(len(manifest) == len(INVENTORY), 'Unexpected manifest length')
    for line, name in zip(manifest, INVENTORY):
        check(line == sha(root/name)+'  '+name, 'Checksum mismatch near '+name)
    source = load(root/'PROVENANCE.json')
    check(source['frozen_sha256'] == {k:sha(root/k) for k in FROZEN}, 'Frozen input mismatch')
    bank = load(root/'input_audit8.json')
    check(bank['manifest_sha256'] == {k:sha(root/k) for k in ('inputs7.json','inputs8.json')},
          'Prompt manifest mismatch')
    data = root/'results'
    parts = {k:sha(data/k) for k in PARTS}
    check(load(data/'verified.json') == {'parts':parts}, 'Raw prediction hash mismatch')
    check(set(source['merged_arrays']) == set(MERGED), 'Missing merge signatures')
    print(f'Checked {len(manifest)} files including {len(parts)} raw archives.', flush=True)


def compare_table(reference, reproduced):
    """Require exact rows, labels, counts and missing entries. Allow float roundoff."""
    with reference.open(encoding='utf-8-sig', newline='') as f, \
            reproduced.open(encoding='utf-8-sig', newline='') as g:
        x, y = csv.reader(f), csv.reader(g)
        header = next(x)
        check(header == next(y), 'Header mismatch in '+reference.name)
        n = 0
        for n, (a,b) in enumerate(zip_longest(x,y), 1):
            where = f'{reference.name}, row {n+1}'
            check(a and b and len(a)==len(b)==len(header), 'Invalid row in '+where)
            if a == b:
                continue
            for key, old, new in zip(header,a,b):
                if old == new:
                    continue
                try:
                    match = (not re.fullmatch(r'[+-]?\d+',old) and
                             math.isclose(float(old), float(new), abs_tol=1e-8, rel_tol=1e-10))
                except ValueError:
                    match = False
                check(match, f'{where}, {key}: expected {old!r}, found {new!r}')
        check(n, 'Empty table '+reference.name)
        return n


def run(folder, *args):
    print('Running', args[0], flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    proc = subprocess.run([sys.executable, '-B', *args], cwd=folder, env=env,
                          stdout=subprocess.PIPE, encoding='utf-8')
    if proc.returncode:
        print(proc.stdout)
        proc.check_returncode()


def rebuild(root, temp):
    for name in CPU + ('schema7.py','design.py','design7.py','design8.py','inputs_phase.py',
                      'pre7.py','pre8.py','input_audit8.json'):
        shutil.copyfile(root/name, temp/name)
    data = temp/'results'
    (data/'parts').mkdir(parents=True)
    for name in PARTS+('reference7.csv','verified.json'):
        shutil.copyfile(root/'results'/name, data/name)
    run(temp, '-c', 'import json, pathlib, pre8; '
        'saved=json.loads(pathlib.Path("input_audit8.json").read_text()); '
        'actual=json.loads(json.dumps(pre8.check_history())); '
        'assert actual=={k:saved[k] for k in actual} and actual["old_new_pair_intersection"]==0')
    run(temp, 'combine8.py')
    check({k:array_hash(data/k) for k in MERGED} == load(root/'PROVENANCE.json')['merged_arrays'],
          'At least one merged array changed')
    print(f'Matched all arrays in {len(MERGED)} rebuilt files.', flush=True)
    run(temp,'analyze7.py')
    run(temp,'position7.py')
    run(temp,'audit7.py','--compare')
    run(temp,'compare8.py','--prior',str(temp/'no_prior_archive'))
    run(temp,'analyze8.py')
    run(temp,'audit8.py')
    run(temp,'within8.py')
    return data


def audit_record(data, name):
    if name == 'audit7.json':
        source = load(data/name)
        check(source['complete'] and source['files'] == 27 and source['B'] == 48 and
              source['original_parts_verified'] == 162 and source['recorded_hook_checks'] == 60 and
              source['measured_transfers'] == 2488320 and
              source['matched_main_fields'] == {'cells7.csv':13464,'primary7.csv':105,'six7.csv':48},
              'Fixed-query recount incomplete')
        return {k:source[k] for k in ('complete','files','B','original_parts_verified',
                'recorded_hook_checks','model_program_renderings','identity_token_and_ten_scores',
                'PQ_keepQ_equals_full','PQ_restoreQ_equals_unedited','measured_transfers',
                'source_seeds','bootstrap_seed','matched_main_fields')}
    check(name=='audit8.json','Unexpected audit name')
    source = load(data/name)
    check(source['complete'] and source['files']==27 and source['B']==48 and
          source['original_parts_verified']==162 and source['recorded_hook_checks']==198 and
          source['exact_reuses']==456192 and source['rotation_panel_predictions']==5132160 and
          source['shared_x_predictions']==155520 and source['identity_replays']==388800 and
          source['adjusted_intervals']==12 and source['matrix_rows']>=924 and
          set(source['matched_main_fields'])=={'matrix8.csv','primary8.csv','six7.csv'} and
          max(source['max_abs_difference'].values())<=1e-9, 'Rotation recount incomplete')
    return {k:source[k] for k in ('complete','files','B','original_parts_verified',
            'recorded_hook_checks','exact_reuses','rotation_panel_predictions',
            'shared_x_predictions','identity_replays','models','seeds','matrix_rows',
            'adjusted_intervals','matched_main_fields')}


def verify(root=ROOT):
    check(__debug__, 'Python assertions must be enabled')
    check_files(root)
    with TemporaryDirectory(prefix='check8-') as folder:
        rebuilt = rebuild(root, Path(folder))
        old = root/'results'
        rows = sum(compare_table(old/k,rebuilt/k) for k in CSVS)
        for name in REPORTS:
            check(load(old/name) == audit_record(rebuilt,name), 'Recount differs in '+name)
        print(f'PASS. Matched {len(CSVS)} derived tables, {rows} data rows and both independent audits.')


if __name__=='__main__':
    verify()
