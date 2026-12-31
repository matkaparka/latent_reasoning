"""Verify the extracted phase 7 archive and recompute its reports on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import zip_longest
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
GROUPS = ('PQ', 'QP', 'FPQ', 'PQF', 'FQP', 'QPF')
FROZEN = ('run7.py', 'design7.py', 'pre7.py', 'schema7.py', 'engine.py',
          'dense_engine.py', 'design.py', 'inputs_phase.py', 'inputs7.json',
          'weights.json', 'l8_manifest.json', 'q4_manifest.json', 'protocol.md')
CPU = ('combine7.py', 'analyze7.py', 'position7.py', 'audit7.py')
FILES = FROZEN + CPU + ('verify7.py', 'REPLICATION.md', 'PROVENANCE.json')
CSVS = ('cells7', 'six7', 'effects7', 'primary7', 'movement7', 'compatible7',
        'competence7', 'six_donors7', 'audit7', 'bootstrap7', 'position7',
        'position_edits7', 'position_ci7', 'audit7_counts', 'audit7_primary',
        'audit7_six')
AUDIT_FIELDS = ('complete', 'files', 'B', 'sha256', 'original_parts_verified',
                'recorded_hook_checks', 'model_program_renderings',
                'identity_token_and_ten_scores', 'PQ_keepQ_equals_full',
                'PQ_restoreQ_equals_unedited', 'measured_transfers',
                'matched_main_fields')


def batches(models):
    return [f'{m}_{seed}_{fam}_0' for m in models
            for seed in range(3) for fam in ('num', 'cn', 'gr')]


def shards(models):
    return ([f'work/{b}.npz' for b in batches(models)] +
            [f'parts/{b}_{g}.npz' for b in batches(models) for g in GROUPS])


def inventory(models):
    names = shards(models) + ['audit7.json', 'verified.json']
    names += [x + '.csv' for x in CSVS]
    return sorted(list(FILES) + ['results/' + f for f in names])


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_files(root, models):
    manifest = (root / 'SHA256SUMS.txt').read_text(encoding='ascii').splitlines()
    names = inventory(models)
    check(len(manifest) == len(names), 'Wrong manifest length')
    for line, name in zip(manifest, names):
        check(line == sha(root / name) + '  ' + name, 'Checksum mismatch near ' + name)
    source = load(root / 'PROVENANCE.json')
    check(source['frozen_sha256'] == {k: sha(root / k) for k in FROZEN},
          'Frozen input or protocol mismatch')
    data = root / 'results'
    parts = {k: sha(data / k) for k in shards(models) if k.startswith('parts/')}
    check(load(data / 'verified.json') == {'parts': parts}, 'Part digest mismatch')
    print(f'Checked {len(names)} files, including {len(parts)} raw model outputs.', flush=True)


def compare_data(reference, reproduced):
    with np.load(reference, allow_pickle=False) as old, np.load(reproduced, allow_pickle=False) as new:
        check(set(old.files) == set(new.files), 'Array list differs in ' + reference.name)
        for key in old.files:
            a, b = old[key], new[key]
            check(a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == 'f'),
                  f'Reconstructed data mismatch in {reference.name}, array {key}')


def compare_table(reference, reproduced):
    """Require identical row order, labels, counts and blanks. Allow float roundoff."""
    with reference.open(encoding='utf-8-sig', newline='') as f, \
            reproduced.open(encoding='utf-8-sig', newline='') as g:
        x, y = csv.reader(f), csv.reader(g)
        header = next(x)
        check(header and header == next(y), 'Headers differ in ' + reference.name)
        n = 0
        for n, (old, new) in enumerate(zip_longest(x, y), 1):
            where = f'{reference.name}, row {n + 1}'
            check(old and new and len(old) == len(new) == len(header), 'Invalid row in ' + where)
            if old == new:
                continue
            for key, a, b in zip(header, old, new):
                if a == b:
                    continue
                try:
                    match = (not re.fullmatch(r'[+-]?\d+', a) and
                             math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-10))
                except ValueError:
                    match = False
                check(match, f'{where}, {key}: expected {a!r}, computed {b!r}')
        check(n, 'Empty table ' + reference.name)
        return n


def run(folder, script, *args):
    print(f'Running {script} {" ".join(args)}', flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    proc = subprocess.run([sys.executable, '-B', script, *args], cwd=folder,
                          env=env, stdout=subprocess.PIPE, encoding='utf-8')
    if proc.returncode:
        print(proc.stdout)
        proc.check_returncode()


def rebuild(root, temp, models):
    for name in CPU + ('schema7.py', 'design7.py', 'design.py', 'inputs_phase.py'):
        shutil.copyfile(root / name, temp / name)
    result = temp / 'results'
    (result / 'parts').mkdir(parents=True)
    for name in shards(models):
        if name.startswith('parts/'):
            shutil.copyfile(root / 'results' / name, result / name)
    run(temp, 'combine7.py')
    for batch in batches(models):
        name = f'work/{batch}.npz'
        compare_data(root / 'results' / name, result / name)
    print(f'Reconstructed {len(batches(models))} work files, all arrays match.', flush=True)
    return result


def recalculate(temp, models):
    run(temp, 'analyze7.py', *models)
    run(temp, 'position7.py', *models)
    run(temp, 'audit7.py', '--compare' if models == MODELS else '--partial', '--no-history')


def verify(root, models=MODELS):
    check(__debug__, 'Python assertions must be enabled. Run without -O.')
    check_files(root, models)
    with TemporaryDirectory(prefix='recheck7-') as folder:
        temp = Path(folder)
        data = rebuild(root, temp, models)
        recalculate(temp, models)
        old = root / 'results'
        rows = sum(compare_table(old / (key + '.csv'), data / (key + '.csv')) for key in CSVS)
        report = load(data / 'audit7.json')
        fields = AUDIT_FIELDS if models == MODELS else AUDIT_FIELDS[:-1]
        archived = load(old / 'audit7.json')
        # Arrays were checked exactly above. Compression bytes may vary across zlib releases.
        report['sha256'] = {k + '.npz': sha(old / 'work' / (k + '.npz')) for k in batches(models)}
        check(archived == {k: report[k] for k in fields}, 'Independent audit totals differ')
        if models == MODELS:
            check(report['complete'] and report['original_parts_verified'] == 162 and
                  report['files'] == 27 and report['B'] == 48 and
                  report['measured_transfers'] == 2488320 and report['recorded_hook_checks'] == 60,
                  'Incomplete experiment')
            print('Independent audit matched', sum(report['matched_main_fields'].values()),
                  'fields in the main analysis.')
        print(f'PASS for {", ".join(models)}. Reproduced {len(CSVS)} CSVs, {rows} data rows.')


if __name__ == '__main__':
    verify(ROOT)
