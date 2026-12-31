"""Independent NumPy audit of phase 7, operating only on archived winners and scores.

Run from anywhere with Python 3.12 and NumPy. By default, audit every expected
shard in phase7/results/work and the overlapping prefixes of the phase 5 and 6
archives. Use --no-history to audit a standalone release, --partial to examine
a pull in progress, and --compare to check the final analysis CSVs. The audit
never imports the model, design, analysis, or cloud scripts.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
DEPTH = {'q27': 51, 'q4': 24, 'l8': 16}
FAMS = ('num', 'cn', 'gr')
LAY = ('PQ', 'QP', 'sPQ', 'sQP', 'FPQ', 'PQF', 'FQP', 'QPF')
CROSS = ('PQtoQP', 'QPtoPQ')
CELLS = LAY + CROSS + tuple(l + '_' + op for l in LAY[:2]
                            for op in ('keepQ', 'restoreQ', 'last', 'rest', 'next'))
DON = ('A', 'plus', 'minus', 'plusO', 'minusO', 'plusP', 'minusP', 'plusQ',
       'minusQ', 'tiePlus', 'tieMinus', 'tiePlusO', 'tieMinusO')
SIX = ('ttw', 'twt', 'wtt', 'tww', 'wtw', 'wwt')
SUB = ('A', 'plus', 'minus', 'tiePlus', 'tieMinus')
REC = ('A', 'd_t', 'd_w', 'd_o', 'd1_t', 'd1_w', 'd1_o', 'd2_t', 'd2_w', 'd2_o')
ALL = DON + SIX
ARMS = ALL + REC[1:]
HIST_ARMS = DON + REC[1:]
EDGES = {
    'x1': ('ttw', 'wtw'), 'x2': ('twt', 'wwt'),
    'm1': ('ttw', 'tww'), 'm2': ('wtt', 'wwt'),
    'z1': ('twt', 'tww'), 'z2': ('wtt', 'wtw'),
}
CONTRASTS = {'cycle': ('plus', 'minus'), 'tie': ('tiePlus', 'tieMinus'),
             'unrelated': ('plusO', 'minusO'), 'tieO': ('tiePlusO', 'tieMinusO'),
             'P': ('plusP', 'minusP'), 'Q': ('plusQ', 'minusQ'),
             'A': ('A', 'A'), 'intact': ('A', 'A'), **EDGES}
SHARDS = {(m, s, f): f'{m}_{s}_{f}_0.npz' for m in DEPTH for s in range(3) for f in FAMS}


def require(cond, message):
    if not cond:
        raise ValueError(str(message))


def active(cell):
    if cell in LAY[:2]:
        return ALL
    return SUB if '_' in cell else DON


def layouts(cell):
    if cell in CROSS:
        return tuple(cell.split('to'))
    rec = cell.split('_')[0]
    return rec.lstrip('s'), rec


def same(a, b, where):
    require(a.shape == b.shape and np.array_equal(a, b), where)


def metadata(z, B, seed, family, root, name):
    """Cross-check the optional full logical-program and shard provenance records."""
    if 'P' in z:
        rr = np.arange(B)
        for k in ('P', 'Q', 'po', 'qo', 'sqo', 'book'):
            width = 10 if k == 'book' else 8
            expected = np.tile(np.arange(width), (B, 1))
            same(np.sort(z[k], axis=1), expected, ('permutation', k))
        for k in ('x', 'j', 'u'):
            same(np.sort(z[k].reshape(-1,8), axis=1), np.tile(np.arange(8), (B//8, 1)),
                 ('unbalanced eight-program group', k))
        roles = np.stack([z[k] for k in ('x','j','u','v','m','e','z')]).astype(np.int64)
        require(roles.min() >= 0 and roles.max() < 8 and np.all(np.diff(np.sort(roles, axis=0), axis=0)>0),
                'package roles')
        for role, room in [('x','r'),('j','t'),('u','w'),('e','o')]:
            same(z['P'][rr,z[role]], z[room], ('room', role))
        for role, digit in [('x','a'),('j','b'),('u','c'),('z','d')]:
            room = z['P'][rr,z[role]]
            same(z['book'][rr,z['Q'][rr,room]], z[digit], ('answer', role))
        same(z['book'][:,8:], np.column_stack((z['d1'],z['d2'])), 'unused digits')
        entropy = (2750207,2750239,2750281)[seed]
        key = f'phase1-v1/{entropy}/8/phase7/recipient-q-order'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], 'little'))
        same(np.stack([rng.permutation(8) for _ in rr]), z['sqo'], 'independent Q shuffle')
    if 'checked' in z:
        checks = np.array([8,8,1,1,1,1]) * int(seed==0 and family=='num')
        same(z['checked'], checks, 'direct hook checks')
    verified = 0
    if 'part_sha' in z:
        require(z['part_sha'].shape==(6,), 'six part hashes')
        for key, digest in zip(('PQ','QP','FPQ','PQF','FQP','QPF'), z['part_sha']):
            part = root/'parts'/(Path(name).stem+'_'+key+'.npz')
            if part.is_file():
                require(hashlib.sha256(part.read_bytes()).hexdigest()==digest, ('part hash', key))
                verified += 1
    return verified


def verify(z, B):
    """Validate the measurement grid and identities implied by causal masking."""
    for k, values in [('donors', ALL), ('recipients', REC), ('arms', ARMS),
                      ('layouts', LAY), ('cells', CELLS)]:
        same(z[k], np.asarray(values), ('axis', k, z[k]))
    for key in ('a', 'b', 'c', 'd', 'd1', 'd2', 't', 'w', 'o', 'bare'):
        x = z[key]
        require(x.dtype.kind in 'iu' and x.shape == ((10,) if key == 'bare' else (B,)), key)
        require(x.min() >= 0, key)
    require(len(set(z['bare'])) == 10, 'digit token collision')
    for fields, limit in [(('a','b','c','d','d1','d2'), 10), (('t','w','o'), 8)]:
        values = np.sort(np.stack([z[k] for k in fields]), axis=0)
        require(values.max() < limit and np.all(np.diff(values, axis=0) > 0), fields)
    shapes = {'Y': (len(CELLS), len(REC), len(ALL), B),
              'base': (len(LAY), len(ARMS), B), 'null': (len(LAY), len(REC), B)}
    for name, shape in shapes.items():
        t, r = z[name + '_token'], z[name + '_score']
        require(t.shape == shape and t.dtype.kind == 'i', (name, t.shape, t.dtype))
        require(r.shape == shape + (10,) and r.dtype.kind == 'f', (name, r.shape, r.dtype))
        use = np.ones(shape, dtype=bool)
        if name == 'Y':
            for i, cell in enumerate(CELLS):
                for j, donor in enumerate(ALL):
                    use[i, :, j] = donor in active(cell)
        require(np.all(t[~use] == -1) and np.isnan(r[~use]).all(), (name, 'unused entries'))
        require(np.all(t[use] >= 0) and np.isfinite(r[use]).all(), (name, 'measured entries'))
        top = np.max(r, axis=-1)
        for digit, tok in enumerate(z['bare']):
            ix = t == tok
            require(np.array_equal(r[..., digit][ix], top[ix]), (name, 'winner below digit', digit))
    sub = [ALL.index(k) for k in SUB]
    for suffix in ('token', 'score'):
        base, nul, y = (z[k + '_' + suffix] for k in ('base', 'null', 'Y'))
        same(nul, base[:, [ARMS.index(k) for k in REC]], ('identity replay', suffix))
        for i, lay in enumerate(LAY):
            if not lay.startswith('s'):
                same(y[i, 0, 0], base[i, 0], ('original into itself', lay, suffix))
        for i, lay in enumerate(LAY[:2]):
            for op in ('keepQ', 'restoreQ'):
                same(y[CELLS.index(lay+'_'+op), 0, sub], y[i, 0, sub], (lay, op, suffix))
        # PQ has no package position downstream of an edited Q token. At
        # the merge depth the edited prefix can differ only within Q.
        baseline = y[0][:, sub]
        same(y[CELLS.index('PQ_keepQ')][:, sub], baseline, ('PQ retain Q', suffix))
        same(y[CELLS.index('PQ_restoreQ')][:, sub],
             np.broadcast_to(baseline[:1], baseline.shape), ('PQ restore Q', suffix))


def history(z, filename, folder, phase, model):
    """Reconstruct exact old indexing. Historical logit drift is measured, not filtered."""
    B = z['a'].size
    f = folder / 'patch' / filename.replace('_0.npz', '.npz')
    with np.load(f, allow_pickle=False) as saved:
        old = dict(saved)
    same(old['donors'], np.asarray(DON), 'archive donors')
    same(old['recipients'], np.asarray(REC), 'archive recipients')
    same(old['bare'], z['bare'], 'archive digit IDs')
    for k in ('a','b','c','d','d1','d2','t','w','o','v','m','e','z','r','book'):
        if k in z:
            same(old[k][:B], z[k], ('archive labels', k))
    l = DEPTH[model]
    expected = (l, l+1, l) if phase == 5 else (l, l)
    same(old['layers'], np.asarray(expected), 'archive layers')
    if phase == 6:
        same(old['cross_order'], np.asarray(['PQ_to_QP', 'QP_to_PQ']), 'archive cross order')
        same(old['diag_donors'], np.asarray(SUB[1:]), 'archive diagonal donors')
        same(old['diag_recs'], np.asarray((REC[0],)+REC[4:]), 'archive diagonal recipients')
    rows = []
    def test(name, suffix, current, reference):
        if suffix == 'token':
            ref = reference[..., :B]
        else:
            ref = reference[..., :B, :]
        require(current.shape == ref.shape and np.isfinite(ref).all(),
                ('archive', name, suffix, current.shape, ref.shape))
        eq = current == ref
        rows.append(dict(shard=filename, model=model, phase=phase, panel=name, field=suffix,
                         n=int(eq.size), unequal=int((~eq).sum()),
                         equal_pct=float(100 * eq.mean()),
                         max_abs_score_diff=float(abs(current.astype('f8') - ref).max())
                         if suffix == 'score' else ''))
    for suffix in ('token', 'score'):
        y = z['Y_'+suffix]
        test('base', suffix, z['base_'+suffix][:2, [ARMS.index(k) for k in HIST_ARMS]], old['base_'+suffix])
        test('null', suffix, z['null_'+suffix][:2], old['null_'+suffix][[0,-1]])
        if phase == 5:
            for i, k in enumerate((0, 2)):
                test(LAY[i], suffix, y[i, :, :len(DON)], old['Y_'+suffix][k])
            cols = [ALL.index(k) for k in SUB]
            test('PQ_next', suffix, y[CELLS.index('PQ_next')][:, cols], old['Y_'+suffix][1][:, cols])
        else:
            for i, cell in enumerate(CROSS):
                test(cell, suffix, y[CELLS.index(cell), :, :len(DON)], old['Y_'+suffix][i])
            diag = y[:2, [0,4,5,6,7,8,9]][:, :, [ALL.index(k) for k in SUB[1:]]]
            test('diagonal subset', suffix, diag, old['diag_'+suffix])
    return rows


def count_cell(z, cell, pair, labels):
    """Compare both directed donors to the same three edited recipients.

    A joint pass requires, for each donor, the predicted old response on
    unedited, matched edits yielding the replacement, and both nonmatching
    edits retaining the old response. With two novel digits, 2*(1+2*3)=14.
    """
    B = z['a'].size
    rr = np.arange(B)
    dlay, rlay = map(LAY.index, layouts(cell))
    if pair == 'intact':
        dlay = rlay
    raw = z['base_token']
    hit = lambda k: z['bare'][z[k]]
    edited = [d+'_'+row for d in labels for row in ('t','w','o')]
    clean_recip = raw[rlay, ARMS.index('A')] == hit('a')
    clean_edit = raw[rlay, [ARMS.index(k) for k in edited]] == hit('a')
    same_task = z['Y_token'][CELLS.index(cell), 0, ALL.index('A')] == hit('a')
    joint, common = np.ones(B, dtype=bool), clean_recip & clean_edit.all(axis=0)
    row = dict(units=B, n=2*len(labels)*B, base_A=int(clean_recip.sum()),
               base_edited=int(clean_edit.sum()), same_task=int(same_task.sum()),
               base_donor=0, old=0, match=0, opposite=0, off=0, strict_match=0,
               strict_off=0, logit_sum=0.)
    for sign, donor in enumerate(CONTRASTS[pair]):
        gold = {'plusP':'b', 'minusP':'c', 'plusQ':'c', 'minusQ':'b'}.get(donor, 'a')
        correct = raw[dlay, ARMS.index(donor)] == hit(gold)
        row['base_donor'] += int(correct.sum())
        common &= correct
        if pair == 'intact':
            ix = [ARMS.index(k) for k in REC]
            out, scores = raw[rlay, ix], z['base_score'][rlay, ix]
        else:
            i, j = CELLS.index(cell), ALL.index(donor)
            out, scores = z['Y_token'][i, :, j], z['Y_score'][i, :, j]
        old = hit(('b','c')[sign])
        initial = out[0] == old
        row['old'] += int(initial.sum())
        joint &= initial
        for key in labels:
            match, opp, off = [REC.index(key+'_'+k) for k in ('two', 'wto')[sign]]
            val = hit(key)
            good = out[match] == val
            unrelated = out[off] == val
            row['match'] += int(good.sum())
            row['opposite'] += int((out[opp] == val).sum())
            row['off'] += int(unrelated.sum())
            row['strict_match'] += int((good & initial).sum())
            row['strict_off'] += int((unrelated & initial).sum())
            joint &= good & (out[opp] == old) & (out[off] == old)
            def margin(i):
                return scores[i,rr,z[key]].astype('f8') - scores[i,rr,z['a']]
            row['logit_sum'] += float((margin(match) - margin(opp)).sum())
    row['base_all'] = int(common.sum())
    row['joint'] = int(joint.sum())
    if pair in ('A','intact'):
        require(row['match'] == row['opposite'] and abs(row['logit_sum']) < 1e-7, (pair, cell))
    return row, joint


def donor_counts(z, cell, labels):
    """Direct H for all six vertices. No edge formula is used here."""
    i = CELLS.index(cell)
    y = z['Y_token'][i]
    votes = []
    for donor in SIX:
        col = ALL.index(donor)
        h = 0
        for k in labels:
            target = z['bare'][z[k]]
            nt = int((y[REC.index(k+'_t'), col] == target).sum())
            nw = int((y[REC.index(k+'_w'), col] == target).sum())
            h += nt - nw
        votes.append(h)
    return np.array(votes, dtype=np.int64)


def report_six(model, cell, edit, votes, rows):
    # 4 D_x = H_ttw + H_twt - H_wtw - H_wwt, with analogous m and z.
    # The histogram-adjusted contrast collapses to 8 C = sum(w_i H_i).
    n = rows[cell, 'x1', edit]['n'] // 2
    dx, dm, dz, c = (100 * float(votes @ weights) / (n * scale) for weights, scale in
        [([1,1,0,0,-1,-1],4), ([1,0,1,-1,0,-1],4), ([0,1,1,-1,-1,0],4),
         ([1,1,-2,2,-1,-1],8)])
    for k, number in zip(('x','m','z'),(dx,dm,dz)):
        from_edges = sum(rows[cell,k+s,edit]['X_pp'] for s in '12') / 2
        require(abs(from_edges-number) < 1e-9, ('vertex/edge mismatch', cell, k))
    require(abs(dx - (dm+dz)/2 - c) < 1e-9, 'histogram cancellation')
    return dict(model=model, cell=cell, edit=edit, n_per_donor=n, Dx=dx, Dm=dm, Dz=dz, C=c,
                **{'H_'+k:100*int(v)/n for k,v in zip(SIX, votes)})


def aggregate(model, shards):
    rows = defaultdict(lambda: defaultdict(int))
    vertices = defaultdict(lambda: np.zeros(6, dtype=np.int64))
    by_program = defaultdict(dict)
    for (seed, fam), z in shards.items():
        for cell in CELLS:
            for edit, labels in [('novel',('d1','d2')), ('duplicate',('d',))]:
                if cell in LAY[:2]:
                    vertices[cell,edit] += donor_counts(z, cell, labels)
                for name, pair in CONTRASTS.items():
                    if not set(pair).issubset(active(cell)):
                        continue
                    k = cell, name, edit
                    values, joint = count_cell(z, cell, name, labels)
                    for field, val in values.items():
                        rows[k][field] += val
                    by_program[k][seed, fam] = joint
    output = []
    for k, d in rows.items():
        cell, pair, edit = k
        n = d['n']
        d['X_pp'] = 100 * (d['match'] - d['opposite']) / n
        d['T_pp'] = 100 * (d['strict_match'] - d['strict_off']) / n
        d['X_logit'] = d.pop('logit_sum') / n
        d['same_task_pct'] = 100 * d['same_task'] / d['units']
        d['match_pct'] = 100 * d['match'] / n
        d['opposite_pct'] = 100 * d['opposite'] / n
        d['donor_acc_pct'] = 100 * d['base_donor'] / (2 * d['units'])
        d['recipient_acc_pct'] = 100 * d['base_A'] / d['units']
        d['edited_acc_pct'] = 100 * d['base_edited'] / (n*3//2)
        sets = [np.logical_and.reduce([by_program[k][seed,f] for f in FAMS])
                for seed in range(3) if all((seed,f) in shards for f in FAMS)]
        nprog = sum(len(values) for values in sets)
        output.append(dict(model=model, cell=cell, pair=pair, edit=edit, **d,
                           all14=d['joint'] if edit=='novel' else '',
                           n42=nprog if edit=='novel' else '',
                           all42=sum(int(values.sum()) for values in sets)
                           if edit=='novel' and nprog else ''))
    return output, [report_six(model,c,e,v,rows) for (c,e),v in vertices.items()]


def drift_summary(rows):
    out = {}
    for p in (5,6):
        for field in ('token','score'):
            subset = [r for r in rows if r['phase']==p and r['field']==field]
            if not subset:
                continue
            n = sum(r['n'] for r in subset)
            changed = sum(r['unequal'] for r in subset)
            entry = dict(n=n, unequal=changed, equal_pct=100*(1 - changed/n))
            if field == 'score':
                entry['max_abs_score_diff'] = max(r['max_abs_score_diff'] for r in subset)
            out[f'phase{p}_{field}'] = entry
    return out


def write_csv(p, rows):
    temp = p.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(p)


def primary(model, shards):
    """Second implementation of the planned contrasts, including paired CIs.

    For each donor take the frequency of d after t minus the frequency after
    w. The coefficients in the six-way signed sum make the duplicate-count
    signal cancel separately in both histogram strata. Each observation at
    a given program remains coupled to all renderings, variants and models.
    """
    if len(shards) != 9:
        return []
    B = shards[0, 'num']['a'].size
    groups = B // 8
    rng = np.random.default_rng(20270107)
    multiplicities = np.hstack([rng.multinomial(groups, np.full(groups, 1/groups), size=10000)
                                for _ in range(3)])
    def signed(z, c, donors, weights):
        y = z['Y_token'][CELLS.index(c)]
        sums = np.zeros(B)
        for d, w in zip(donors, weights):
            for tag in ('d1','d2'):
                tok = z['bare'][z[tag]]
                for j, factor in [('t',1),('w',-1)]:
                    hit = y[REC.index(tag+'_'+j), ALL.index(d)] == tok
                    sums += (factor * w) * hit
        return sums
    def groups_of_eight(col, donors, weights, factor):
        raw = np.stack([signed(shards[s,f], col, donors, weights)
                        for s in range(3) for f in FAMS]).reshape(3,3,groups,8)
        return raw.sum((1,3)).ravel() * (100 / (3 * 8 * 2 * factor))
    c = {k: groups_of_eight(k, SIX, [1,1,-2,2,-1,-1], 8) for k in ('PQ','QP')}
    x = {k: groups_of_eight(k, ('tiePlus','tieMinus'), [1,-1], 2) for k in LAY}
    todo = [('six', 'C_pp', k, v, 6) for k,v in c.items()]
    for a,b in [('sQP','QP'),('sPQ','PQ'),('FQP','PQF'),('QPF','FQP'),('PQF','FPQ')]:
        todo.append(('tie', 'X_pp', a+'-'+b, x[a]-x[b], 15))
    out = []
    for donor, metric, contrast, g, m in todo:
        sims = (multiplicities @ g) / len(g)
        lo, hi, lb, hb = np.quantile(sims, [.025, .975, .025/m, 1-.025/m])
        out.append(dict(model=model, donor=donor, measure=metric, contrast=contrast,
                        mean=float(g.mean()), lo=float(lo), hi=float(hi),
                        lo_bonf=float(lb), hi_bonf=float(hb)))
    return out


def compare(root, counts, six, planned):
    """Compare independent pooled counts and intervals to the main analysis."""
    def read(name):
        with (root/name).open('r', encoding='utf-8-sig', newline='') as f:
            return [r for r in csv.DictReader(f) if r.get('family','pooled')=='pooled'
                    and r.get('sample','all')=='all']
    def index(name, cols):
        values = {}
        for v in read(name):
            key = tuple(v[col] for col in cols)
            require(key not in values, ('repeated key', name, key))
            values[key] = v
        return values
    n = defaultdict(int)
    def check(file, key, ours, theirs, fields):
        require(key in theirs, (file, 'missing', key))
        for src, dst in fields.items():
            if ours[src] == '':
                continue
            v = theirs[key][dst]
            require(v != '' and abs(float(ours[src])-float(v)) < 1e-6,
                    (file, key, src, dst, ours[src], v))
            n[file] += 1
    file = 'cells7.csv'
    vals = index(file, ('model','cell','donor','edit'))
    simple = ('units','n','opposite','off','X_pp','T_pp','X_logit',
              'base_A','base_donor','base_edited','base_all','same_task')
    fields = {k:k for k in simple}
    fields.update(match='target', old='old_hit', strict_match='follow_target',
                  strict_off='follow_off', all14='coherent14', all42='coherent42')
    for r in counts:
        pair = {'unrelated':'other','tieO':'otherTie'}.get(r['pair'],r['pair'])
        key = r['model'], r['cell'], pair, r['edit']
        check(file, key, r, vals, fields)
    file = 'six7.csv'
    vals = index(file, ('model','cell','edit'))
    for r in six:
        key = r['model'], r['cell'], r['edit']
        check(file, key, r, vals, {k:k+'_pp' for k in ('Dx','Dm','Dz','C')})
    file = 'primary7.csv'
    vals = index(file, ('model','donor','measure','contrast'))
    for r in planned:
        key = r['model'], r['donor'], r['measure'], r['contrast']
        check(file, key, r, vals, {k:k for k in ('mean','lo','hi','lo_bonf','hi_bonf')})
    return dict(n)


def audit(args):
    root = args.root.resolve()
    work = root/'work'
    found = {f.name for f in work.glob('*.npz')}
    want = set(SHARDS.values())
    require(found, 'No results in '+str(work))
    require(not found-want, ('unexpected files', sorted(found-want)))
    require(args.partial or found==want, ('missing files', sorted(want-found)))
    require(not args.compare or found==want, 'compare requires complete shards')
    hashes, drifts, counts, six, planned = {}, [], [], [], []
    batch = args.batch
    require(batch > 0 and batch % 8 == 0 and batch <= 256, 'batch must be balanced')
    labels = {}
    parts_checked, hooks_verified = 0, 0
    for model in DEPTH:
        shards = {}
        for (m,s,f), name in SHARDS.items():
            if m != model or name not in found:
                continue
            file = work/name
            hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
            with np.load(file, allow_pickle=False) as archive:
                z = dict(archive)
            try:
                verify(z, batch)
                parts_checked += metadata(z, batch, s, f, root, name)
                hooks_verified += int(z['checked'].sum()) if 'checked' in z else 0
                for tag in ('a','b','c','d','d1','d2','t','w','o','qo','sqo','P','Q','po',
                            'x','j','u','v','m','e','z','book'):
                    if tag in z:
                        same(z[tag],labels.setdefault((s,tag),z[tag]),('common programs',tag))
                if not args.no_history:
                    for phase, folder in [(5,args.phase5),(6,args.phase6)]:
                        drifts.extend(history(z, name, folder, phase, model))
            except (ValueError, KeyError, IndexError) as ex:
                raise ValueError(f'{name}: {ex}') from ex
            shards[s,f] = z
        if shards:
            summary, effects = aggregate(model, shards)
            counts.extend(summary)
            six.extend(effects)
            planned.extend(primary(model, shards))
    entries = len(hashes) * batch
    report = dict(complete=found==want, files=len(hashes), B=batch, sha256=hashes,
                  original_parts_verified=parts_checked, recorded_hook_checks=hooks_verified,
                  model_program_renderings=entries,
                  identity_token_and_ten_scores=entries*len(LAY)*len(REC),
                  PQ_keepQ_equals_full=entries*len(SUB)*len(REC),
                  PQ_restoreQ_equals_unedited=entries*len(SUB)*len(REC),
                  measured_transfers=entries*len(REC)*sum(len(active(k)) for k in CELLS),
                  historical_overlap=drift_summary(drifts), six=six, primary=planned)
    if args.compare:
        report['matched_main_fields'] = compare(root, counts, six, planned)
    out = args.out or root
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('counts',counts), ('six',six), ('drift',drifts), ('primary',planned)]:
        if rows:
            write_csv(out/('audit7_'+name+'.csv'), rows)
    temp = out/'audit7.json.tmp'
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(out/'audit7.json')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE/'results')
    p.add_argument('--phase5', type=Path, default=HERE.parent/'phase5'/'results')
    p.add_argument('--phase6', type=Path, default=HERE.parent/'phase6'/'results')
    p.add_argument('--batch', type=int, default=48)
    p.add_argument('--out', type=Path, help='audit destination, defaults to --root')
    p.add_argument('--compare', action='store_true', help='compare three CSVs to fresh recount')
    p.add_argument('--partial', action='store_true', help='allow a subset of the 27 complete files')
    p.add_argument('--no-history', action='store_true', help='skip phase 5/6 overlap comparison')
    r = audit(p.parse_args())
    print(json.dumps({k:v for k,v in r.items() if k not in ('sha256','six','primary')},
                     indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
