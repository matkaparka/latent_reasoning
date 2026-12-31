"""Local CPU preflight. Run pre7.py before pre8.py, or pass one deployed model.

The archive replay in check_history covers eight-room logical clean P,Q pairs
irrespective of display order, package query, tokenizer or room alphabet.
It also checks effective exit-coded pairs, including the older six donors.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from design7 import BLOCKS, EDGES, FILLER, LAYOUTS, RECS, SIX, ip, make
from design8 import ARMS8, VARIANTS, generate8
from pre7 import digest, tokenizer_path

HISTORY = {
    'phase1-3': (931271, 931283, 931291),
    'phase4': (1847291, 1847353, 1847389),
    'phase5-7': (2750207, 2750239, 2750281),
}
B = 48


def manifest8(ids):
    return {layout: {v: {arm: digest(seq) for arm, seq in bank.items()}
                     for v, bank in variants.items()} for layout, variants in ids.items()}


def rng(entropy, stream):
    key = hashlib.sha256(f'phase1-v1/{entropy}/8/{stream}'.encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(key[:16], 'little')))


def archive(entropies):
    # Replay all original 384 rows per seed, including direction/calibration.
    used = set()
    for entropy in entropies:
        rows = []
        for part, n in [('dir', 64), ('cal', 64), ('test', 256)]:
            draw = rng(entropy, part+'/tables')
            while n:
                row = np.asarray([draw.permutation(8) for _ in range(4)])
                key = row.astype('u1').tobytes()
                if key not in used:
                    rows.append(row)
                    used.add(key)
                    n -= 1
        yield entropy, np.stack(rows).transpose(1, 0, 2)


def keys(p, q):
    return {row.tobytes() for row in np.column_stack((p, q)).astype('u1')}


def six(entropy, p, q):
    # Independent reconstruction from the generator specification; no input
    # imports from earlier runs. Check it on all fresh programs as well.
    assert len(p) == 256
    rg = rng(entropy, 'test/xju')
    anchors = []
    for _ in range(32):
        names, order = rg.permutation(8), rg.permutation(8)
        shifts = [0] + list(rg.permutation(np.arange(1, 8))[:2])
        anchors.extend(names[(order[:, None] + shifts) % 8])
    rg = rng(entropy, 'five-roles')
    others = np.stack([rg.permutation(sorted(set(range(8)) - set(a)))[:4] for a in anchors])
    x, j, u = np.stack(anchors).T
    _, m, _, z = others.T
    rg = rng(entropy, 'five-book')
    books = np.stack([rg.permutation(10) for _ in range(len(p))])
    q = np.take_along_axis(books, q, axis=1)
    result = {'A': (p, q)}
    row = np.arange(len(p))
    r, t, w, n = (p[row, i] for i in (x, j, u, m))
    qd = q.copy()
    qd[row, r], qd[row, n] = q[row, t], q[row, w]
    qd[row, t] = qd[row, w] = q[row, r]
    for name in SIX:
        pd = p.copy()
        pd[row, j] = r
        pd[row, u] = n
        for k, target in enumerate((x, m, z)):
            pd[row, target] = t if name[k] == 't' else w
        result[name] = (pd, qd)
    return result


def check_history():
    assert tuple(ip.ENTROPY) == (38164019, 38164061, 38164103)
    assert set(ip.ENTROPY).isdisjoint(sum(HISTORY.values(), ()))
    prior_raw, prior_codes, prior_six = set(), set(), set()
    for source, entropies in HISTORY.items():
        for entropy, (p, q, _, _) in archive(entropies):
            prior_raw |= keys(p, q)
            if source == 'phase1-3':
                # BOOKS[1][:8] = 23456789. The letter book cannot overlap.
                prior_codes |= keys(p, q + 2)
            if source == 'phase5-7':
                donors = six(entropy, p[128:], q[128:])
                prior_codes |= keys(*donors['A'])
                for tag in SIX:
                    prior_six |= keys(*donors[tag])
    assert (len(prior_raw), len(prior_codes), len(prior_six)) == (3456, 1920, 4608)
    prior = prior_raw | prior_codes | prior_six
    raw, coded, donors, controls = set(), set(), set(), set()
    groups = []
    for seed, (entropy, fields) in enumerate(archive(ip.ENTROPY)):
        g = ip.data(seed, 8, 'test')
        assert all(np.array_equal(g[k], arr[128:]) for k, arr in zip(('P','Q','po','qo'), fields))
        tables, aux = make(g, seed)
        for arm, pq in six(entropy, g['P'], g['Q']).items():
            assert all(np.array_equal(arr, val) for arr, val in zip(pq, tables[arm]))
        raw |= keys(g['P'], g['Q'])
        coded |= keys(*tables['A'])
        for tag in SIX:
            donors |= keys(*tables[tag])
        for p, q in tables.values():
            controls |= keys(p, q)
        for v in VARIANTS:
            p, _ = recipient(g, aux, v)
            for rec in RECS:
                controls |= keys(p, tables[rec][1])
        small = {k: v[:B] for k, v in g.items()}
        hist = {role: np.bincount(arr[:B], minlength=8).tolist()
                for role, arr in [('x',g['x']),('m',aux['m']),('z',aux['z'])]}
        groups.append(dict(index=seed, entropy=entropy, selected_tables=ip.fingerprint(small),
                           selected_package_counts_by_role=hist, all_tables=ip.fingerprint(g)))
    assert (len(raw), len(coded), len(donors)) == (768,768,4608)
    assert all(not (s & prior) for s in (raw, coded, donors, controls))
    return dict(previous_streams=HISTORY, previous_clean_raw=len(prior_raw),
                previous_additional_exit_books=len(prior_codes), previous_six=len(prior_six),
                previous_union_pairs=len(prior), new_raw=len(raw), new_exit_recoded=len(coded),
                new_six=len(donors), new_control_and_rotation_union=len(controls),
                old_new_pair_intersection=0, selected_per_seed=B, selected_programs=3*B,
                seeds=groups)


def recipient(g, aux, variant):
    mode, role = variant
    row = np.arange(len(g['P']))
    ask = g['x'] if role == 'x' else aux[role]
    p = g['P'].copy()
    if mode == 'M':
        p[row, g['x']] = g['P'][row, ask]
        p[row, ask] = aux['r']
        assert np.all(np.sort(p, 1) == np.arange(8))
        assert np.all((p != g['P']).sum(1) == (0 if role == 'x' else 2))
    else:
        p[row, aux['m']] = p[row, aux['z']] = aux['r']
        assert np.all((p == aux['r'][:,None]).sum(1) == 3)
        assert np.all((p != g['P']).sum(1) == 2)
    assert np.all(p[row, ask] == aux['r'])
    return p, ask


def check(p, g, seed, ids, aux, spans, reference):
    n = len(g['P'])
    assert n == 256 and tuple(ids) == LAYOUTS
    tables, meta = make(g, seed)
    assert all(np.array_equal(aux[k], v) for k, v in meta.items())
    row = np.arange(n)
    lo, middle = spans['PQ']['P']
    end = p.length - p.tail
    ask_offset = int(p._formats['base'][1]['ask'][0,0]) - end
    filler = np.broadcast_to(p.e(FILLER), (n, middle-lo))
    # Reconstruct complete expected sequences directly from logical tables.
    for v in VARIANTS:
        pr, ask = recipient(g, aux, v)
        for arm in ARMS8:
            pp, qq = tables[arm]
            if arm in RECS:
                pp = pr
                if arm != 'A':
                    digit, room = arm.split('_')
                    assert np.all(aux[digit] != aux['a'])
                    assert np.all(qq[row, aux[room]] == aux[digit])
                    assert np.all((qq == aux[digit][:, None]).sum(1) == (2 if digit == 'd' else 1))
                    assert np.all(aux[room] != pp[row, ask])
            assert np.array_equal(qq[row, pp[row, ask]], aux['a'])
            h = dict(g, P=pp, Q=qq)
            normal = p.ids(h, 'A', ask)
            shuffled = p.ids(dict(h, qo=aux['sqo']), 'A', ask)
            fields = {'P': normal[:,lo:middle], 'Q': normal[:,middle:end], 'F':filler}
            for layout, variants in ids.items():
                seq = variants[v][arm]
                expected = shuffled if layout.startswith('s') else normal
                assert seq.shape == (n, spans[layout]['tail'][1])
                assert np.array_equal(seq[:, :lo], normal[:, :lo])
                assert np.array_equal(seq[:, -p.tail:], normal[:, end:])
                for part in layout.lstrip('s'):
                    piece = expected[:,middle:end] if part == 'Q' else fields[part]
                    assert np.array_equal(seq[:, slice(*spans[layout][part])], piece)
                if v == 'Mx':
                    assert digest(seq) == reference[layout][arm]
                if arm in SIX or v[0] == 'F':
                    start = variants[v[0]+'x'][arm]
                    assert np.array_equal(seq[:, :-p.tail], start[:, :-p.tail])
                    assert np.all((seq != start).sum(1) == int(v[1] != 'x'))
                    assert np.array_equal(seq[:, -p.tail+ask_offset], p.keys[ask])
                if arm in SIX:
                    assert np.array_equal(seq, variants['M'+v[1]][arm])
    for lay, variants in ids.items():
        assert tuple(variants) == VARIANTS
        ppos = p.positions(g)['P'] - lo + spans[lay]['P'][0]
        for v, bank in variants.items():
            assert tuple(bank) == ARMS8
            assert all(np.array_equal(bank[k][:,-p.tail:], bank['A'][:,-p.tail:]) for k in ARMS8)
            for left, right, coord in EDGES:
                q = (g['x'], aux['m'], aux['z'])[coord]
                where = ppos[row, q]
                assert np.all((bank[left] != bank[right]).sum(1) == 1)
                assert np.array_equal(bank[left][row, where], p.symbols[aux['t'],0])
                assert np.array_equal(bank[right][row, where], p.symbols[aux['w'],0])
    short = {k:arr[:B] for k,arr in g.items()}
    truncated, a8, s8 = generate8(p, short, seed)
    assert s8 == spans and all(np.array_equal(arr[:B], a8[k]) for k,arr in aux.items())
    assert all(np.array_equal(ids[l][v][k][:B], truncated[l][v][k])
               for l in LAYOUTS for v in VARIANTS for k in ARMS8)


def build(names):
    import tokenizers
    ref = json.loads(Path('inputs7.json').read_text())
    out = {}
    for model in names:
        tok = tokenizers.Tokenizer.from_file(str(tokenizer_path(model)))
        for seed in ip.SEEDS:
            g = ip.data(seed, 8, 'test')
            for family in ip.FAM:
                p = ip.Prompt(tok, 8, family, model=model)
                label = f'{model}_{seed}_{family}'
                ids, aux, spans = generate8(p, g, seed)
                check(p, g, seed, ids, aux, spans, ref[label])
                out[label] = manifest8(ids)
                del ids
                print('Checked rotation bank', label)
    return out


def save_or_check(path, d, full):
    if path.exists():
        original = json.loads(path.read_text())
        assert all(original[k] == v for k,v in d.items())
        if full:
            assert original == d
    else:
        assert full
        path.write_text(json.dumps(d, indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable assertions')
    names = tuple(sys.argv[1:] or BLOCKS)
    full = names == tuple(BLOCKS)
    stats = check_history()
    banks = build(names)
    save_or_check(Path('inputs8.json'), banks, full)
    if full:
        stats.update(models=list(BLOCKS), alphabets=list(ip.FAM), variants=list(VARIANTS),
                     layouts=list(LAYOUTS), arms=list(ARMS8), banks=len(banks),
                     logical_sequences_checked=len(banks)*256*len(LAYOUTS)*len(VARIANTS)*len(ARMS8),
                     single_token_edges_checked=len(banks)*256*len(LAYOUTS)*len(VARIANTS)*len(EDGES),
                     manifest_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
                                      for f in ('inputs7.json','inputs8.json')})
        stats['previous_streams'] = {k:list(v) for k,v in HISTORY.items()}
        save_or_check(Path('input_audit8.json'), stats, True)
    print('Verified rotation and history', len(banks), stats['old_new_pair_intersection'])
