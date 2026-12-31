"""CPU-only validation of the full Phase 7 input bank, including archived controls.

Run python -B pre7.py to create inputs7.json or check the existing file.
Run python -B pre7.py q27 (or q4, l8) to check one deployed tokenizer.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import design
from design7 import ARMS, BLOCKS, DONORS, EDGES, FILLER, LAYOUTS, RECS, SIX, generate, ip, make


def digest(t):
    return hashlib.sha256(np.asarray(t, dtype='<i8').tobytes()).hexdigest()


def manifest(ids):
    return {layout: {arm: digest(arr) for arm, arr in bank.items()}
            for layout, bank in ids.items()}


def tokenizer_path(name):
    local = Path('model_'+name, 'tokenizer.json')
    if local.exists():
        return local
    if name == 'q27':
        return next(Path('../operator_pilot/qwen38/runs').glob('*/tokenizer.json'))
    return Path('../phase1', 'model_'+name, 'tokenizer.json')


def check(p, g, seed, ids, aux, spans):
    """Check actual token locations using logical tables and tokenizer offsets."""
    assert tuple(ids) == LAYOUTS and all(tuple(b) == ARMS for b in ids.values())
    tables, meta = make(g, seed)
    assert aux.keys() == meta.keys()
    assert all(np.array_equal(value, meta[key]) for key, value in aux.items())
    assert p.width == 1 and p.lengths == [1]*8
    N = len(g['P'])
    assert N == 256
    rows = np.arange(N)
    for role in ('x', 'j', 'u'):
        assert np.all(np.sort(g[role].reshape(-1, 8), axis=1) == np.arange(8))
    assert np.all(np.sort(aux['sqo'], axis=1) == np.arange(8))
    A = ids['PQ']['A']
    start, middle = spans['PQ']['P']
    end = spans['PQ']['Q'][1]
    Ppos = p.positions(g)['P'] - start
    assert np.array_equal(A[:, -p.tail:], p.ids(g, 'A', 'x')[:, -p.tail:])
    assert np.array_equal(A[:, p._formats['base'][1]['ask'][0, 0]], p.keys[g['x']])
    f = np.asarray(p.e(FILLER))
    for layout, bank in ids.items():
        sl = spans[layout]
        L = sl['tail'][1]
        assert L == p.length + len(f) * ('F' in layout)
        qo = aux['sqo'] if layout.startswith('s') else g['qo']
        Qpos = p.positions(dict(g, qo=qo))['Q'] - middle + sl['Q'][0]
        for arm, seq in bank.items():
            assert seq.shape == (N, L)
            assert np.array_equal(seq[:, :start], A[:, :start])
            assert np.array_equal(seq[:, -p.tail:], A[:, -p.tail:])
            if 'F' in layout:
                assert np.all(seq[:, slice(*sl['F'])] == f[None, :])
            assert np.array_equal(seq[:, slice(*sl['P'])], ids['PQ'][arm][:, start:middle])
            old_Q = ids['PQ'][arm][:, middle:end].reshape(N, 8, -1)
            Q = seq[:, slice(*sl['Q'])].reshape(N, 8, -1)
            # Gather complete sentences by room, including both keys and values.
            assert np.array_equal(Q[rows[:, None], np.argsort(qo, axis=1)],
                                  old_Q[rows[:, None], np.argsort(g['qo'], axis=1)])
            pp, qq = tables[arm]
            assert np.array_equal(seq[rows[:, None], Ppos+sl['P'][0]], p.symbols[pp, 0])
            assert np.array_equal(seq[rows[:, None], Qpos], p.bare[qq])
            gold = aux[{'plusP':'b', 'minusP':'c', 'plusQ':'c', 'minusQ':'b'}.get(arm, 'a')]
            assert np.array_equal(qq[rows, pp[rows, g['x']]], gold)
            expected = (pp != g['P']).sum(1) + (qq != tables['A'][1]).sum(1)
            assert np.array_equal((seq != bank['A']).sum(1), expected)
        for key in RECS[1:]:
            digit, room = key.split('_')
            loc = Qpos[rows, aux[room]]
            assert np.array_equal(np.argmax(bank[key] != bank['A'], 1), loc)
            assert np.array_equal(bank[key][rows, loc], p.bare[aux[digit]])
        for i, j, k in EDGES:
            loc = Ppos[rows, (g['x'], aux['m'], aux['z'])[k]] + sl['P'][0]
            changed = bank[i] != bank[j]
            assert np.all(changed.sum(1) == 1)
            assert np.array_equal(np.argmax(changed, axis=1), loc)
            assert np.array_equal(bank[i][rows, loc], p.symbols[aux['t'], 0])
            assert np.array_equal(bank[j][rows, loc], p.symbols[aux['w'], 0])
        # All donors on a given side of any single-coordinate contrast
        # contain the same multiset, including the conversational wrapper.
        for group in (SIX[:3], SIX[3:]):
            canonical = np.sort(bank[group[0]], axis=1)
            for name in group[1:]:
                assert np.array_equal(np.sort(bank[name], axis=1), canonical)
    # Use an independently generated 48-row bank to detect changes in the
    # seeded draw order if the GPU job requests only this balanced prefix.
    short = {k: v[:48] for k, v in g.items()}
    bank48, aux48, spans48 = generate(p, short, seed)
    assert spans48 == spans and all(np.array_equal(v[:48], aux48[k]) for k, v in aux.items())
    assert all(np.array_equal(ids[l][a][:48], bank48[l][a]) for l in LAYOUTS for a in ARMS)


def build(names):
    import tokenizers
    source = Path('../phase6/inputs.json')
    reference = json.loads(source.read_text()) if source.exists() else None
    tokenizers_by_name = {name: tokenizers.Tokenizer.from_file(str(tokenizer_path(name)))
                          for name in names}
    result = {}
    frozen = hashlib.sha256()
    for seed in ip.SEEDS:
        g = ip.data(seed, 8, 'test')
        for model in names:
            for family in ip.FAM:
                p = ip.Prompt(tokenizers_by_name[model], 8, family, model=model)
                name = f'{model}_{seed}_{family}'
                ids, aux, spans = generate(p, g, seed)
                check(p, g, seed, ids, aux, spans)
                result[name] = manifest(ids)
                if reference is not None:
                    for layout, prefix in [('PQ',''), ('QP','rev_')]:
                        assert all(result[name][layout][a] == reference[name][prefix+a]
                                   for a in design.KEYS0)
                # Legacy singleentry.py hashes donors in product('tw', repeat=3) order.
                for layout in ('PQ', 'QP'):
                    for tag in sorted(SIX):
                        frozen.update(ids[layout][tag].astype('<i8').tobytes())
                print('validated', name, p.length, p.length + len(p.e(FILLER)), spans['FQP']['Q'])
    if tuple(names) == tuple(BLOCKS):
        assert len(result) == 27
        assert frozen.hexdigest() == 'ef35200ee51471a6c5c038ebd1703c7679223b78f48a376150c85a141992f417'
        print('Verified archived six-donor inputs:', frozen.hexdigest())
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable assertions')
    names = tuple(sys.argv[1:] or BLOCKS)
    hashes = build(names)
    dest = Path('inputs7.json')
    if dest.exists():
        saved = json.loads(dest.read_text())
        for key, value in hashes.items():
            assert saved[key] == value, key
    else:
        assert tuple(names) == tuple(BLOCKS)
        dest.write_text(json.dumps(hashes, indent=1))
    print('Checked banks, arm renderings, single-token edge pairs:',
          len(hashes), len(hashes)*len(LAYOUTS)*len(ARMS)*256,
          len(hashes)*len(LAYOUTS)*len(EDGES)*256)
