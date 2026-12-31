"""Six donors with matched histograms; independent recipient order and distance controls.

All prompts use the same logical programs and tokenizer conventions as design.py.
The six additional donor names specify the rooms for x, m, z in that order.
Each edge changes t to w in exactly one entry; v and the entire rule stay fixed.
"""
import numpy as np
import design
import inputs_phase as ip

BLOCKS = design.BLOCKS
SIX = ('ttw', 'twt', 'wtt', 'tww', 'wtw', 'wwt')
DONORS = design.DONORS + SIX
RECS = design.RECS
ARMS = DONORS + RECS[1:]
LAYOUTS = ('PQ', 'QP', 'sPQ', 'sQP', 'FPQ', 'PQF', 'FQP', 'QPF')
EDGES = tuple((i, j, k) for k in range(3) for i in SIX for j in SIX
              if i[k] == 't' and j[k] == 'w' and i[:k]+i[k+1:] == j[:k]+j[k+1:])
assert len(EDGES) == 6 and [sum(k == j for _, _, k in EDGES) for j in range(3)] == [2]*3

# Eight complete sentences. The whole passage has the same length as the
# package table under all three tokenizers, without truncation or pad IDs.
FILLER = (
    'The lake was calm in the early morning.\n'
    'The grass was wet from the early rain.\n'
    'The air was cool and fresh after dawn.\n'
    'The wind moved softly through the tall trees.\n'
    'The white clouds moved slowly across the sky.\n'
    'The birds began to sing in the trees.\n'
    'The river ran quietly through the narrow valley.\n'
    'The light grew warmer as the sun rose.\n'
)


def make(g, seed):
    """Return original and new logical arms, plus a separately seeded Q order."""
    tables, aux = design.make(g, seed)
    p, q = tables['A']
    row = np.arange(len(p))
    x, j, u = [g[k] for k in ('x', 'j', 'u')]
    v, m, z = [aux[k] for k in ('v', 'm', 'z')]
    r, t, w, n, f = [p[row, i] for i in (x, j, u, m, z)]
    qd = q.copy()
    qd[row, t] = qd[row, w] = aux['a']
    qd[row, r], qd[row, n] = aux['b'], aux['c']
    assert np.all((qd != q).sum(1) == 4)
    for digit in ('d1', 'd2'):
        assert np.all(qd != aux[digit][:, None])
    original = design.compose(p, q)
    truth = original.copy()
    truth[row, m] = truth[row, z] = aux['a']
    assert np.all((truth != original).sum(1) == 2)
    for name in SIX:
        pd = p.copy()
        pd[row, j], pd[row, u] = r, n
        for letter, i in zip(name, (x, m, z)):
            pd[row, i] = aux[letter]
        assert np.all(pd[row, v] == p[row, v]) and np.all((p != pd).sum(1) == 5)
        assert np.array_equal(design.compose(pd, qd), truth)
        count = np.ones_like(p)
        count[row, f] = 0
        count[row, t if name.count('t') == 2 else w] = 2
        assert np.array_equal((pd[:, :, None] == np.arange(8)).sum(1), count)
        tables[name] = (pd, qd)
    for i, jtag, k in EDGES:
        idx = (x, m, z)[k]
        assert np.array_equal(tables[i][0] != tables[jtag][0], idx[:, None] == np.arange(8))
    # No rejection of accidental position matches. One display permutation
    # per logical program is reused across edits, symbols, models and orders.
    rng = ip._rng(seed, 8, 'phase7/recipient-q-order')
    aux['sqo'] = np.stack([rng.permutation(8) for _ in row])
    assert set(tables) == set(ARMS)
    return tables, aux


def generate(prompt, g, seed):
    """Token banks by layout and arm, scoring metadata, absolute half-open spans.

    Layouts starting in s are for the recipient only. They retain all arm
    names for input audits. Their donors come from the corresponding PQ/QP.
    """
    tables, aux = make(g, seed)
    cols = prompt._formats['base'][1]
    lo = int(cols['pk'][0, 0]) - len(prompt.e('Package '))
    mid = int(cols['qk'][0, 0]) - len(prompt.e('Room '))
    end = prompt.length - prompt.tail
    fill = np.array(prompt.e(FILLER), dtype=np.int64)
    assert 0 < lo < mid < end and fill.size == mid - lo
    assert not np.isin(fill, np.r_[prompt.symbols.flatten(), prompt.bare, prompt.keys]).any()
    widths = {'P': mid-lo, 'Q': end-mid, 'F': len(fill), 'tail': prompt.tail}
    ids = {layout: {} for layout in LAYOUTS}
    spans = {}
    for layout in LAYOUTS:
        pos = lo
        spans[layout] = {}
        for field in (*layout.lstrip('s'), 'tail'):
            spans[layout][field] = (pos, pos+widths[field])
            pos += widths[field]
        assert pos == prompt.length + len(fill)*('F' in layout)
    assert all(spans['PQF'][k] == spans['FQP'][k] for k in ('Q', 'tail'))
    F = np.broadcast_to(fill, (len(g['P']), len(fill)))
    for arm in ARMS:
        p, q = tables[arm]
        h = dict(g, P=p, Q=q)
        normal = prompt.ids(h, 'A', 'x')
        shuffled = prompt.ids(dict(h, qo=aux['sqo']), 'A', 'x')
        prefix = normal[:, :lo]
        fields = {'P': normal[:, lo:mid], 'Q': normal[:, mid:end],
                  'F': F, 'tail': normal[:, end:]}
        for layout in LAYOUTS:
            parts = [prefix]
            for field in spans[layout]:
                change_order = layout.startswith('s') and field == 'Q'
                parts.append(shuffled[:, mid:end] if change_order else fields[field])
            result = np.concatenate(parts, axis=1)
            assert np.array_equal(result[:, -prompt.tail:], ids['PQ'].get('A', normal)[:, end:])
            ids[layout][arm] = result
    return ids, aux, spans
