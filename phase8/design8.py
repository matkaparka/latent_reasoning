"""Rotate the sole query token over x,m,z while keeping six donors fixed.

M is the matched bijection: swap recipient P[x] and P[i] for the query i.
F uses one common non-injective recipient, mapping all three packages to r.
The letter F in a layout (as opposed to a variant) denotes neutral filler.
Both panels preserve every Q table, edit, displayed row and correct answer.
"""
import numpy as np
from design7 import generate, RECS, SIX

VARIANTS = ('Mx', 'Mm', 'Mz', 'Fx', 'Fm', 'Fz')
ARMS8 = RECS + SIX


def generate8(prompt, g, seed):
    """Return ids[layout][variant][arm], original metadata and half-open spans.

    As in Phase 7 a shuffled layout is used only for the recipient. Its
    donor arrays are included for input checks, not for suffix extraction.
    """
    original, aux, spans = generate(prompt, g, seed)
    row = np.arange(len(g['x']))
    packages = {'x': g['x'], 'm': aux['m'], 'z': aux['z']}
    off = prompt.positions(g)['P'] - spans['PQ']['P'][0]
    ask_off = int(prompt._formats['base'][1]['ask'][0, 0]) - spans['PQ']['tail'][0]
    assert 0 <= ask_off < prompt.tail
    ids = {}
    for layout, source in original.items():
        variants = ids[layout] = {}
        ask = spans[layout]['tail'][0] + ask_off
        cols = {k: off[row, ix] + spans[layout]['P'][0] for k, ix in packages.items()}
        for variant in VARIANTS:
            mode, role = variant
            bank = variants[variant] = {}
            query = prompt.keys[packages[role]]
            for arm in ARMS8:
                if variant == 'Mx':
                    bank[arm] = source[arm]
                    continue
                if mode == 'F' and arm in SIX:
                    # Donors depend on the query, never on the receiver.
                    bank[arm] = variants['M' + role][arm]
                    continue
                out = bank[arm] = source[arm].copy()
                out[:, ask] = query
                if arm in RECS:
                    if mode == 'M':
                        x, i = (row, cols['x']), (row, cols[role])
                        out[x], out[i] = out[i], out[x]
                    else:
                        for k in ('m', 'z'):
                            out[row, cols[k]] = out[row, cols['x']]
    return ids, aux, spans
