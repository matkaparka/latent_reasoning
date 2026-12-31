"""Post hoc single-entry audit, paired readouts and omission checks.

Run with Python 3.12 and NumPy 2.3.5, after combine8.py. No GPU or network.
Use --check to compare with the distributed CSV and typeset subsection.
"""
import argparse
import csv
import io
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = dict(q27='Qwen 27B', q4='Qwen 4B', l8='Llama 8B')
ROLES = 'xmz'
ORDERS = ('QP', 'PQ')
DESIGNS = ('F', 'M')
LABELS = ('strict', 'tied_no_reversal', 'any_reversal')
SEEDS = (0, 1, 2)
ALPHABETS = ('num', 'cn', 'gr')


def rows(root, name):
    with (root / name).open(encoding='utf-8', newline='') as handle:
        yield from csv.DictReader(handle)


def verify_edges(root, original):
    """Independently enumerate the six admissible edges, then check all labels."""
    vertices = {''.join(v) for v in itertools.product('tw', repeat=3) if len(set(v)) == 2}
    edges = {}
    for k, role in enumerate(ROLES):
        pairs = sorted((s, s[:k] + 'w' + s[k+1:]) for s in vertices
                       if s.count('t') == 2 and s[k] == 't')
        assert len(pairs) == 2
        for j, (left, right) in enumerate(pairs, 1):
            assert right in vertices and right.count('w') == 2
            assert [i for i in range(3) if left[i] != right[i]] == [k]
            edges[role + str(j)] = (left, right, k)
    assert dict(zip(original.EDGE_NAMES, original.EDGES, strict=True)) == edges
    assert set(original.SIX) == vertices
    for label, (i, j) in zip(original.EDGE_NAMES, original.IND, strict=True):
        assert (original.SIX[i], original.SIX[j]) == edges[label][:2]
    counts = Counter()
    for rec in rows(root, 'edges8.csv'):
        label = rec['edge']
        assert (rec['left'], rec['right'], ROLES.index(rec['coordinate'])) == edges[label]
        counts[label] += 1
    assert counts == Counter({label: 2844 for label in edges})
    print('Checked', sum(counts.values()), 'edge records', dict(counts))
    return edges


def check_programs(design, edges):
    """Regenerate the archived programs using their original seed indices."""
    assert tuple(design.ip.ENTROPY) == (38164019, 38164061, 38164103)
    programs = {}
    for seed in SEEDS:
        source = design.ip.data(seed, 8, 'test')
        tables, aux = design.make(source, seed)
        programs[seed] = {n: value[:48] for n, value in {**source, **aux}.items()
                          if n not in ('S', 'so')}
        for left, right, k in edges.values():
            for i in range(48):
                j = int(programs[seed][ROLES[k]][i])
                t, w = int(aux['t'][i]), int(aux['w'][i])
                pl, ql = (array[i] for array in tables[left])
                pr, qr = (array[i] for array in tables[right])
                assert list(np.flatnonzero(pl != pr)) == [j] and (pl[j], pr[j]) == (t, w)
                hl, hr = (np.bincount(p, minlength=8) for p in (pl, pr))
                assert (hl[t], hl[w], hr[t], hr[w]) == (2, 1, 1, 2)
                assert np.array_equal(ql, qr) and np.array_equal(ql[pl], qr[pr])
    print('Checked', len(edges)*len(SEEDS)*48, 'program and edge pairs')
    return programs


def recompute(root, model, programs, edges):
    """Use merged predictions directly, without the archive's scoring routines."""
    # Last axes are metric, query, coordinate, seed, alphabet and program.
    data = np.zeros((2, 2, 2, 3, 3, 3, 3, 48), dtype=np.float64)
    for seed, alphabet in itertools.product(SEEDS, ALPHABETS):
        path = root / 'rotate' / f'{model}_{seed}_{alphabet}_0.npz'
        with np.load(path, allow_pickle=False) as f:
            for name, value in programs[seed].items():
                assert np.array_equal(f[name], value), (path, name)
            names, variants, cells, recipients = (list(f[k]) for k in
                                                   ('donors', 'variants', 'cells', 'recipients'))
            assert len(names) == len(set(names)) == 6
            assert len(variants) == len(set(variants)) == 6
            tok = f['Y_token']
            logits = f['Y_score'].astype(np.float64)
            answer = f['a']
            bare = f['bare']
            idx = np.arange(48)
            for d, design in enumerate(DESIGNS):
                for c, cell in enumerate(ORDERS):
                    target = data[d, c, :, :, :, seed, ALPHABETS.index(alphabet)]
                    for qi, query in enumerate(ROLES):
                        key = cells.index(cell), variants.index(design+query)
                        # Save t-minus-w effects per donor, averaged over the two novel digits.
                        effects = np.zeros((2, 6, 48))
                        for digit_name in ('d1', 'd2'):
                            digit = f[digit_name]
                            for role, sign in (('t', 1), ('w', -1)):
                                col = key + (recipients.index(digit_name+'_'+role),)
                                wins = tok[col] == bare[digit]
                                scores = logits[col]
                                assert (tok[col] >= 0).all() and np.isfinite(scores).all()
                                margin = scores[:, idx, digit] - scores[:, idx, answer]
                                effects[0] += (50 * sign) * wins
                                effects[1] += (sign / 2) * margin
                        # Each coordinate has two edges, each with two oppositely oriented ends.
                        for left, right, k in edges.values():
                            target[:, qi, k] += (effects[:, names.index(left)] -
                                                 effects[:, names.index(right)]) / 4
    assert np.isfinite(data).all()
    return data.reshape(2, 2, 2, 3, 3, 432)


def classify(D):
    diagonal = D[np.arange(3), np.arange(3)]
    best_other = D[~np.eye(3, dtype=bool)].reshape(3, 2, -1).max(1)
    # Minimum over all three questions. An actual loss takes priority over ties.
    return np.sign((diagonal - best_other).min(axis=0))


def table_values(root, original, design):
    edges = verify_edges(root, original)
    programs = check_programs(design, edges)
    matrices = {(r['model'], r['cell'], r['receiver']): r for r in rows(root, 'matrix8.csv')
                if r['group']=='pooled' and r['edit']=='novel' and r['sample']=='all'
                and r['cell'] in ORDERS}
    counts = {(r['model'], r['cell'], r['receiver'], r['event']): int(r['count'])
              for r in rows(root, 'within8.csv') if r['group']=='pooled' and r['edit']=='novel'}
    assert len(matrices) == 12
    out = {}
    for model in MODELS:
        data = recompute(root, model, programs, edges)
        for di, design_name in enumerate(DESIGNS):
            for ci, cell in enumerate(ORDERS):
                key = (model, cell, design_name)
                pair = data[di, ci]
                categories = np.array([classify(D) for D in pair])
                for mi, metric in enumerate(('pp', 'logit')):
                    D = pair[mi]
                    K = ((D[1,1] - D[1,2]) + (D[2,2] - D[2,1])) / 2
                    for i, q in enumerate(ROLES):
                        for k, t in enumerate(ROLES):
                            ref = float(matrices[key][f'D{q}{t}_{metric}'])
                            assert abs(D[i,k].mean() - ref) < 1e-8
                    assert abs(K.mean()-float(matrices[key]['K_'+metric])) < 1e-8
                    row = dict(model=model, order=cell, receiver=design_name, metric=metric, n=432)
                    for name, level in zip(LABELS, (1, 0, -1)):
                        mask = categories[mi] == level
                        row[name] = int(mask.sum())
                        for other, val in zip(LABELS, (1, 0, -1)):
                            row[name+'_other_'+other] = int((mask & (categories[1-mi] == val)).sum())
                        assert row[name] == sum(row[name+'_other_'+other] for other in LABELS)
                    assert sum(row[name] for name in LABELS) == 432
                    if metric == 'pp':
                        assert counts[key+('all_three',)] == row['strict']
                        assert counts[key+('all_three_tied_or_better',)] == 432-row['any_reversal']
                    row['all_9_zero'] = int((D == 0).all((0,1)).sum())
                    failures = 432 - row['strict']
                    row['pct_ties_among_failures'] = (round(100*row['tied_no_reversal']/failures,3)
                                                       if failures else '')
                    row['K'] = round(K.mean(), 6)
                    # Omit complete programs across alphabets. Weight retained programs equally.
                    values = K.reshape(3, 3, 48).mean(axis=1)
                    for name, means in [('group', values.reshape(18, 8).mean(axis=1)),
                                        ('seed', values.mean(axis=1))]:
                        omit = (means.sum() - means) / (len(means) - 1)
                        row['omit_'+name+'_min'] = round(omit.min(), 6)
                        row['omit_'+name+'_max'] = round(omit.max(), 6)
                    # Paired order gap, evaluated with exactly the same omissions.
                    if ci == 0:
                        gap = pair[mi] - data[di, 1, mi]
                        comparison = (gap[1,1]-gap[1,2]+gap[2,2]-gap[2,1])/2
                        programs_diff = comparison.reshape(3,3,48).mean(axis=1)
                        row['QP_minus_PQ'] = round(comparison.mean(), 6)
                        for name, means in [('group', programs_diff.reshape(18,8).mean(axis=1)),
                                            ('seed', programs_diff.mean(axis=1))]:
                            omit = (means.sum()-means)/(len(means)-1)
                            row['gap_omit_'+name+'_min'] = round(omit.min(),6)
                            row['gap_omit_'+name+'_max'] = round(omit.max(),6)
                    out[key+(metric,)] = row
    assert len(out) == 24
    print('Checked all 24 mean matrices and rotation contrasts against matrix8.csv.')
    return out


def typeset(out):
    """Produce one table for the paired readouts and one for the omission checks."""
    def line(items):
        return ' & '.join(str(i) for i in items) + r'\\'

    def span(row, name):
        return f"{row['omit_'+name+'_min']:.2f}--{row['omit_'+name+'_max']:.2f}"

    strict, omit = [], []
    for model, label in MODELS.items():
        if strict:
            strict.append(r'\midrule')
            omit.append(r'\midrule')
        for panel in DESIGNS:
            for cell in ORDERS:
                w, m = [out[model, cell, panel, metric] for metric in ('pp', 'logit')]
                prefix = [label if panel=='F' and cell=='QP' else '', panel, cell]
                strict.append(line(prefix + [w[k] for k in LABELS] + [m[k] for k in LABELS] +
                                   [w['tied_no_reversal_other_strict'], w['any_reversal_other_strict']]))
                omit.append(line(prefix + [span(r, n) for r in (w,m) for n in ('group','seed')]))
    fixed = [out[model, 'PQ', 'F', 'pp'] for model in MODELS]
    gap = [out[model, 'QP', 'F', 'pp'] for model in MODELS]

    def triple(key, mode):
        values = [mode(row[key]) for row in fixed]
        return ', '.join(values[:2]) + ' and ' + values[2]

    trios = []
    for r in fixed:
        trios.append(f"{r['tied_no_reversal_other_strict']}/{r['tied_no_reversal']}")
    ranges = [f"{r['gap_omit_group_min']:.2f}--{r['gap_omit_group_max']:.2f}" for r in gap]
    seeds = [f"{r['gap_omit_seed_min']:.2f}--{r['gap_omit_seed_max']:.2f}" for r in gap]
    def joined(xs):
        return xs[0] + ', ' + xs[1] + ' and ' + xs[2]

    template = r"""\clearpage
\subsection{Ties, reversals and sensitivity to the sampled programs}
\label{rot:checks}

\lead{Two readouts on the same renderings.}
We decomposed the strict test in \tref{rot:within} after examining the order gap. We use the two unused replacement digits throughout. For one program in one alphabet, compute
\[
  g=\min_{i\in\{x,m,z\}}\left(D_{ii}-\max_{k\ne i} D_{ik}\right).
\]
The queried entry wins strictly on all three questions if $g>0$. A tie ($g=0$) means that it shares first place on at least one question and never loses. A reversal ($g<0$) means that another entry has a larger effect for at least one question, even if there is a tie on a different question. These comparisons concern contrasts between edits. A tie can occur even when every next-token choice is unique.

We evaluate $g$ first with the indicator that the inserted digit wins over the full vocabulary. We then repeat the entire calculation with the logit of that digit minus the logit of the correct digit. Both use the same donor assignments, questions and recipient edits. We compare unrounded values and use exact equality for ties. \tref{rot:strict} pairs the two classifications within each rendering.

\begin{table}[!htbp]
\centering\footnotesize
\caption{\textbf{Three-question outcomes by readout.} Each triplet gives counts out of 432 renderings per checkpoint, recipient design and order. The last two columns count strict margin wins among the renderings classified as ties or reversals by the winner criterion. F fixes both sets of tables and M preserves a one-to-one recipient mapping.}
\label{rot:strict}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrrrr@{}}
\toprule
& & & \multicolumn{3}{c}{Token winner} & \multicolumn{3}{c}{Logit margin} & \multicolumn{2}{c}{Strict by margin}\\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}
Model & Design & Order & Strict & Tie & Reversal & Strict & Tie & Reversal & From tie & From reversal\\
\midrule
@@STRICT@@
\bottomrule
\end{tabular*}
\end{table}
\FloatBarrier

With packages first ($PQ$) and fixed tables, ties account for @@FRACTIONS@@ of failures under the winner criterion in 27B, 4B and Llama, respectively. All nine winner effects are exactly zero on @@ZEROS@@ renderings. Among ties, the margin criterion gives strict wins on @@TRIOS@@ renderings. Thus a tie can conceal a preference for the queried entry. The remaining ties include cases where the margin comparison favors a different entry.

With exits first ($QP$), the margin comparison gives a strict win on all 432 renderings in each design and checkpoint. Reversing the order still reduces consistency when we use scores. This descriptive reanalysis concerns the direction of the effects at the selected sites. It does not establish a minimum size for a score difference or show that the model would return the correct answer.

\clearpage
\lead{Deleting groups and seeds.}
The three seed batches each contain six groups of eight programs. We recompute $K$ after omitting one whole group or one whole seed batch, keeping all three alphabets, all questions and both orders paired. The remaining 136 or 96 programs receive equal weight. These post hoc checks assess whether a small subset of the observed programs drives the contrast.

\begin{table}[!htbp]
\centering\footnotesize
\caption{\textbf{Range of $K$ after each omission.} The endpoints are the smallest and largest retained-sample means over 18 group deletions or three seed deletions. They are descriptive extrema. For the grouped bootstrap intervals on the full sample, see \tref{rot:primary}.}
\label{rot:omit}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrr@{}}
\toprule
& & & \multicolumn{2}{c}{Token winner (pp)} & \multicolumn{2}{c}{Margin (logit units)}\\
\cmidrule(lr){4-5}\cmidrule(l){6-7}
Model & Design & Order & Omit group & Omit seed & Omit group & Omit seed\\
\midrule
@@OMIT@@
\bottomrule
\end{tabular*}
\end{table}
\FloatBarrier

For fixed tables we also recomputed the paired difference $K_{QP}-K_{PQ}$ directly on each retained sample. The ranges for the winner criterion are @@GROUPGAP@@~pp when deleting one group, and @@SEEDGAP@@~pp when deleting one seed, in the same model order as \tref{rot:omit}. The ordering survives every deletion at these blocks. These comparisons cannot establish the order of effects at independently optimized sites.

\lead{Audit of the six donor comparisons.}
The inference files store outcomes for each donor separately. We independently enumerated the nonconstant triples in $\{t,w\}^3$. From each triple with two $t$ entries, we changed exactly one $t$ to $w$. The resulting edges, grouped by the coordinate changed, are
\[
\begin{array}{lll}
x & ttw\to wtw & twt\to wwt\\
m & ttw\to tww & wtt\to wwt\\
z & twt\to tww & wtt\to wtw .
\end{array}
\]
The script \texttt{nn4\_stats.py} verifies that these edges agree with the scoring indices and all 17,064 rows of the archived edge summaries, including overlapping subgroups. It regenerates the 144 programs from their seeds and checks their metadata against all 27 merged prediction files. In all $144\times6=864$ program--edge pairs, the package tables differ only at the intended coordinate, the counts of $t,w$ change from $(2,1)$ to $(1,2)$, and the exit table and all eight correct answers agree. Recomputing the pooled matrices directly from donor predictions reproduces every cell under both readouts, designs and orders in all three checkpoints.
\FloatBarrier
"""
    return (template.replace('@@STRICT@@', '\n'.join(strict)).replace('@@OMIT@@', '\n'.join(omit))
            .replace('@@FRACTIONS@@', triple('pct_ties_among_failures', lambda x: f'{x:.1f}'+r'\%'))
            .replace('@@ZEROS@@',triple('all_9_zero',str)).replace('@@TRIOS@@',joined(trios))
            .replace('@@GROUPGAP@@', joined(ranges)).replace('@@SEEDGAP@@', joined(seeds)))


def main():
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Extracted phase 8 directory or its results directory.')
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if (root/'results').is_dir():
        root = root/'results'
    if not (root/'rotate').is_dir():
        parser.error('Run combine8.py in the phase 8 directory first.')
    sys.path.insert(0, str(root.parent))
    import analyze8
    import design7
    out = table_values(root, analyze8, design7)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(next(iter(out.values()))), lineterminator='\n')
    writer.writeheader()
    writer.writerows(out.values())
    for filename, data in [('nn4_stats.csv', buffer.getvalue()), ('nn4_stats.tex', typeset(out))]:
        dest = args.out / filename
        if args.check:
            if dest.read_text(encoding='utf8') != data:
                raise RuntimeError(f'Regenerated contents differ from {dest.name}')
            print('Verified', dest.name)
        else:
            args.out.mkdir(exist_ok=True, parents=True)
            dest.write_text(data, encoding='utf8', newline='\n')
            print('Wrote', dest.name)


if __name__ == '__main__':
    main()
