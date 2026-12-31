"""Fixed-donor, paired recipient edits. NumPy only. Usage: python -B payload_stats.py [model]

Rows in results/payload_{model}.csv count oriented trials. A trial has one
donor held fixed and four recipient versions. 'old' uses the unedited Q,
'target' replaces Q[P'(x)] by d, 'off' writes the SAME d at an unrelated
address, and 'opposite' writes it at the other orientation's target.
The same addresses and the same scoring targets are used for every control
donor. 'A' transplants clean original states. 'intact' does no transplant,
so its layer/scope repeats and both of these controls share off across signs.

Primary estimator in percentage points, always using ALL oriented trials:
  100 * mean(1[old = room] * (1[target = d] - 1[off = d])).
Here room denotes Q[P'(x)] before the recipient edit. 'specific' requires
old = room, target = d and off = room. 'gain' and 'loss' are the discordant
counts for the primary estimator. 'marginal_pp' drops the old-response test.
'aligned_pp' replaces off by opposite in the primary estimator. Logits are
target-minus-off differences in d vs old room (or d vs original answer).
Only scores at the eight bare digit IDs contribute to these margins.
Columns starting with 'pair_' count program/rendering pairs (not oriented
trials), only where both signs are in the subset. 'pair_single_follow'
means exactly one orientation followed on target; 'pair_both_follow'
means both did. Control donors use the identical targets and definitions.

The baseline 'token' uses full-vocabulary winners. 'strict' is a sensitivity
check restricted to unique winners among eight exits. 'clean' requires
correct, unpatched full-vocabulary answers on the three edited recipients,
A and both cycle donors. 'clean_matched' also requires both unrelated donors.
No post-transplant selection is made in either subset.

results/payload_ci_{model}.csv gives paired, pointwise percentile intervals.
The rows cycle-unrelated and cycle-A subtract the corresponding control at
trial level, before resampling. Contrasts 'all-last' and 'next-fixed' are
within-trial changes. There is no new layer selection or multiplicity correction.
"""
import csv
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import inputs_phase as ip

ROOT = Path(__file__).resolve().parent / 'results'
FIXED = {'q27': 51, 'q4': 24, 'l8': 16}
SCOPES = ('last', 'rest', 'all')
DONORS = ('cycle', 'unrelated', 'P', 'Q', 'A', 'intact')
T_ORDER = ('A', 'plus', 'minus', 'plusO', 'minusO', 'plusP', 'minusP', 'plusQ', 'minusQ')
SIGN = ('plus', 'minus')


def write(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def decode(token, bare):
    hit = token[..., None] == bare
    return np.where(hit.any(-1), hit.argmax(-1), -1).astype(np.int8)


def strict(score):
    ties = (score == score.max(axis=-1, keepdims=True)).sum(-1) != 1
    return np.where(ties, -1, score.argmax(-1)).astype(np.int8)


def read_shard(model, seed, fam):
    """Align unpatched baselines and donor interventions on the same 256 programs."""
    path = ROOT.parent / 'data' / 'patch' / f'{model}_{seed}_{fam}.npz'
    p = ip.data(seed, 8, 'test')
    with np.load(path, allow_pickle=False) as f:
        assert tuple(f['scopes']) == SCOPES
        assert tuple(f['layers']) == tuple(range(FIXED[model]-1, FIXED[model]+3))
        if 'dataset' in f:
            assert f['dataset'].item() == ip.fingerprint(p)
        if 'T_keys' in f:
            assert tuple(f['T_keys']) == ('plusTarget', 'minusTarget', 'off')
        if 'T_donors' in f:
            assert tuple(f['T_donors']) == T_ORDER
        a_order = list(f['A_keys'])
        bare = f['bare']
        assert bare.shape == (8,) and len(set(bare)) == 8
        d, w = f['d'], f['w']
        trial = np.arange(256)
        exits = p['Q'][trial[:, None], p['P']]
        a, b, c, old_off = (exits[trial, k] for k in (p['x'], p['j'], p['u'], w))
        assert d.shape == (256,) and np.all((0 <= d) & (d < 8))
        assert np.all(np.diff(np.sort([a, b, c, old_off, d], axis=0), axis=0) > 0)
        loaded = {}
        for kind in ('base', 'patch'):
            for recipient in ('A', 'T'):
                name = recipient + '_' + kind
                token = f[name + '_token']
                score = f[name + '_score'][..., :8].astype(np.float64)
                assert score.shape == token.shape + (8,) and np.isfinite(score).all()
                loaded[name] = (decode(token, bare), strict(score), score)
        assert loaded['T_patch'][0].shape == (4, 3, 3, 9, 256)
        assert loaded['T_base'][0].shape == (3, 256)
        assert loaded['A_patch'][0].shape == (4, 3, len(a_order), 256)
    base = loaded['A_base'][0]
    pre = (base[[a_order.index(k) for k in T_ORDER]] == a)
    clean = pre[:3].all(0) & (loaded['T_base'][0] == a).all(0)
    masks = {'clean': clean, 'clean_matched': clean & pre[3:5].all(0)}
    out = []
    for i, room in enumerate((b, c)):
        names = [SIGN[i]+end for end in ('', 'O', 'P', 'Q')] + ['A']
        ia, it = [a_order.index(k) for k in names], [T_ORDER.index(k) for k in names]
        # Each output has axes [block, scope, donor, program, (candidate)].
        def responses(kind, recipient):
            if recipient is None:
                out5 = loaded['A_patch'][kind][:, :, ia]
                untouched = loaded['A_base'][kind][a_order.index('A')]
            else:
                out5 = loaded['T_patch'][kind][:, :, recipient][:, :, it]
                untouched = loaded['T_base'][kind][recipient]
            return np.concatenate([out5, np.broadcast_to(untouched, out5[:, :, :1].shape)], axis=2)

        recips = (None, i, 2, 1-i)
        data = {}
        for kind, tag in enumerate(('token', 'strict')):
            data[tag] = np.stack([responses(kind, j) for j in recips])
        # Margin changes of d relative to two distinct benchmarks.
        delta = responses(2, i) - responses(2, 2)
        def column(label):
            return np.take_along_axis(delta, label[None, None, None, :, None], axis=-1)[..., 0]
        data.update(logit_d_room=column(d)-column(room), logit_d_a=column(d)-column(a),
                    answer=a, room=room, rule=(c, b)[i], d=d, **masks)
        out.append(data)
    # Interleave signs within programs, preserving paired structure on disk.
    return {key: np.stack([v[key] for v in out], axis=-1).reshape(*out[0][key].shape[:-1], -1)
            for key in out[0]}


def read(model):
    parts = [read_shard(model, s, f) for s in ip.SEEDS for f in ip.FAM]
    return {k: np.concatenate([part[k] for part in parts], axis=-1) for k in parts[0]}


def measures(data, mode):
    old, target, off, opposite = data[mode]
    d, room, a = data['d'], data['room'], data['answer']
    valid, hit, other, reverse = old == room, target == d, off == d, opposite == d
    counts = dict(old_room=valid, old_rule=old == data['rule'], old_answer=old == a,
                  old_d=old == d, target_d=hit, off_d=other, opposite_d=reverse,
                  target_room=target == room, off_room=off == room,
                  target_answer=target == a, off_answer=off == a,
                  follow_target=valid & hit, follow_off=valid & other,
                  follow_opposite=valid & reverse, specific=valid & hit & (off == room),
                  gain=valid & hit & ~other, loss=valid & ~hit & other)
    def diff(x, y):
        return 100 * (x.astype(np.int16) - y)
    values = dict(primary_pp=diff(counts['gain'], counts['loss']),
                  marginal_pp=diff(hit, other),
                  aligned_pp=diff(counts['follow_target'], counts['follow_opposite']),
                  logit_d_room=data['logit_d_room'], logit_d_a=data['logit_d_a'])
    assert np.array_equal(values['primary_pp'], diff(counts['follow_target'], counts['follow_off']))
    assert np.all(counts['specific'] <= counts['gain'])
    return counts, values


def subsets(data):
    # Program order: three independent seeds, three renderings, 32 groups
    # of eight programs, two orientations. Only the 96 groups are resampled.
    s, f, _, o = np.indices((3, 3, 256, 2)).reshape(4, -1)
    masks = {'pooled': s >= 0, 'clean': data['clean'], 'clean_matched': data['clean_matched']}
    masks.update({name: f == i for i, name in enumerate(ip.FAM)})
    masks.update({f'seed{i}': s == i for i in ip.SEEDS})
    masks.update({f'seed{i}_{fam}': (s == i) & (f == j)
                  for i in ip.SEEDS for j, fam in enumerate(ip.FAM)})
    masks.update({name: o == i for i, name in enumerate(SIGN)})
    masks.update(d0=data['d'] == 0, d_nonzero=data['d'] != 0)
    return masks


def summarize(model, mode, masks, counts, values):
    layers = range(FIXED[model]-1, FIXED[model]+3)
    for name, mask in masks.items():
        n = int(mask.sum())
        if n == 0:
            continue
        raw = {key: x[..., mask].sum(axis=-1) for key, x in counts.items()}
        est = {key: x[..., mask].mean(axis=-1) for key, x in values.items()}
        paired = mask[::2] & mask[1::2]
        for key, label in (('follow_target', 'follow'), ('specific', 'specific')):
            x = counts[key]
            plus, minus = x[..., ::2], x[..., 1::2]
            raw['pair_both_' + label] = (paired & plus & minus).sum(axis=-1)
            raw['pair_single_' + label] = (paired & (plus ^ minus)).sum(axis=-1)
        for li, layer in enumerate(layers):
            for si, scope in enumerate(SCOPES):
                for di, donor in enumerate(DONORS):
                    ix = (li, si, di)
                    row = dict(model=model, mode=mode, subset=name, donor=donor, layer=layer,
                               scope=scope, n=n, pair_n=int(paired.sum()))
                    row.update({key: int(x[ix]) for key, x in raw.items()})
                    row.update({key: x[ix] for key, x in est.items()})
                    yield row


def weights():
    rng = np.random.default_rng(20261231)
    return np.hstack([rng.multinomial(32, np.full(32, 1/32), size=10000)
                      for _ in ip.SEEDS]).astype(float)


def group_sums(x):
    shape = x.shape[:-1]
    z = x.reshape(*shape, 3, 3, 32, 8, 2)
    return z.sum(axis=(-4, -2, -1)).reshape(*shape, 96).astype(float)


def intervals(model, mode, masks, counts, values, weights):
    layers = list(range(FIXED[model]-1, FIXED[model]+3))
    donors = DONORS + ('cycle-unrelated', 'cycle-A')
    stats = dict(values)
    for key in ('follow_target', 'follow_off', 'specific', 'old_room', 'target_d', 'off_d'):
        stats[key + '_pct'] = 100 * counts[key].astype(np.int16)
    if mode == 'strict':
        stats = {k: stats[k] for k in ('primary_pp', 'marginal_pp', 'specific_pct')}
    names = [(l, s, 'level') for l in layers for s in SCOPES]
    names += [(l, 'all-last', 'scope') for l in layers]
    names += [(f'{layers[2]}-{layers[1]}', s, 'next-fixed') for s in SCOPES]
    for sub in ('pooled', *ip.FAM, 'clean', 'clean_matched'):
        mask = masks[sub]
        if not mask.any():
            continue
        denom = group_sums(mask)
        denom_boot = weights @ denom
        valid = denom_boot > 0
        n_valid = int(valid.sum())
        for metric, x in stats.items():
            if sub.startswith('clean') and metric not in ('primary_pp', 'marginal_pp'):
                continue
            # Preserve pairing even on masked subsets. Each resample has its
            # own number of eligible observations, not an average of ratios.
            z = group_sums(x * mask)
            z = np.concatenate([z, z[:, :, :1] - z[:, :, [1, 4]]], axis=2)
            z = np.concatenate([z.reshape(12, len(donors), 96),
                                z[:, 2] - z[:, 0], z[2] - z[1]], axis=0)
            flat = z.reshape(-1, 96)
            center = flat.sum(axis=1) / denom.sum()
            boot = (weights @ flat.T)[valid] / denom_boot[valid, None]
            low, high = np.quantile(boot, (0.025, 0.975), axis=0)
            for j, (layer, scope, tag) in enumerate(names):
                for k, donor in enumerate(donors):
                    i = j*len(donors) + k
                    yield dict(model=model, mode=mode, subset=sub, donor=donor, layer=layer,
                               scope=scope, contrast=tag, measure=metric, n=int(denom.sum()),
                               draws=n_valid, mean=center[i], lo=low[i], hi=high[i])


def run(model):
    ROOT.mkdir(exist_ok=True)
    data = read(model)
    masks = subsets(data)
    w = weights()
    outcomes, ci = [], []
    for mode in ('token', 'strict'):
        counts, values = measures(data, mode)
        outcomes.extend(summarize(model, mode, masks, counts, values))
        ci.extend(intervals(model, mode, masks, counts, values, w))
    write(ROOT / f'payload_{model}.csv', outcomes)
    write(ROOT / f'payload_ci_{model}.csv', ci)
    def main(x):
        return (x['mode'], x['subset'], x['layer'], x['scope']) == (
            'token', 'pooled', FIXED[model], 'all')
    row, = [x for x in outcomes if main(x) and x['donor'] == 'cycle']
    effect, = [x for x in ci if main(x) and x['donor'] == 'cycle' and x['measure'] == 'primary_pp']
    assert abs(row['primary_pp'] - effect['mean']) < 1e-10
    print(f"{model} L{FIXED[model]} all, {row['n']} trials, {row['old_room']} old room hits. "
          f"Follow target/off = {row['follow_target']}/{row['follow_off']}, "
          f"specific = {row['specific']}, primary {effect['mean']:.3f} "
          f"[{effect['lo']:.3f}, {effect['hi']:.3f}] pp", flush=True)


if __name__ == '__main__':
    models = sys.argv[1:] or FIXED
    for name in models:
        if name not in FIXED:
            raise SystemExit('Expected q27, q4 or l8')
        run(name)
