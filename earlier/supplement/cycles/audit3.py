"""Independent, NumPy-only audit of the Qwen3.8-27B patch shards.

python -B audit3.py --design-only
python -B audit3.py [results] [--partial] [--reference PATH] [--require-exact]

Standard output contains one JSON object. Default mode needs all nine shards.
The reference directory is optional and should contain the phase-2 causal
shards. Report numerical drift separately from violated design invariants.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import inputs_phase as ip
import design

HERE = Path(__file__).resolve().parent
A = ('A', 'swap', 'rewrite', 'edit', 'other', 'swapO', 'plus', 'minus',
     'plusO', 'minusO', 'plusP', 'minusP', 'plusQ', 'minusQ')
C = ('C', 'U')
LAYERS = (50, 51, 52, 53)
SCOPES = ('last', 'rest', 'all')
B = 256
EXITS = np.arange(15, 23)
# Segmented prompt with the phase-2 tokenizer, SHA256 0997f410...7229b9f3.
# Explicit token IDs allow checking the *actual* inputs without Transformers.
ROOM_IDS = {
    'num': EXITS,
    'cn': np.array([97136, 95744, 96053, 95986, 96301, 96311, 96752, 96822]),
    'gr': np.array([18374, 49531, 57369, 82435, 29159, 149047, 40053, 85491]),
}


def check(test, message):
    if not test:
        raise ValueError(str(message))


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype='<i8').tobytes()).hexdigest()


def independent(seed):
    """Only the original programs are shared. Reconstruct each donor by hand."""
    data = ip.data(seed, 8, 'test')
    v = np.empty(B, dtype=int)
    rooms = {arm: np.empty((2, B, 8), dtype=int) for arm in A + C}
    target = {arm: np.empty(B, dtype=int) for arm in A + C}
    abc = np.empty((3, B), dtype=int)
    random = np.random.default_rng(308991 + seed)
    for i in range(B):
        p, q = data['P'][i], data['Q'][i]
        x, j, u = (int(data[k][i]) for k in 'xju')
        check(len({x, j, u}) == 3, 'anchors must be distinct')
        excluded = sorted(set(range(8)) - {x, j, u})
        v[i] = excluded[random.integers(5)]
        r, s, t, w = p[[x, j, u, v[i]]]
        a, b, c = q[[r, s, t]]
        abc[:, i] = a, b, c
        check(len({a, b, c}) == 3, 'hybrid predictions must differ')
        for key in ('P', 'Q', 'po', 'qo'):
            check(sorted(data[key][i]) == list(range(8)), key)
        # Map old rooms to new rooms, then assign the old exits at new keys.
        perms = {
            'rewrite': {r:s, s:r}, 'swapO': {t:s, s:t},
            'plus': {r:s, s:t, t:r}, 'minus': {r:t, t:s, s:r},
            'plusO': {w:s, s:t, t:w}, 'minusO': {w:t, t:s, s:w},
        }
        for arm in A + C:
            pp, qq = p.copy(), q.copy()
            name = arm.rstrip('PQ')
            if name in perms:
                moves = perms[name]
                for k in range(8):
                    if not arm.endswith('Q'):
                        pp[k] = moves.get(p[k], p[k])
                    if not arm.endswith('P'):
                        qq[moves.get(k, k)] = q[k]
                if name == arm:
                    check(np.array_equal(qq[pp], q[p]), arm + ' changes composition')
                    expect = {'plus': (b,c), 'minus': (c,b), 'rewrite': (b,b)}.get(arm, (a,a))
                    check((q[pp[x]], qq[p[x]]) == expect, arm + ' hybrid')
            elif arm == 'swap':
                pp[x], pp[j] = s, r
            elif arm == 'edit':
                qq[r] = (a + 1) % 8
            elif arm == 'other':
                pp[u] = s
            elif arm in C:
                pp[x] = s
                if arm == 'U':
                    pp[u] = r
                check(set(range(8)) - set(pp) == {r if arm == 'C' else t}, arm)
            rooms[arm][:, i] = pp, qq
            target[arm][i] = qq[pp[u if arm in C else x]]
    original_hash = ip.fingerprint(data)
    implemented, vv = design.make(data, seed)
    check(ip.fingerprint(data) == original_hash, 'mutated programs')
    check(np.array_equal(v, vv), 'fourth package mismatch')
    for arm in A + C:
        check(np.array_equal(rooms[arm], implemented[arm]), arm + ' table construction')
    return data, v, rooms, target, abc


def render(data, rooms, fam):
    """Rebuild 197-token prompts independently of Prompt and design.inputs."""
    header = [248045,846,198,11179,6129,369,303,264,2956,13,8618,2956,5533,449,4713,13,198]
    package = [12722,220,-1,369,303,2956,220,-1,13,198]
    room = [13601,220,-1,5533,4713,220,-1,13,198]
    suffix = [22365,4713,369,12244,310,6129,220,-1,30,3301,1132,279,4713,15262,13,
              248046,198,248045,74455,198,248068,271,248069,271,760,4087,369,220]
    seq = np.tile(header + package * 8 + room * 8 + suffix, (B, 1))
    ids = {}
    po, qo = data['po'], data['qo']
    seq[:, 19:90:10] = 32 + po
    seq[:, 99:163:9] = ROOM_IDS[fam][qo]
    for arm, changes in zip(A + C, (0,2,4,1,1,4,6,6,6,6,3,3,3,3,0,1)):
        p, q = rooms[arm]
        z = seq.copy()
        z[:, 24:95:10] = ROOM_IDS[fam][np.take_along_axis(p, po, axis=1)]
        z[:, 103:167:9] = EXITS[np.take_along_axis(q, qo, axis=1)]
        z[:, 176] = 32 + data['u' if arm in C else 'x']
        ids[arm] = z
        root = ids['C' if arm in C else 'A']
        check(z.shape == (B, 197) and (z >= 0).all(), 'prompt')
        check(np.array_equal(z[:, -28:], root[:, -28:]), arm + ' changed suffix')
        check(((z != root).sum(1) == changes).all(), arm + ' prompt edit count')
    return [digest(ids[k]) for k in A + C]


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def provenance(folder):
    meta = {}
    for name in ('provenance.json', 'complete.json'):
        path = folder/name
        if not path.is_file():
            continue
        run = json.loads(path.read_text(encoding='utf-8'))
        check(all(run[k] == value for k, value in meta.items()), 'run metadata disagreement')
        check(run['model'] == 'Qwen/Qwen3.8-27B' and run['batch'] == 64, 'model configuration')
        check(tuple(run['layers']) == LAYERS and tuple(run['scopes']) == SCOPES, 'run sites')
        check(tuple(run['arm_order']) == A+C, 'arm order')
        check(len(run['types']) == 64 and run['types'][50:52] ==
              ['linear_attention', 'full_attention'], 'L51/L52 architecture')
        for src, sha in run['hashes'].items():
            check(Path(src).name == src, 'invalid source filename')
            check(hashlib.sha256((HERE/src).read_bytes()).hexdigest() == sha, src)
        if 'portable_launcher_sha256' in run:
            check(hashlib.sha256((HERE/'go.sh').read_bytes()).hexdigest() == run['portable_launcher_sha256'], 'portable launcher')
        if name == 'complete.json':
            expected = {f'patch/q27_{seed}_{fam}.npz' for seed in range(3) for fam in ROOM_IDS}
            check(set(run['shards']) == expected, 'completion manifest')
        meta = run
    return meta


def validate(z, source, expected_ids):
    data, v, rooms, _, _ = source
    check(str(z['dataset']) == ip.fingerprint(data), 'dataset')
    check(np.array_equal(z['v'], v), 'fourth package')
    check(z['table_sha256'].tolist() == [digest(rooms[k]) for k in A+C], 'table hashes')
    check(z['ids_sha256'].tolist() == expected_ids, 'input hashes')
    check(np.array_equal(z['layers'], LAYERS) and np.array_equal(z['scopes'], SCOPES), 'sites')
    check(np.array_equal(z['bare'], EXITS) and np.array_equal(z['space'], [-1]*8), 'exit IDs')
    for keys in (A, C):
        root = keys[0] + '_'
        check(np.array_equal(z[root+'keys'], keys), root+'keys')
        for part in ('base', 'patch'):
            key = root + part + '_'
            tokens, scores = z[key+'token'], z[key+'score']
            dims = (() if part == 'base' else (4,3)) + (len(keys), B)
            check(tokens.shape == dims and scores.shape == dims+(16,), key+'shape')
            check(tokens.dtype.kind in 'iu' and (tokens >= 0).all(), key+'token IDs')
            check(np.isneginf(scores[..., 8:]).all(), key+'absent space labels')
            scores = scores[..., :8]
            check(np.isfinite(scores).all(), key+'nonfinite candidate')
            legal = (tokens >= EXITS[0]) & (tokens <= EXITS[-1])
            check(np.array_equal(tokens[legal], EXITS[scores[legal].argmax(-1)]),
                  key+'token vs highest legal logit')
        for kind in ('token', 'score'):
            null = z[root+'patch_'+kind][:,:,0]
            base = z[root+'base_'+kind][0]
            check((null == base).all(), root+'nonzero null '+kind)


def compare(z, old):
    for k in ('dataset', 'bare', 'space'):
        check(np.array_equal(z[k], old[k]), 'reference '+k)
    stats = {}
    for keys in (A[:5], C):
        root = keys[0]
        check(np.array_equal(old[root+'_keys'], keys), 'reference '+root)
        for part in ('base', 'patch'):
            key = root + '_' + part
            def aligned(k):
                now, then = z[key+'_'+k], old[key+'_'+k]
                if part == 'patch':
                    check(np.array_equal(old['layers'], LAYERS), 'archived reference blocks')
                    return now[:, 0, :len(keys)], then
                return now[:len(keys)], then
            new_t, old_t = aligned('token')
            new_s, old_s = aligned('score')
            check(new_s.shape == old_s.shape and new_t.shape == old_t.shape, key)
            check(np.array_equal(new_s[..., 8:], old_s[..., 8:]), key+'space')
            diff = np.abs(new_s[..., :8] - old_s[..., :8])
            stats[key] = dict(tokens=new_t.size, token_differences=int((new_t!=old_t).sum()),
                              logits=diff.size, logit_differences=int((diff!=0).sum()),
                              max_abs=float(diff.max()))
    return stats


def observations(z, source):
    """Decode P and Q by their distinct exits, never by overlap with donor tokens."""
    target, abc = source[3:]
    base, patch = {}, {}
    for keys in (A, C):
        root = keys[0] + '_'
        for i, arm in enumerate(keys):
            base[arm] = z[root+'base_token'][i] == EXITS[target[arm]]
            patch[arm] = z[root+'patch_token'][:,:,i]
    return base, patch, EXITS[abc]


def summarize(records):
    base, patch = {}, {}
    for arm in A+C:
        base[arm] = np.concatenate([obs[0][arm] for obs in records])
        patch[arm] = np.concatenate([obs[1][arm] for obs in records], axis=-1)
    a, b, c = np.concatenate([obs[2] for obs in records], axis=-1)
    clean = base['A'] & base['plus'] & base['minus']
    N = len(a)
    out = dict(renderings=N, direction_trials=2*N, clean_pairs=int(clean.sum()),
               intact_hits={k:int(v.sum()) for k,v in base.items()}, sites={})
    for li, layer in enumerate(LAYERS):
        for si, scope in enumerate(SCOPES):
            y = {arm:arr[li,si] for arm,arr in patch.items()}
            def hits(arm, goal):
                return int(np.count_nonzero(y[arm] == goal))
            def matrix(suffix):
                # Ordered categories: original, donor P hybrid, donor Q hybrid, other.
                def code(arm, p, q):
                    return np.select([y[arm]==a, y[arm]==p, y[arm]==q], [0,1,2], default=3)
                pair = 4*code('plus'+suffix, b, c) + code('minus'+suffix, c, b)
                return np.bincount(pair, minlength=16).reshape(4,4)
            m, mo = matrix(''), matrix('O')
            delta = m - mo
            p, q = (int(delta[k].sum()+delta[:,k].sum()) for k in (1,2))
            ctrl = dict(rewrite_changes=int((y['rewrite'] != y['A']).sum()),
                        rewrite_b=hits('rewrite', b), swap_b=hits('swap', b),
                        other_b=hits('other', b), swapO_b=hits('swapO', b),
                        edit_new=hits('edit', EXITS[(a-15+1)%8]),
                        CU_a=hits('U', a), C_a=hits('C', a), CU_c=hits('U', c),
                        P_only=hits('plusP', b)+hits('minusP', c),
                        Q_only=hits('plusQ', c)+hits('minusQ', b))
            out['sites'][f'L{layer}_{scope}'] = dict(
                plus_by_minus=m.tolist(), unrelated_plus_by_minus=mo.tolist(),
                P_hits=int(m[1].sum()+m[:,1].sum()), Q_hits=int(m[2].sum()+m[:,2].sum()),
                P_net_pp=100*p/(2*N), Q_net_pp=100*q/(2*N),
                P_minus_Q_net_pp=100*(p-q)/(2*N), controls=ctrl)
    return out


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('results', type=Path, nargs='?', default=HERE/'data')
    args.add_argument('--reference', type=Path)
    args.add_argument('--partial', action='store_true')
    args.add_argument('--require-exact', action='store_true')
    args.add_argument('--design-only', action='store_true')
    opt = args.parse_args()
    ref = opt.reference
    if ref is None:
        paths = [HERE/'reference'/'causal']
        ref = next((p for p in paths if p.is_dir()), None)
    check(not (opt.require_exact and ref is None), 'No phase-2 reference available')
    records, missing, references, programs = {}, [], {}, {}
    meta = {} if opt.design_only else provenance(opt.results)
    inputs = HERE/'inputs.json'
    manifest = json.loads(inputs.read_text(encoding='utf-8')) if inputs.is_file() else None
    for seed in range(3):
        source = independent(seed)
        programs[seed] = ip.fingerprint(source[0])
        for fam in ROOM_IDS:
            ids = render(source[0], source[2], fam)
            if manifest is not None:
                expected = manifest[f'{seed}_{fam}']
                check([expected[k] for k in A+C] == ids, f'preflight IDs {seed}_{fam}')
            if opt.design_only:
                continue
            fname = f'q27_{seed}_{fam}.npz'
            path = opt.results/'patch'/fname
            if not path.is_file():
                missing.append(fname)
                continue
            if 'shards' in meta:
                check(hashlib.sha256(path.read_bytes()).hexdigest() == meta['shards']['patch/'+fname],
                      'file digest '+fname)
            z = load(path)
            validate(z, source, ids)
            records[seed, fam] = observations(z, source)
            if ref is not None and (ref/fname).is_file():
                references[fname] = compare(z, load(ref/fname))
            elif opt.reference or opt.require_exact:
                raise FileNotFoundError(str(ref/fname))
    check(not missing or opt.partial, 'Missing shards '+str(missing))
    out = dict(design_only=opt.design_only, program_hashes=programs,
               preflight_ids_checked=9*B*len(A+C) if manifest is not None else 0,
               validated_shards=len(records), complete=len(records)==9, missing=missing)
    if records:
        exact = all(s['token_differences']==s['logit_differences']==0
                    for shard in references.values() for s in shard.values())
        check(not opt.require_exact or exact, 'phase-2 numerical differences')
        # Each identity replay was computed once and stored at three scopes.
        out.update(null_replays_exact=len(records)*B*4*2,
                   manifest_shards_verified=len(records) if 'shards' in meta else 0,
                   recorded_source_hashes_checked=sum((HERE/f).is_file() for f in meta.get('hashes', {})),
                   reference_shards=len(references), reference=references,
                   all_present_references_exact=exact if references else None,
                   matrix_order=['original','donor_P','donor_Q','other'],
                   pooled=summarize(list(records.values())))
        out['by_family'] = {f:summarize([obs for (_,fam),obs in records.items() if fam==f])
                            for f in ROOM_IDS if any(fam == f for _,fam in records)}
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
