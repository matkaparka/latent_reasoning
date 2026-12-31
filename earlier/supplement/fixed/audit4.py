"""Independent NumPy audit for the three-model replication and fixed donors.

python -B audit4.py --design-only
python -B audit4.py [data] [--partial]

Writes JSON to stdout. Default mode requires every shard. The audit builds
token IDs directly for each segmented template and counts outcomes from raw
full-vocabulary winners independently of both statistical analysis scripts.
"""
import argparse
from dataclasses import dataclass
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
T = ('plusTarget', 'minusTarget', 'off')
DONORS = ('A', 'plus', 'minus', 'plusO', 'minusO', 'plusP', 'minusP', 'plusQ', 'minusQ')
ARMS = A + C + T
SCOPES = ('last', 'rest', 'all')
LAYERS = {'q27': (50, 51, 52, 53), 'q4': (23, 24, 25, 26), 'l8': (15, 16, 17, 18)}
FAMILIES = ('num', 'cn', 'gr')
SEEDS = (0, 1, 2)
B = 256
EXITS = np.arange(15, 23)
OLD_ENTROPY = (931271, 931283, 931291)

# Independent token ID layouts for the three pinned tokenizer versions.
# The -1 entries denote slots in display order. Each data-bearing slot is
# exactly one ID for all three alphabets. No model or tokenizer files needed.
FORMATS = {
    'q27': (
        [248045,846,198,11179,6129,369,303,264,2956,13,8618,2956,5533,449,4713,13,198],
        [12722,220,-1,369,303,2956,220,-1,13,198],
        [13601,220,-1,5533,4713,220,-1,13,198],
        [22365,4713,369,12244,310,6129,220,-1,30,3301,1132,279,4713,15262,13,
         248046,198,248045,74455,198,248068,271,248069,271,760,4087,369,220],
        [97136,95744,96053,95986,96301,96311,96752,96822],
        [18374,49531,57369,82435,29159,149047,40053,85491]),
    'q4': (
        [151644,872,198,11510,6328,374,304,264,3054,13,8886,3054,5711,458,4869,624],
        [13100,220,-1,374,304,3054,220,-1,624],
        [14003,220,-1,5711,4869,220,-1,624],
        [23085,4869,374,12607,311,6328,220,-1,30,3411,1172,279,4869,15723,13,
         151645,198,151644,77091,198,151667,271,151668,271,785,4226,374,220],
        [99822,14777,40820,44991,63703,75108,99566,99612],
        [18945,51255,59374,85386,30143,145169,41424,88538]),
    'l8': (
        [128000,128006,882,128007,271,11769,6462,374,304,264,3130,13,9062,3130,5829,459,4974,627],
        [13401,220,-1,374,304,3130,220,-1,627],
        [14330,220,-1,5829,4974,220,-1,627],
        [23956,4974,374,12893,311,6462,220,-1,30,3494,1193,279,4974,16099,13,
         128009,128006,78191,128007,271,791,4320,374,220],
        [110260,15120,41920,46091,64803,76208,103070,103305],
        [19481,52355,60474,86486,31243,100644,42524,89638])
}


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype='<i8').tobytes()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def old_programs():
    """All phase 1–3 8-row tables, including discovery and calibration."""
    seen = set()
    for seed in OLD_ENTROPY:
        for part, size in (('dir', 64), ('cal', 64), ('test', B)):
            label = f'phase1-v1/{seed}/8/{part}/tables'
            key = int.from_bytes(hashlib.sha256(label.encode()).digest()[:16], 'little')
            draw = np.random.Generator(np.random.PCG64(key))
            for _ in range(size):
                while True:
                    row = np.array([draw.permutation(8) for _ in range(4)], dtype='u1').tobytes()
                    if row not in seen:
                        seen.add(row)
                        break
    return seen


@dataclass
class Source:
    data: dict
    aux: dict
    tables: dict
    answers: dict
    abc: np.ndarray


def render(src, model, fam):
    head, package, room, suffix, cn, gr = FORMATS[model]
    glyphs = np.asarray({'num': EXITS, 'cn': cn, 'gr': gr}[fam])
    template = np.array(head + 8*package + 8*room + suffix, dtype=np.int64)
    slots = np.flatnonzero(template == -1)
    pk, pv = slots[:16:2], slots[1:16:2]
    qk, qv = slots[16:32:2], slots[17:32:2]
    check(qv[-1] < len(template)-len(suffix) < slots[-1], 'suffix/table boundary')
    po, qo = src.data['po'], src.data['qo']
    ids = {}
    for arm, n_changes in zip(ARMS, (0,2,4,1,1,4,6,6,6,6,3,3,3,3,0,1,1,1,1)):
        p, q = src.tables[arm]
        z = np.tile(template, (B, 1))
        z[:, pk] = 32 + po
        z[:, pv] = glyphs[np.take_along_axis(p, po, axis=1)]
        z[:, qk] = glyphs[qo]
        z[:, qv] = EXITS[np.take_along_axis(q, qo, axis=1)]
        z[:, slots[-1]] = 32 + src.data['u' if arm in C else 'x']
        ids[arm] = z
        root = ids['C' if arm in C else 'A']
        check((z >= 0).all(), arm + ' unfilled slots')
        check(np.array_equal(z[:, -len(suffix):], root[:, -len(suffix):]), arm + ' changed suffix')
        check(((z != root).sum(1) == n_changes).all(), arm + ' changed ID count')
        if arm in T:
            check(((z[:, qv] != root[:, qv]).sum(1) == 1).all(), arm + ' Q-only edit')
    return {k: digest(ids[k]) for k in ARMS}

def independent(seed):
    """Rebuild each pair using scalar maps rather than vectorized row rolls."""
    data = ip.data(seed, 8, 'test')
    tables = {k: np.empty((2, B, 8), dtype=int) for k in ARMS}
    answers = {k: np.empty(B, dtype=int) for k in ARMS}
    aux = {k: np.empty(B, dtype=int) for k in 'vwzd'}
    abc = np.empty((3, B), dtype=int)
    gv, gw = np.random.default_rng(714301 + seed), np.random.default_rng(981103 + seed)
    for key in ('x', 'j', 'u'):
        check((np.sort(data[key].reshape(-1,8), axis=-1)==np.arange(8)).all(), 'anchor balance')
    for i in range(B):
        p, q = data['P'][i], data['Q'][i]
        x, j, u = (int(data[k][i]) for k in 'xju')
        check(len({x, j, u}) == 3, 'anchor collision')
        for k in ('P', 'Q', 'po', 'qo'):
            check(sorted(data[k][i]) == list(range(8)), 'invalid permutation: ' + k)
        remainder = sorted(set(range(8)) - {x,j,u})
        v = remainder.pop(gv.integers(5))
        w, z = gw.choice(remainder, size=2, replace=False)
        r, s, t, h, off, origin = p[[x,j,u,v,w,z]]
        a, b, c, d = q[[r,s,t,origin]]
        check(len({a,b,c,d,q[off],q[h]})==6, 'payload collision')
        abc[:,i] = a,b,c
        aux['v'][i], aux['w'][i], aux['z'][i], aux['d'][i] = v,w,z,d
        moves = {
            'rewrite': {r:s, s:r}, 'swapO': {s:t, t:s},
            'plus': {r:s, s:t, t:r}, 'minus': {r:t, t:s, s:r},
            'plusO': {h:s, s:t, t:h}, 'minusO': {h:t, t:s, s:h},
        }
        for arm in ARMS:
            pp, qq = p.copy(), q.copy()
            name = arm.rstrip('PQ')
            if name in moves:
                rename = moves[name]
                for k in range(8):
                    if not arm.endswith('Q'):
                        pp[k] = rename.get(p[k], p[k])
                    if not arm.endswith('P'):
                        qq[rename.get(k, k)] = q[k]
                if name == arm:
                    check(np.array_equal(qq[pp], q[p]), arm + ' changes composition')
                    goal = {'plus':(b,c), 'minus':(c,b), 'rewrite':(b,b)}.get(arm, (a,a))
                    check((q[pp[x]], qq[p[x]]) == goal, arm + ' wrong hybrid')
            elif arm == 'swap':
                pp[x], pp[j] = s,r
            elif arm == 'edit':
                qq[r] = (a+1)%8
            elif arm == 'other':
                pp[u] = s
            elif arm in C:
                pp[x] = s
                if arm == 'U':
                    pp[u] = r
                check(set(range(8)) - set(pp) == {r if arm=='C' else t}, arm)
            elif arm in T:
                key = (s,t,off)[T.index(arm)]
                qq[key] = d
                check(qq[r] == a and set(np.flatnonzero(qq==d))=={key,origin}, arm)
            else:
                check(arm=='A', arm)
            tables[arm][:, i] = pp, qq
            answers[arm][i] = qq[pp[u if arm in C else x]]
        for tag, recipient, old in [('plus', T[0], b), ('minus', T[1], c)]:
            key = tables[tag][0,i,x]
            check(tables[recipient][1,i,key]==d and tables[T[2]][1,i,key]==old, tag)
            check(answers[tag+'P'][i]==old and answers[tag+'Q'][i] in {b,c}-{old}, tag)
    fingerprint = ip.fingerprint(data)
    built, v = design.make(data, seed)
    extra, indices = design.target_tables(data, seed, v)
    built.update(extra)
    check(ip.fingerprint(data)==fingerprint, 'mutated programs')
    check(set(built)==set(ARMS), 'arm mismatch')
    for k in aux:
        check(np.array_equal(aux[k], indices[k]), k+' random draw')
    for k in ARMS:
        check(np.array_equal(tables[k], built[k]), k+' tables')
    return Source(data, aux, tables, answers, abc)


def sources():
    check(tuple(ip.ENTROPY)==(1847291,1847353,1847389), 'unexpected seeds')
    check(design.BLOCKS==LAYERS and design.SCOPES==SCOPES, 'fixed layer or scope changed')
    check((design.A_KEYS, design.C_KEYS, design.T_KEYS, design.T_DONORS)==(A,C,T,DONORS),
          'intervention order')
    result = {seed: independent(seed) for seed in SEEDS}
    old = {row[:16] for row in old_programs()}
    fresh = set()
    for src in result.values():
        for p, q in zip(src.data['P'], src.data['Q']):
            key = np.array([p,q], dtype='u1').tobytes()
            check(key not in old, 'reused P,Q from prior phases')
            check(key not in fresh, 'reused P,Q in this phase')
            fresh.add(key)
    return result


def validate(z, src, model, seed, fam, ids):
    check(str(z['dataset'])==ip.fingerprint(src.data), 'dataset')
    head, package, room, suffix = FORMATS[model][:4]
    check(z['tail']==len(suffix) and z['length']==len(head+8*package+8*room+suffix),
          'prompt length or suffix')
    check(z['seconds'].shape==(4,) and np.isfinite(z['seconds']).all() and
          (z['seconds']>0).all(), 'batch durations')
    check(z['gpus'].shape==(4,) and (z['gpus']>=0).all(), 'GPU indices')
    check(z['validated'].tolist()==[int(seed==0 and fam=='num'),0,0,0],
          'first-batch direct hook validation flag')
    for k in src.aux:
        check(np.array_equal(z[k], src.aux[k]), 'wrong row or value: '+k)
    check(z['ids_sha256'].tolist()==[ids[k] for k in ARMS], 'tokenized inputs')
    check(z['table_sha256'].tolist()==[digest(src.tables[k]) for k in ARMS], 'table hashes')
    for k, labels in [('A_keys', A), ('C_keys', C), ('T_keys', T), ('T_donors', DONORS),
                      ('layers', LAYERS[model]), ('scopes', SCOPES), ('bare', EXITS),
                      ('space', [-1]*8)]:
        check(np.array_equal(z[k], labels), k)
    dims = {
        'A_base': (len(A), B), 'A_patch': (4,3,len(A),B),
        'C_base': (len(C), B), 'C_patch': (4,3,len(C),B),
        'T_base': (len(T), B), 'T_patch': (4,3,len(T),len(DONORS),B),
        'T_null': (4,len(T),B)
    }
    for k, shape in dims.items():
        y, s = z[k+'_token'], z[k+'_score']
        check(y.shape==shape and s.shape==shape+(16,), k+' shape')
        check(y.dtype.kind in 'iu' and (y>=0).all(), k+' token ID')
        check(np.isneginf(s[...,8:]).all(), k+' absent leading-space spellings')
        s = s[...,:8]
        check(s.dtype.kind=='f' and np.isfinite(s).all(), k+' invalid candidate score')
        legal = (y>=EXITS[0]) & (y<=EXITS[-1])
        check(np.array_equal(y[legal], EXITS[s[legal].argmax(-1)]), k+' winner vs scores')
    for kind in ('token', 'score'):
        for root in ('A', 'C'):
            identity = z[root+'_patch_'+kind][:,:,0]
            check((identity==z[root+'_base_'+kind][0]).all(), root+' nonzero replay '+kind)
        check((z['T_null_'+kind]==z['T_base_'+kind]).all(), 'T nonzero replay '+kind)


def winners(z, src):
    """Keep token IDs only. A non-digit prediction is always a miss."""
    bases, patches = {}, {}
    for root, arm_names in (('A',A), ('C',C), ('T',T)):
        for i, arm in enumerate(arm_names):
            bases[arm] = z[root+'_base_token'][i]
            patches[arm] = z[root+'_patch_token'][:,:,i]
    return dict(base=bases, patch=patches, answers={k:EXITS[v] for k,v in src.answers.items()},
                goals=dict(a=EXITS[src.abc[0]], b=EXITS[src.abc[1]], c=EXITS[src.abc[2]],
                           d=EXITS[src.aux['d']]))


def count(x):
    return int(np.count_nonzero(x))


def site(y, base, goals):
    a,b,c,d = (goals[k] for k in 'abcd')
    n = len(a)*2
    def cycle(postfix):
        def codes(tag, p, q):
            output = y[tag+postfix]
            return np.select([output==a,output==p,output==q], [0,1,2], default=3)
        joint = 4*codes('plus',b,c)+codes('minus',c,b)
        mat = np.bincount(joint, minlength=16).reshape(4,4)
        totals = [int(mat[k].sum()+mat[:,k].sum()) for k in range(4)]
        return dict(matrix=mat.tolist(), original=totals[0], room=totals[1],
                    rule=totals[2], other=totals[3])
    test, control = cycle(''), cycle('O')
    p = test['room'] - control['room']
    q = test['rule'] - control['rule']

    # Each trial must use the same input donor on A, target-edited Q and
    # off-edited Q. The original (before editing) hit is *not* a filter on n.
    def tracking(postfix):
        bins = np.zeros(8, dtype=int)
        stable = 0
        for i, (sign, old) in enumerate((('plus',b),('minus',c))):
            if postfix=='intact':
                before, target, off = base['A'], base[T[i]], base['off']
            else:
                tag = 'A' if postfix=='A' else sign+postfix
                j = DONORS.index(tag)
                before, target, off = y[tag], y[T[i]][j], y['off'][j]
            # Binary cells: old room correct (4), target d (2), off d (1).
            code = 4*(before==old)+2*(target==d)+(off==d)
            bins += np.bincount(code, minlength=8)
            stable += count((before==old) & (target==d) & (off==old))
        check(bins.sum()==n, 'pair count')
        joint_t, joint_o = int(bins[6]+bins[7]), int(bins[5]+bins[7])
        target_d, off_d = int(bins[[2,3,6,7]].sum()), int(bins[1::2].sum())
        return dict(cells=bins.tolist(), before_room=int(bins[4:].sum()),
                    target_d=target_d, off_d=off_d, marginal_pp=100*(target_d-off_d)/n,
                    target_joint=joint_t, off_joint=joint_o, stable_off=stable,
                    strict_pp=100*(joint_t-joint_o)/n)
    payload = {label:tracking(s) for label,s in (
        ('cycle',''), ('unrelated','O'), ('P_only','P'), ('Q_only','Q'),
        ('A_donor','A'), ('intact','intact'))}
    check(payload['cycle']['before_room']==test['room'] and
          payload['unrelated']['before_room']==control['room'], 'misaligned donors')
    ctrl = dict(P_only=count(y['plusP']==b)+count(y['minusP']==c),
                Q_only=count(y['plusQ']==c)+count(y['minusQ']==b),
                rewrite_b=count(y['rewrite']==b), swap_b=count(y['swap']==b),
                other_b=count(y['other']==b), swapO_b=count(y['swapO']==b),
                edit_new=count(y['edit']==EXITS[(a-EXITS[0]+1)%8]),
                C_a=count(y['C']==a), CU_a=count(y['U']==a), CU_c=count(y['U']==c))
    return dict(P_minus_Q_net_pp=100*(p-q)/n, P_hits=test['room'], Q_hits=test['rule'],
                D_pp=100*(p-q)/n, strict_pp=payload['cycle']['strict_pp'],
                test=test, unrelated=control, controls=ctrl, payload=payload)


def summarize(records, model, primary_only=False):
    def stack(name):
        return {k:np.concatenate([r[name][k] for r in records], axis=-1) for k in records[0][name]}
    base, patch, answers, goals = map(stack, ('base','patch','answers','goals'))
    correct = {k:v==answers[k] for k,v in base.items()}
    clean = correct['A'] & correct['plus'] & correct['minus']
    n = len(goals['a'])
    out = dict(renderings=n, direction_trials=2*n, intact_hits={k:count(v) for k,v in correct.items()},
               clean_pairs=count(clean), sites={})
    for li, layer in enumerate(LAYERS[model]):
        for si, scope in enumerate(SCOPES):
            if primary_only and (li, si)!=(1,2):
                continue
            y = {arm:m[li,si] for arm,m in patch.items()}
            out['sites'][f'L{layer}_{scope}'] = site(y, base, goals)
    return out

def audit(folder, partial=False, design_only=False):
    src = sources()
    keys = {(m,s,f): f'{m}_{s}_{f}' for m in LAYERS for s in SEEDS for f in FAMILIES}
    manifest = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    check(set(manifest)==set(keys.values()), 'preflight input manifest')
    expected = {'patch/'+name+'.npz' for name in keys.values()}
    files, hashes_checked = {}, []
    workers = set()
    if not design_only:
        complete = folder/'complete.json'
        if complete.is_file():
            meta = json.loads(complete.read_text(encoding='utf-8'))
            files = meta['shards']
            check(set(files)==expected, 'completion manifest')
            for name, expected_hash in meta['hashes'].items():
                check(Path(name).name==name, 'unexpected source path')
                if (HERE/name).is_file():
                    check(sha(HERE/name)==expected_hash, 'source digest: '+name)
                    hashes_checked.append(name)
            for item in meta['workers']:
                m = item['model']
                check(item['batch']==64 and tuple(item['layers'])==LAYERS[m], 'worker configuration')
                check(item['tail']==len(FORMATS[m][3]), 'worker suffix')
                workers.add((m, int(item['gpu'])))
        else:
            check(partial, 'Missing '+str(complete))
        extras = {p.relative_to(folder).as_posix() for p in (folder/'patch').glob('*.npz')} - expected
        check(not extras, 'unexpected shards '+str(sorted(extras)))
    missing, records = [], {}
    for (model,seed,fam), name in keys.items():
        batch = src[seed]
        ids = render(batch, model, fam)
        check(ids==manifest[name], 'preflight token mismatch: '+name)
        if design_only:
            continue
        f = 'patch/'+name+'.npz'
        path = folder/f
        if not path.is_file():
            missing.append(f)
            continue
        if files:
            check(sha(path)==files[f], 'file digest: '+f)
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        try:
            validate(arrays, batch, model, seed, fam, ids)
            if files:
                check(all((model,int(device)) in workers for device in arrays['gpus']),
                      'unknown worker')
        except (KeyError, ValueError) as exc:
            raise ValueError(f'{name}: {exc}') from exc
        records[model,seed,fam] = winners(arrays, batch)
    check(not missing or partial, 'missing shards: '+str(missing))
    out = dict(design_only=design_only,
               program_hashes={k:ip.fingerprint(v.data) for k,v in src.items()},
               seeds=ip.ENTROPY, unique_pair_count=B*len(src), prior_PQ_collisions=0,
               preflight_ids_checked=len(keys)*B*len(ARMS),
               validated_shards=len(records), missing=missing,
               manifest_shards_verified=len(records) if files else 0,
               source_hashes_checked=sorted(hashes_checked),
               complete=len(records)==len(expected) and bool(files),
               null_replays_exact=len(records)*B*4*(2+len(T)),
               matrix_order=['original','donor_P','donor_Q','other'],
               matrix_axes=['plus','minus'],
               payload_cell_index='4*before_room + 2*target_d + off_d',
               models={})
    for model in LAYERS:
        subset = {(s,f):v for (m,s,f),v in records.items() if model==m}
        if not subset:
            continue
        pooled = summarize(list(subset.values()), model)
        selected = 'L'+str(LAYERS[model][1])+'_all'
        main = pooled['sites'][selected]
        part = dict(shards=len(subset), primary_site=selected, D_pp=main['D_pp'],
                    strict_pp=main['strict_pp'], pooled=pooled)
        for k, axis, labels in [('by_family',1,FAMILIES),('by_seed',0,SEEDS)]:
            part[k] = {}
            for tag in labels:
                rows = [v for key,v in subset.items() if key[axis]==tag]
                if rows:
                    part[k][tag] = summarize(rows, model, primary_only=True)
        out['models'][model] = part
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path, nargs='?', default=HERE/'data')
    p.add_argument('--partial', action='store_true')
    p.add_argument('--design-only', action='store_true')
    args = p.parse_args()
    result = audit(args.results, args.partial, args.design_only)
    print(json.dumps(result, indent=1, allow_nan=False))


if __name__=='__main__':
    main()
