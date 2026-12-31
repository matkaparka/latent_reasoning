"""Independent CPU audit of the two new interventions.

Run python -B audit5.py --design-only before inference. The complete audit
with python -B audit5.py [results] writes results/audit.json. Partial
checks with --partial write to stdout only. Use --compare after analysis5.py
to compare full-vocabulary counts, contrasts and intervals with the CSVs. No network, model, or tokenizer.
Rebuild PCG64 data, semantics and token layouts without the inference routines.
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
SEEDS = (2750207, 2750239, 2750281)
EARLIER = ((931271, 931283, 931291), (1847291, 1847353, 1847389))
FAMILIES = ('num','cn','gr')
BLOCKS = {'q27':(51,52,51), 'q4':(24,25,24), 'l8':(16,17,16)}
DONORS = ('A','plus','minus','plusO','minusO','plusP','minusP',
          'plusQ','minusQ','tiePlus','tieMinus','tiePlusO','tieMinusO')
EDITS = ('d_t','d_w','d_o','d1_t','d1_w','d1_o','d2_t','d2_w','d2_o')
RECS = ('A',) + EDITS
ARMS = DONORS + EDITS
INPUTS = ARMS + tuple('rev_'+k for k in ARMS)
N = 256
DIGITS = np.arange(15,25)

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


def rng(entropy, stream):
    label = f'phase1-v1/{entropy}/8/{stream}'.encode()
    seed = int.from_bytes(hashlib.sha256(label).digest()[:16], 'little')
    return np.random.Generator(np.random.PCG64(seed))


def programs(entropies):
    seen = set()
    for entropy in entropies:
        for split, size in [('dir',64), ('cal',64), ('test',N)]:
            generator = rng(entropy, split+'/tables')
            for _ in range(size):
                while True:
                    row = np.asarray([generator.permutation(8) for _ in range(4)])
                    key = row.astype(np.uint8).tobytes()
                    if key not in seen:
                        seen.add(key)
                        yield entropy, split, row
                        break


def anchors(entropy):
    # Exactly one observation for each role and package per group.
    gen = rng(entropy,'test/xju')
    roles = []
    for _ in range(N//8):
        names, offsets = gen.permutation(8), gen.permutation(8)
        first, second = gen.permutation(np.arange(1,8))[:2]
        roles += [[names[i],names[(i+first)%8],names[(i+second)%8]] for i in offsets]
    return np.asarray(roles)


@dataclass
class Source:
    data: dict
    tables: dict
    aux: dict
    answers: np.ndarray


def batch(seed, raw):
    entropy = SEEDS[seed]
    gen = rng(entropy,'five-roles')
    books = rng(entropy,'five-book')
    data = ip.data(seed,8,'test')
    for col,k in enumerate(('P','Q','po','qo')):
        check(np.array_equal(raw[:,col], data[k]), k+' generation')
    xyz = anchors(entropy)
    for col,k in enumerate('xju'):
        check(np.array_equal(xyz[:,col],data[k]),'role assignment: '+k)
        check((np.sort(xyz[:,col].reshape(-1,8),1)==np.arange(8)).all(),k+' balance')

    tables = {k:np.empty((2,N,8), dtype=int) for k in ARMS}
    answers = np.empty((len(ARMS),N),dtype=int)
    aux = {k:np.empty(N,dtype=int) for k in 'a b c d d1 d2 v m e z r t w o'.split()}
    aux['book'] = np.empty((N,10),dtype=int)
    for i, (x,j,u) in enumerate(xyz):
        rest = sorted(set(range(8))-{x,j,u})
        check(len(rest)==5,'role collision')
        v,m,e,z = gen.permutation(rest)[:4]
        book = books.permutation(10)
        p = raw[i,0].copy()
        q = book[raw[i,1]]
        r,t,w,s,n,o,origin = p[[x,j,u,v,m,e,z]]
        a,b,c,d = q[[r,t,w,origin]]
        d1,d2 = book[-2:]
        check(len({a,b,c,d,d1,d2,q[o],q[s],q[n]})==9, 'exit collision')
        for k,value in zip(aux,(a,b,c,d,d1,d2,v,m,e,z,r,t,w,o,book)):
            aux[k][i] = value
        tables['A'][:,i] = p,q

        # Derive donor tables from source-to-target room relabelings.
        for key, src, dst, alt in (('plus',r,t,w), ('minus',r,w,t),
                                   ('plusO',s,t,w), ('minusO',s,w,t)):
            names = {src:dst,dst:alt,alt:src}
            pp = np.asarray([names.get(room,room) for room in p])
            qq = np.empty_like(q)
            for room in range(8):
                qq[names.get(room,room)] = q[room]
            tables[key][:,i] = pp,qq
            check(np.array_equal(qq[pp],q[p]), key+' altered answer')
            check((q[pp[x]],qq[r])==((a,a) if key.endswith('O') else (q[dst],q[alt])),
                  key+' hybrid predictions')
            if not key.endswith('O'):
                tables[key+'P'][:,i] = pp,q
                tables[key+'Q'][:,i] = p,qq

        # Construct each tie donor via the desired new composition, not by
        # modifying Q directly. The two assignments must induce identical Q.
        for suffix, one, other in [('',x,v), ('O',v,m)]:
            desired = q[p].copy()
            desired[other] = desired[one]
            pair = []
            for tag, first, last in [('tiePlus',t,w), ('tieMinus',w,t)]:
                pp = p.copy()
                pp[j], pp[u] = p[one], p[other]
                pp[one], pp[other] = first,last
                check(np.array_equal(np.sort(pp),np.arange(8)),tag+' P permutation')
                qq = desired[np.argsort(pp)]
                check(set(np.flatnonzero(qq==desired[one]))=={t,w},tag+' tied keys')
                check(len(set(qq))==7 and (pp!=p).sum()==4 and (qq!=q).sum()==4,
                      tag+' edit distance')
                check(np.array_equal(qq[pp],desired) and qq[pp[x]]==a,tag+' composition')
                check(pp[x]==(r if suffix else first),tag+' query room')
                tables[tag+suffix][:,i] = pp,qq
                pair.append((pp,qq))
            check(set(np.flatnonzero(pair[0][0]!=pair[1][0]))=={one,other}, 'P difference')
            check(np.array_equal(pair[0][1],pair[1][1]), 'tie donors no longer share Q')

        for kind, value in [('d',d), ('d1',d1), ('d2',d2)]:
            for address, key in [('t',t), ('w',w), ('o',o)]:
                qq = q.copy()
                qq[key] = value
                places = set(np.flatnonzero(qq==value))
                check(places==({origin,key} if kind=='d' else {key}),kind+' occurrence')
                check(len(set(qq))==(7 if kind=='d' else 8) and qq[r]==a,kind+' injectivity')
                check(q[key] not in qq,kind+' replaced old value')
                tables[kind+'_'+address][:,i] = p,qq
        for ix,arm in enumerate(ARMS):
            pp,qq = tables[arm][:,i]
            answers[ix,i] = qq[pp[x]]
            if arm in DONORS:
                check(d1 not in qq and d2 not in qq, 'novel label in donor')
        check(np.array_equal(answers[:,i], [a]*5+[b,c,c,b]+[a]*13), 'literal outputs')

    before = ip.fingerprint(data)
    built,indices = design.make(data,seed)
    check(ip.fingerprint(data)==before, 'inputs mutated')
    check(set(tables)==set(built) and set(aux)==set(indices), 'table or metadata order')
    for k in aux:
        check(np.array_equal(aux[k],indices[k]), 'auxiliary variable '+k)
    for k in tables:
        check(np.array_equal(tables[k],built[k]), 'logical tables: '+k)
    return Source(data,tables,aux,answers)


def key(p,q):
    return np.asarray([p,q],dtype='u1').tobytes()


def sources():
    check(tuple(ip.ENTROPY)==SEEDS and design.BLOCKS==BLOCKS, 'seeds and blocks')
    check((design.DONORS,design.RECS,design.KEYS0,design.INPUTS)==(DONORS,RECS,ARMS,INPUTS),
          'inference arm order')
    prior = [set(key(*arr[:2]) for _,split,arr in programs(group)
                 if i==0 or split=='test') for i,group in enumerate(EARLIER)]
    check([len(g) for g in prior]==[1152,768] and prior[0].isdisjoint(prior[1]),
          'earlier cohort mismatch')
    old = prior[0] | prior[1]
    raw = {e:[] for e in SEEDS}
    for entropy,split,table in programs(SEEDS):
        if split=='test':
            raw[entropy].append(table)
    batches = {i:batch(i,np.stack(raw[e])) for i,e in enumerate(SEEDS)}
    keys = {key(p,q) for data in raw.values() for p,q,_,_ in data}
    displayed = {key(p,q) for src in batches.values() for p,q in zip(*src.tables['A'])}
    for vals in [keys,displayed]:
        check(len(vals)==3*N and not vals & old,'fresh tables overlap earlier cohort')
    return batches


def render(src,model,family):
    head, pkg, room, suffix, cn, gr = FORMATS[model]
    glyph = np.asarray({'num': DIGITS[:8], 'cn': cn, 'gr': gr}[family])
    po,qo = src.data['po'],src.data['qo']
    count = [0]+4*[6]+4*[3]+4*[8]+9*[1]
    hashes = {}
    for reverse in [False,True]:
        order = (8*room + 8*pkg) if reverse else (8*pkg + 8*room)
        template = np.array(head + order + suffix,dtype=np.int64)
        slots = np.flatnonzero(template==-1)
        pstart, qstart = (16,0) if reverse else (0,16)
        pk, pv = slots[pstart:pstart+16].reshape(8,2).T
        qk, qv = slots[qstart:qstart+16].reshape(8,2).T
        check(slots[-2] < len(template)-len(suffix) < slots[-1], 'suffix boundary')
        for arm,delta in zip(ARMS,count):
            p,q = src.tables[arm]
            ids = np.tile(template,(N,1))
            ids[:,pk] = 32 + po
            ids[:,pv] = glyph[np.take_along_axis(p,po,axis=1)]
            ids[:,qk] = glyph[qo]
            ids[:,qv] = DIGITS[np.take_along_axis(q,qo,axis=1)]
            ids[:,slots[-1]] = 32 + src.data['x']
            if arm=='A':
                base = ids
            check((ids>=0).all() and ((ids!=base).sum(1)==delta).all(),arm+' token changes')
            check(np.array_equal(ids[:,-len(suffix):],base[:,-len(suffix):]),arm+' suffix')
            if arm in EDITS:
                check(((ids[:,qv]!=base[:,qv]).sum(1)==1).all(), arm+' Q token change')
            hashes[('rev_' if reverse else '')+arm] = digest(ids)
    return hashes
def validate(z, src, model, seed, fam, ids):
    check(str(z['dataset'])==ip.fingerprint(src.data),'dataset fingerprint')
    head, pkg, room, suffix, *_ = FORMATS[model]
    check(int(z['tail'])==len(suffix) and
          int(z['length'])==len(head+8*pkg+8*room+suffix), 'length or suffix')
    check(np.array_equal(z['bare'],DIGITS) and
          np.array_equal(z['space'],-np.ones(10)), 'unexpected token mapping')
    check(tuple(z['layers'])==BLOCKS[model] and tuple(z['donors'])==DONORS and
          tuple(z['recipients'])==RECS, 'shard labels')
    check(tuple(z['ids_sha256'])==tuple(ids[k] for k in INPUTS), 'input digest')
    check(tuple(z['table_sha256'])==tuple(digest(src.tables[k]) for k in ARMS),
          'table digest')
    for k in src.aux:
        check(np.array_equal(z[k],src.aux[k]),k+' mismatch')
    check(np.array_equal(z['validated'],[int(seed==0 and fam=='num'),0,0,0]),
          'direct forward hook validation flags')
    check(z['gpus'].shape==(4,) and (z['gpus']>=0).all(), 'device indices')
    check(z['seconds'].shape==(4,) and np.isfinite(z['seconds']).all()
          and (z['seconds']>0).all(), 'batch durations')
    for k, shape in [('Y',(3,10,13,N)), ('base',(2,22,N)), ('null',(3,10,N))]:
        y, s = z[k+'_token'], z[k+'_score']
        check(y.shape==shape and s.shape==shape+(10,), k+' shape')
        check(y.dtype.kind in 'iu' and (y>=0).all(), k+' invalid token')
        check(s.dtype.kind=='f' and np.isfinite(s).all(), k+' invalid digit logits')
        legal = (y>=DIGITS[0]) & (y<=DIGITS[-1])
        check(np.array_equal(y[legal],DIGITS[s[legal].argmax(-1)]),
              k+' digit winner disagrees with digit logits')
    # Test in both layouts and at all depths. Compare exact replayed outputs
    # to ordinary forward passes. Only the unedited A/A pair is self-patched.
    for k in ('token','score'):
        for site,layout in enumerate([0,0,1]):
            base = z['base_'+k][layout]
            null = z['null_'+k][site]
            check(np.array_equal(null,base[[ARMS.index(v) for v in RECS]]),
                  'recipient identity replay '+k)
            check(np.array_equal(z['Y_'+k][site,0,0],base[0]), 'original replay '+k)


# Each contrast references the room indicated by the corresponding ordinary
# or tied cycle. The original and intact conditions are invariant to the sign.
PAIRS = {'cycle':('plus','minus'), 'unrelated':('plusO','minusO'),
         'p_only':('plusP','minusP'), 'q_only':('plusQ','minusQ'),
         'tie':('tiePlus','tieMinus'), 'tie_unrelated':('tiePlusO','tieMinusO'),
         'original':('A','A'), 'intact':('A','A')}
KINDS = {'duplicate':('d',), 'novel':('d1','d2')}
SITES = ('primary','next','reversed')


def recount(z,src):
    """Compute per-program contributions independently from archived winners."""
    result = {}
    a,b,c = (src.aux[v] for v in ('a','b','c'))
    for site,layout in enumerate([0,0,1]):
        base = z['base_token'][layout]
        correct = base == DIGITS[src.answers]
        result[site,'base'] = correct.astype(np.int64)
        for kind,labels in KINDS.items():
            for label,donors in PAIRS.items():
                counts = {}
                def add(k,v):
                    # Use float64 for scores, int64 for hit counts.
                    a = np.asarray(v)
                    if k not in counts:
                        counts[k] = np.zeros(N,dtype='f8' if a.dtype.kind=='f' else 'i8')
                    counts[k] += a
                clean = correct[0].copy()
                for key in (*donors,*(d+'_'+k for d in labels for k in 'two')):
                    clean &= correct[ARMS.index(key)]
                for donor,old,opp,i,j in zip(donors,(b,c),(c,b),('t','w'),('w','t')):
                    def get(rec):
                        if label=='intact':
                            loc = (layout,ARMS.index(rec))
                            prefix = 'base_'
                        else:
                            loc = (site,RECS.index(rec),DONORS.index(donor))
                            prefix = 'Y_'
                        return z[prefix+'token'][loc],z[prefix+'score'][loc].astype('f8')
                    before = get('A')[0]
                    old_hit = before==DIGITS[old]
                    add('old_hits',old_hit)
                    add('other_room_hits',before==DIGITS[opp])
                    add('original_hits',before==DIGITS[a])
                    add('trials',1)
                    together = {}
                    for repl in labels:
                        d = src.aux[repl]
                        values = {}
                        for address,role in [(i,'target'),(j,'opposite'),('o','off')]:
                            win,logits = get(repl+'_'+address)
                            hit = win==DIGITS[d]
                            add(role,hit)
                            add('strict_'+role,old_hit&hit)
                            add('denominator',int(role=='target'))
                            together[role] = together.get(role,True) & hit
                            ix = np.arange(N)
                            values[role] = (hit,logits[ix,d],logits[ix,a],win)
                        target, opposite, off = (values[k] for k in ['target','opposite','off'])
                        add('specific',old_hit & target[0] & (off[3]==DIGITS[old]))
                        add('replacement',target[1]-opposite[1])
                        add('gold',target[2]-opposite[2])
                        add('margin',(target[1]-target[2])-(opposite[1]-opposite[2]))
                        add('margin_off',(target[1]-target[2])-(off[1]-off[2]))
                        add('clean_n',clean)
                        add('clean_target',clean & target[0])
                        add('clean_opposite',clean & opposite[0])
                    if len(labels)==2:
                        for role,hit in together.items():
                            add('both_'+role,hit)
                check(np.array_equal(counts['replacement']-counts['gold'],counts['margin']),
                      'margin decomposition')
                if label in ('original','intact'):
                    for k,l in [('target','opposite'),('replacement','gold')]:
                        check(np.array_equal(counts[k],counts[l]),label+' orientation cancellation')
                result[site,kind,label] = counts
    return result


def stacks(records,key):
    return {field:np.concatenate([row[key][field] for row in records])
            for field in records[0][key]}


def compute(x):
    r = {k:(float(v.sum()) if v.dtype.kind=='f' else int(v.sum())) for k,v in x.items()}
    n,trials = r['denominator'],r['trials']
    for k in ['margin','gold','replacement','margin_off']:
        r[k] /= n
    r['X_pp'] = 100*(r['target']-r['opposite'])/n
    r['off_pp'] = 100*(r['target']-r['off'])/n
    r['T_pp'] = 100*(r['strict_target']-r['strict_off'])/n
    r['clean_X_pp'] = (100*(r['clean_target']-r['clean_opposite'])/r['clean_n']
                       if r['clean_n'] else None)
    if 'both_target' in r:
        r['both_X_pp'] = 100*(r['both_target']-r['both_opposite'])/trials
    return r


def resample():
    g = np.random.default_rng(20270105)
    return np.concatenate([g.multinomial(32, np.ones(32)/32,size=10000)
                           for _ in range(3)],axis=1)


def intervals(x,w):
    # All replicated factors remain paired. Each group has eight programs.
    num = (x['target']-x['opposite']).reshape(3,3,32,8).sum(axis=(1,3)).ravel()
    reps = (w @ num)*(100/int(x['denominator'].sum()))
    return {'X_ci95_pp':np.quantile(reps,[.025,.975]).tolist(),
            'X_ci_bonferroni6_pp':np.quantile(reps,[.025/6,1-.025/6]).tolist()}


def summarize(records,weights=None,primary=False):
    result = {}
    for i,site in enumerate(SITES):
        if i!=0 and primary:
            continue
        hits = np.concatenate([row[i,'base'] for row in records],axis=1).sum(axis=1)
        detail = {'unpatched_n':len(records)*N,
                  'unpatched_correct':dict(zip(ARMS,hits.tolist()))}
        for kind in KINDS:
            detail[kind] = {}
            for label in PAIRS:
                if primary and label not in ('cycle','tie'):
                    continue
                counts = stacks(records,(i,kind,label))
                report = compute(counts)
                if i==0 and weights is not None and kind=='novel' and label in ('cycle','tie'):
                    report.update(intervals(counts,weights))
                detail[kind][label] = report
        result[site] = detail
    return result
def verify_manifest(folder,expected,partial,design_only):
    path = folder/'complete.json'
    if design_only or (partial and not path.exists()):
        return {}, set(), []
    check(path.is_file(),'missing completion manifest')
    meta = json.loads(path.read_text(encoding='utf8'))
    check(set(meta['shards'])==expected, 'completion manifest list')
    if (HERE/'plan.json').is_file():
        plan = json.loads((HERE/'plan.json').read_text(encoding='utf8'))
        check(meta['hashes']==plan['hashes'],'run hashes differ from plan')
    checked = []
    for name,h in meta['hashes'].items():
        check(Path(name).name==name,'bad source path')
        if (HERE/name).is_file():
            check(sha(HERE/name)==h,'source digest '+name)
            checked.append(name)
    workers = set()
    for worker in meta['workers']:
        model = worker['model']
        check(worker['batch']==64 and tuple(worker['layers'])==BLOCKS[model] and
              worker['tail']==len(FORMATS[model][3]),'wrong worker metadata')
        workers.add((model,int(worker['gpu'])))
    check({m for m,_ in workers}==set(BLOCKS),'incomplete worker list')
    return meta['shards'],workers,checked


def audit(folder,partial=False,design_only=False):
    batches = sources()
    names = {(m,s,f):f'{m}_{s}_{f}' for m in BLOCKS for s in range(3) for f in FAMILIES}
    manifests = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    check(set(names.values())==set(manifests),'preflight program list')
    expected = {'patch/'+k+'.npz' for k in names.values()}
    hashes,workers,checked = verify_manifest(folder,expected,partial,design_only)
    if not design_only:
        found = {p.relative_to(folder).as_posix() for p in (folder/'patch').glob('*.npz')}
        check(found<=expected, 'unknown shard')
    missing,records = [],{}
    nvalid = 0
    seconds = {m:0.0 for m in BLOCKS}
    for (m,s,f),name in names.items():
        src = batches[s]
        rendered = render(src,m,f)
        check(rendered==manifests[name],'preflight tokens: '+name)
        if design_only:
            continue
        shard = 'patch/'+name+'.npz'
        path = folder/shard
        if not path.is_file():
            missing.append(shard)
            continue
        if hashes:
            check(sha(path)==hashes[shard], 'archive digest: '+name)
        with np.load(path,allow_pickle=False) as npz:
            z = dict(npz)
        try:
            validate(z,src,m,s,f,rendered)
            if hashes:
                check(all((m,int(g)) in workers for g in z['gpus']), 'unlisted worker')
            records[m,s,f] = recount(z,src)
        except (ValueError,KeyError) as e:
            raise ValueError(f'{name}: {e}') from e
        seconds[m] += float(z['seconds'].sum())
        nvalid += int(z['validated'].sum())
    check(not missing or partial,'missing shards: '+str(missing))
    report = dict(design_only=design_only,complete=len(records)==len(names) and bool(hashes),
                  validated_shards=len(records),missing=missing,
                  file_hashes_checked=len(records) if hashes else 0, source_hashes_checked=checked,
                  preflight_ids_checked=len(names)*N*len(INPUTS),
                  prior_development_pairs=1152, prior_fixed_donor_pairs=768,
                  unique_new_pairs=3*N, prior_logical_pair_collisions=0,
                  prior_rendered_pair_collisions=0, entropy=SEEDS,
                  program_hashes=[ip.fingerprint(src.data) for src in batches.values()],
                  null_replays_exact=len(records)*N*len(RECS)*3,
                  direct_validation_minibatches=nvalid,
                  full_hook_checks_reported=nvalid*3*4*64,
                  batch_gpu_hours=sum(seconds.values())/3600,
                  novel_note='Old hits and both counts use trials. Single-replacement counts use denominator.',
                  units='Rates in percentage points. Margin is the matched minus opposite difference in replacement minus gold logits.',
                  models={})
    weights = resample()
    for model,layers in BLOCKS.items():
        subset = {(s,f):row for (m,s,f),row in records.items() if m==model}
        if not subset:
            continue
        pooled = summarize(list(subset.values()),weights if len(subset)==9 else None)
        main = pooled[SITES[0]]['novel']
        part = dict(shards=len(subset),layers=dict(zip(SITES,layers)),
                    cycle_X_pp=main['cycle']['X_pp'],tie_X_pp=main['tie']['X_pp'],
                    batch_gpu_hours=seconds[model]/3600,pooled=pooled)
        for k,axis,labels in [('by_family',1,FAMILIES),('by_seed',0,range(3))]:
            part[k] = {}
            for tag in labels:
                rows = [v for key,v in subset.items() if key[axis]==tag]
                if rows:
                    part[k][tag] = summarize(rows,primary=True)[SITES[0]]
        report['models'][model] = part
    return report



def compare_rows(folder,models):
    '''Optional cross-check against the three tables from analysis5.py.'''
    import csv
    fields = dict(denominator='n',trials='transfers',target='target_d',opposite='opposite_d',
                  off='off_d',strict_target='follow_target',strict_opposite='follow_opposite',
                  strict_off='follow_off',specific='specific',replacement='X_d',gold='X_a',
                  margin='X_logit',margin_off='off_logit',X_pp='X_pp',off_pp='marginal_pp',
                  T_pp='primary_pp')
    pairs = dict(zip(PAIRS,('cycle','unrelated','P','Q','tie','tieO','A','intact')))
    sites = dict(zip(SITES,('main','next','reverse')))
    nrows,entries = 0,0
    for model,part in models.items():
        check(part['shards']==9,'incomplete '+model)
        def read(prefix):
            index = {}
            with (folder/f'{prefix}5_{model}.csv').open(encoding='utf8',newline='') as f:
                for z in csv.DictReader(f):
                    if z['mode']!='token':
                        continue
                    if prefix=='ci' and (z['measure']!='X_pp' or z['contrast']!='level'):
                        continue
                    key = tuple(z[k] for k in ('site','donor','edit','subset'))
                    check(key not in index and z['model']==model, (model,prefix,key))
                    index[key] = z
            return index
        def test(row,expected):
            nonlocal entries,nrows
            for field,val in expected.items():
                check(abs(float(row[field])-val)<1e-9,
                      (model,row['site'],row['donor'],row['edit'],row['subset'],field,row[field],val))
                entries += 1
            nrows += 1
        summary, sweep, intervals = map(read,('summary','sweep','ci'))
        panels = [('pooled',part['pooled'])]
        for family,site in part['by_family'].items():
            panels.append((family,{'primary':site}))
        for number,site in part['by_seed'].items():
            panels.append(('seed'+str(number),{'primary':site}))
        for subset,grid in panels:
            for site,values in grid.items():
                for kind in KINDS:
                    for label,r in values[kind].items():
                        key = (sites[site],pairs[label],kind,subset)
                        expected = {out:r[k] for k,out in fields.items()}
                        for k,out in [('old_hits','old_room'),('other_room_hits','old_opposite'),
                                      ('original_hits','old_answer')]:
                            expected[out] = r[k]*len(KINDS[kind])
                        test(summary[key],expected)
                        if subset=='pooled' and r['clean_n']:
                            test(summary[key[:3]+('clean',)],dict(n=r['clean_n'],
                                 target_d=r['clean_target'],opposite_d=r['clean_opposite'],
                                 X_pp=r['clean_X_pp']))
                        if kind=='novel':
                            test(sweep[key[:2]+('sweep',subset)],dict(n=r['trials'],
                                 both_target=r['both_target'],both_opposite=r['both_opposite'],
                                 both_off=r['both_off'],double_X_pp=r['both_X_pp']))
                        if 'X_ci95_pp' in r:
                            low,high = r['X_ci95_pp']
                            blo,bhi = r['X_ci_bonferroni6_pp']
                            test(intervals[key],dict(n=r['denominator'],mean=r['X_pp'],lo=low,
                                                     hi=high,lo_bonf=blo,hi_bonf=bhi))
    check(nrows>0,'no complete model for comparison')
    return {'rows':nrows,'entries':entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',nargs='?',type=Path,default=HERE/'results')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--design-only',action='store_true')
    parser.add_argument('--compare',action='store_true')
    args = parser.parse_args()
    result = audit(args.results,args.partial,args.design_only)
    if args.compare:
        result['csv_comparison'] = compare_rows(args.results,result['models'])
    report = json.dumps(result,indent=1,allow_nan=False)
    if result['complete'] and not args.partial:
        temp = args.results/'audit.json.part'
        temp.write_text(report+'\n',encoding='utf8')
        temp.replace(args.results/'audit.json')
    print(report)


if __name__=='__main__':
    main()
