"""Offline, read-only audit of the four donor/recipient layouts.

    python -B phase6/audit6.py [phase6/results] [--previous phase5/results]
    python -B phase6/audit6.py --partial
    python -B phase6/audit6.py --compare

JSON goes to stdout only. A nonzero exit marks failed checks, including
any historical drift in saved tokens or logits. An incomplete run is
allowed only with --partial. Use Python with NumPy, no model or network.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'phase5'
LAYERS = dict(q27=51, q4=24, l8=16)
FAM = ('num', 'cn', 'gr')
CELLS = ('00','01','10','11')  # donor first
CROSS = ('PQ_to_QP','QP_to_PQ')
RECS = ('A','d1_t','d1_w','d1_o','d2_t','d2_w','d2_o')
DONORS = ('plus','minus','tiePlus','tieMinus')
PAIRS = {'cycle':DONORS[:2], 'tie':DONORS[2:]}
SHARDS = {(m,s,f):f'patch/{m}_{s}_{f}.npz' for m in LAYERS for s in range(3) for f in FAM}
PINS = ('weights.json','q4_manifest.json','l8_manifest.json','inputs.json',
        'inputs_phase.py','engine.py','dense_engine.py')
N = 256


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def reference(script_dir):
    # Use the prior *audit*, not the model runner, to regenerate the 44
    # prompts from seeds. The two design modules share a filename.
    names = ('audit5','inputs_phase','design')
    saved = {k:sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, str(script_dir))
    try:
        import audit5
        for k in names:
            require(Path(sys.modules[k].__file__).resolve().parent == script_dir.resolve(),
                    'unexpected prior module '+k)
        return audit5
    finally:
        sys.path.pop(0)
        for k in names:
            sys.modules.pop(k,None)
        sys.modules.update(saved)


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(folder, scripts, old, partial):
    expected = set(SHARDS.values())
    found = {'patch/'+f.name for f in (folder/'patch').glob('*.npz')}
    require(found <= expected,'unexpected archives: '+str(found-expected))
    require(partial or found==expected, 'missing archives: '+str(expected-found))
    path = folder/'complete.json'
    plan = scripts/'plan.json'
    if path.is_file():
        meta = read(path)
        require(set(meta['shards'])==expected, 'incomplete manifest')
        if plan.is_file():
            require(meta['hashes']==read(plan)['hashes'], 'run plan changed')
        for k in found:
            require(sha(folder/k)==meta['shards'][k], 'shard hash '+k)
    else:
        require(partial, 'missing '+str(path))
        meta = dict(shards={}, workers=[], hashes=read(plan)['hashes'] if plan.is_file() else {})
    hashes = meta['hashes']
    checked, absent = [], []
    for k,h in hashes.items():
        require(Path(k).name==k,'invalid source path')
        if (scripts/k).is_file():
            require(sha(scripts/k)==h,'source hash '+k)
            checked.append(k)
        else:
            absent.append(k)
    if path.is_file() or hashes:
        require(set(PINS) <= set(hashes), 'missing checkpoint or engine pin')
    workers = {}
    for w in meta['workers']:
        m,g = w['model'],int(w['gpu'])
        block = LAYERS[m]
        layers = (block,block+1,block) if old else (block,block)
        require(w['batch']==64 and w['tail']==(24 if m=='l8' else 28)
                and tuple(w['layers'])==layers, 'worker config '+m)
        require((m,g) not in workers, 'duplicate worker')
        workers[m,g] = w
    if path.is_file():
        require({m for m,_ in workers}==set(LAYERS), 'worker list')
    report = dict(manifest_verified=path.is_file(), files_verified=len(found) if path.is_file() else 0,
                  sources_verified=checked, sources_not_bundled=absent)
    return found, hashes, workers, report


def check_worker(z,m,workers):
    if workers:
        require(all((m,int(g)) in workers for g in z['gpus']), 'unknown worker')


def drift(log, shard, name, actual, expected):
    """Count every differing scalar, including a different sign of zero."""
    require(actual.shape==expected.shape and actual.dtype==expected.dtype, (shard,name,'format'))
    row = log.setdefault(name, dict(elements=0, changed=0, max_abs=0))
    row['elements'] += actual.size
    kind = np.dtype('u'+str(actual.dtype.itemsize))
    bad = actual.view(kind)!=expected.view(kind)
    n = int(bad.sum())
    if n:
        row['changed'] += n
        gap = np.abs(actual[bad].astype('f8') - expected[bad].astype('f8'))
        row['max_abs'] = max(row['max_abs'],float(gap.max()))
        if 'first' not in row:
            ix = np.unravel_index(bad.argmax(),bad.shape)
            row['first'] = dict(shard=shard, index=list(map(int,ix)),
                                actual=actual[ix].item(), expected=expected[ix].item())


def validate(ref, old, z, model, src, log, name):
    for k in ('dataset','tail','length','bare','space','donors','recipients',
              'ids_sha256','table_sha256','validated',*src.aux):
        require(np.array_equal(z[k],old[k]),(name,k))
    for k,v in [('cross_order',CROSS),('diag_recs',RECS),('diag_donors',DONORS),
                ('layers',(LAYERS[model],)*2)]:
        require(tuple(z[k])==v,(name,k))
    require(z['gpus'].shape==(4,) and z['gpus'].dtype.kind in 'iu' and (z['gpus']>=0).all(),
            'invalid GPU indices')
    require(z['seconds'].shape==(4,) and np.isfinite(z['seconds']).all()
            and (z['seconds']>0).all(), 'invalid batch durations')
    for k,dims in [('base',(2,22)),('Y',(2,10,13)),('null',(2,10)),('diag',(2,7,4))]:
        tok,score = z[k+'_token'],z[k+'_score']
        require(tok.shape==dims+(N,) and score.shape==dims+(N,10), (name,k,'shape'))
        require(tok.dtype==old['Y_token'].dtype and (tok>=0).all()
                and score.dtype==old['Y_score'].dtype and np.isfinite(score).all(),
                (name,k,'winner or score format'))
        legal = np.isin(tok,ref.DIGITS)
        bad = legal & (tok!=ref.DIGITS[score.argmax(-1)])
        if bad.any():
            log.setdefault('inconsistent_winners',{})[name+'/'+k] = int(bad.sum())
    base_ix = [ref.ARMS.index(k) for k in ref.RECS]
    rows = [ref.RECS.index(k) for k in RECS]
    cols = [ref.DONORS.index(k) for k in DONORS]
    # Cross-layout A-to-A is NOT an identity. Use only local null for replay.
    for cross,recipient in [(0,1),(1,0)]:
        entry = log['cross_A_vs_unpatched'].setdefault(
            CROSS[cross], dict(trials=0,changed_winners=0,changed_digit_vectors=0))
        entry['trials'] += N
        entry['changed_winners'] += int((z['Y_token'][cross,0,0]!=z['base_token'][recipient,0]).sum())
        entry['changed_digit_vectors'] += int(
            (z['Y_score'][cross,0,0]!=z['base_score'][recipient,0]).any(-1).sum())
    for i,j in [(0,0),(1,2)]:
        for kind in ('token','score'):
            baseline = z['base_'+kind][i]
            local = z['null_'+kind][i]
            past = old['Y_'+kind][j,rows][:,cols]
            prefix = ('PQ' if i==0 else 'QP')+'_'
            for key,a,b in [('base',baseline,old['base_'+kind][i]),
                            ('null_local',local,baseline[base_ix]),
                            ('null_prior',local,old['null_'+kind][j]),
                            ('diagonal',z['diag_'+kind][i],past)]:
                drift(log['checks'], name, prefix+key+'_'+kind,a,b)


def events(ref, src, z, pair, cell, rerun=False):
    """Seven specified winner IDs per donor, using no metrics from analysis code."""
    if rerun:
        key,site,recs,donors = 'diag_',int(cell[0]),RECS,DONORS
    else:
        key,site,recs,donors = 'Y_',{'00':0,'01':0,'10':1,'11':2}[cell],ref.RECS,ref.DONORS
    rows = [recs.index(k) for k in RECS]
    cols = [donors.index(k) for k in PAIRS[pair]]
    wins = z[key+'token'][site,rows][:,cols].transpose(1,0,2).reshape(14,N)
    scores = z[key+'score'][site,rows][:,cols].transpose(1,0,2,3).reshape(14,N,10)
    a,b,c,x,y = (src.aux[k] for k in ('a','b','c','d1','d2'))
    # Row order A, d1-t, d1-w, d1-o, d2-t, d2-w, d2-o for + then -.
    expected = np.stack([b,x,b,b,y,b,b, c,c,x,c,c,y,c])
    correct = wins==ref.DIGITS[expected]
    matched = [1,4,9,12]
    opposite = [2,5,8,11]
    off = [3,6,10,13]
    tag = np.stack([x,y,x,y])
    target = correct[matched]
    other = wins[opposite]==ref.DIGITS[tag]
    delta = scores[matched].astype('f8')-scores[opposite]
    ii,jj = np.indices((4,N))
    margin = delta[ii,jj,tag]-delta[ii,jj,a]
    return dict(match=target.sum(0), opposite=other.sum(0),
                off=(wins[off]==ref.DIGITS[tag]).sum(0), margin=margin.sum(0),
                four=target.all(0), all14=correct.all(0), old=correct[[0,7]].sum(0))


def grid(records, key, field):
    return np.stack([records[s,f][key][field] for s in range(3) for f in FAM
                     if (s,f) in records])


def counts(records, key):
    m = len(records)*N
    result = dict(units=m,n=4*m)
    for field in ('match','opposite','off','four','all14','old'):
        result[field] = int(grid(records,key,field).sum())
    result['X_pp'] = 100*(result['match']-result['opposite'])/(4*m)
    result['margin'] = float(grid(records,key,'margin').sum())/(4*m)
    # Partial pulls can lack a rendering, so only complete triplets qualify.
    completed = [s for s in range(3) if all((s,f) in records for f in FAM)]
    result['programs'] = N*len(completed)
    result['all42'] = sum(int(np.logical_and.reduce(
        [records[s,f][key]['all14'] for f in FAM]).sum()) for s in completed) if completed else None
    return result


def contrasts(records,pair):
    # Each cell contributes one signed count per trial, summed in the same
    # groups of eight as the generator. Keep every cell and alphabet paired.
    x = np.stack([grid(records,(pair,c),'match')-grid(records,(pair,c),'opposite')
                  for c in CELLS]).reshape(4,3,3,32,8).sum((2,4)).reshape(4,96)
    a,b,c,d = x
    effects = [((c-a)+(d-b))/2, ((b-a)+(d-c))/2, d-c-b+a]
    g = np.random.default_rng(20270106)
    draws = np.hstack([g.multinomial(32,[1/32]*32,10000) for _ in range(3)])
    out = {}
    for field,effect in zip(('donor','recipient','interaction'),effects):
        ci = np.quantile(100*(draws@effect)/9216,[.025,.975,.025/9,1-.025/9])
        out[field] = dict(pp=float(100*effect.sum()/9216),lo=float(ci[0]),hi=float(ci[1]))
        if pair=='tie':
            out[field].update(lo_bonf=float(ci[2]),hi_bonf=float(ci[3]))
    return out


def summarize(records):
    out = {}
    for pair in PAIRS:
        cells = {c:counts(records,(pair,c)) for c in CELLS}
        rerun = {c:counts(records,(pair,'fresh'+c)) for c in ('00','11')}
        out[pair] = dict(cells=cells, diagonal_rerun=rerun,
                         same_estimates=all(cells[c]==r for c,r in rerun.items()))
        out[pair]['same_program_events'] = all(
            np.array_equal(values, row[pair,'fresh'+c][field])
            for row in records.values() for c in rerun
            for field,values in row[pair,c].items())
        if len(records)==9:
            out[pair]['effects'] = contrasts(records,pair)
            if not out[pair]['same_program_events']:
                fresh = {row:{(pair,c):data[pair, ('fresh'+c if c in rerun else c)] for c in CELLS}
                         for row,data in records.items()}
                out[pair]['effects_with_reruns'] = contrasts(fresh,pair)
    return out


def audit(folder, previous, partial=False):
    old_dir = previous.parent if (previous.parent/'audit5.py').is_file() else PREV
    new_dir = folder.parent if (folder.parent/'inputs.json').is_file() else HERE
    ref = reference(old_dir)
    _, prior, workers5, report5 = manifest(previous,old_dir,True,False)
    found, plan, workers6, report6 = manifest(folder,new_dir,False,partial)
    if plan:
        for k in PINS:
            require(plan[k]==prior[k],'changed pin: '+k)
    # Pin weight-file manifests and input IDs, not just model names.
    for k in PINS[:4]:
        require(sha(new_dir/k)==sha(old_dir/k)==prior[k],'pin mismatch: '+k)
    batches = ref.sources()
    ids = read(old_dir/'inputs.json')
    require(set(ids)=={Path(k).stem for k in SHARDS.values()}, 'input list')
    models = {}
    missing = sorted(set(SHARDS.values())-found)
    for m,block in LAYERS.items():
        records = {}
        log = dict(checks={}, cross_A_vs_unpatched={}, direct_hook_batches=0)
        for (model,s,f),filename in SHARDS.items():
            if model!=m:
                continue
            src = batches[s]
            expected = ref.render(src,m,f)
            require(ids[Path(filename).stem]==expected,'prompt digest: '+filename)
            with np.load(previous/filename,allow_pickle=False) as archive:
                old = dict(archive)
            ref.validate(old,src,m,s,f,expected)
            check_worker(old,m,workers5)
            if filename not in found:
                continue
            with np.load(folder/filename,allow_pickle=False) as archive:
                z = dict(archive)
            validate(ref,old,z,m,src,log,filename)
            check_worker(z,m,workers6)
            log['direct_hook_batches'] += int(z['validated'].sum())
            row = records[s,f] = {}
            for pair in PAIRS:
                for cell in CELLS:
                    same = cell in ('00','11')
                    row[pair,cell] = events(ref,src,old if same else z,pair,cell)
                    if same:
                        row[pair,'fresh'+cell] = events(ref,src,z,pair,cell,True)
        if not records:
            continue
        log['shards'] = len(records)
        log['layer'] = block
        log['direct_checks_reported'] = log['direct_hook_batches']*64*5*2
        log['all_bit_exact'] = not any(v['changed'] for v in log['checks'].values())
        log.update(summarize(records))
        models[m] = log
    def runtime(workers):
        return sorted({str((m,w['device'],w['cuda'],sorted(w['dependencies'].items())))
                       for (m,_),w in workers.items()})
    complete = not missing and report6['manifest_verified']
    exact = all(v['all_bit_exact'] and 'inconsistent_winners' not in v for v in models.values())
    return dict(complete=complete, ok=exact, missing=missing,
                previous=report5, current=report6,
                checkpoint_manifests={k:prior[k] for k in PINS[:3]},
                runtime_match=(runtime(workers5)==runtime(workers6)) if workers6 else None,
                same_engine_pins=bool(plan), previous_shards=27, current_shards=len(found),
                preflight_prompts=27*44*N, paired_prompts=len(found)*44*N,
                local_null_replays=len(found)*2*10*N, diagonal_replays=len(found)*2*7*4*N,
                orientation='Donor then recipient, 0=PQ and 1=QP. Diagonals use prior runs.',
                data_scope='Observed shards only. All42 requires all alphabets of the same seed.',
                verification='Offline checks cover stored IDs and ten logits. Hooks and checkpoint identity rely on recorded flags and pinned manifests.',
                models=models)



def compare(folder, models):
    """Compare full-sample primary data, joint events and adjusted intervals."""
    wanted = {}
    for m,report in models.items():
        if report['shards']!=9:
            continue
        for pair in PAIRS:
            index = (m,pair,'pooled','all','novel')
            for cell,r in report[pair]['cells'].items():
                wanted['cells6',index+(cell,)] = dict(
                    D=int(cell[0]),R=int(cell[1]),units=r['units'],programs=r['programs'],
                    n=r['n'],n42=r['programs'],nold=2*r['units'],nbase=6*r['units'],
                    target=r['match'],all_target=r['four'],
                    opposite=r['opposite'],off=r['off'],old_hit=r['old'],coherent14=r['all14'],
                    coherent42=r['all42'],X_pp=r['X_pp'],X_logit=r['margin'])
            for kind,r in report[pair]['effects'].items():
                values = dict(mean=r['pp'],lo=r['lo'],hi=r['hi'])
                if pair=='tie':
                    values.update(lo_bonf=r['lo_bonf'],hi_bonf=r['hi_bonf'])
                wanted['effects6',index+('X_pp',kind)] = values
    require(wanted,'no complete model to compare')
    seen = set()
    errors = []
    entries = 0
    for table,extra in [('cells6',('cell',)),('effects6',('measure','contrast'))]:
        fields = ('model','donor','family','sample','edit')+extra
        with (folder/(table+'.csv')).open(newline='',encoding='utf8') as fp:
            for row in csv.DictReader(fp):
                index = table,tuple(row[k] for k in fields)
                if index not in wanted:
                    continue
                require(index not in seen,('duplicate row',index))
                seen.add(index)
                for k,x in wanted[index].items():
                    if not abs(float(row[k])-x) < 1e-8:
                        errors.append((index,k,x,row[k]))
                    entries += 1
    return dict(rows=len(seen),entries=entries,missing=sorted(set(wanted)-seen),mismatches=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path,nargs='?',default=HERE/'results')
    p.add_argument('--previous',type=Path,default=PREV/'results')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--compare',action='store_true')
    args = p.parse_args()
    result = audit(args.results.resolve(),args.previous.resolve(),args.partial)
    if args.compare:
        check = compare(args.results,result['models'])
        result['csv_comparison'] = check
        result['ok'] &= not (check['missing'] or check['mismatches'])
    print(json.dumps(result,indent=1,allow_nan=False))
    if not result['ok']:
        raise SystemExit(1)


if __name__=='__main__':
    main()

