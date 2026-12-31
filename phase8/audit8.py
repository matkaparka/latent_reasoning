"""Independent check of fixed-donor query rotations, on CPU with NumPy.

Run python -B audit8.py after combine8.py and analyze8.py. With --models
q4 (or other complete checkpoints) the audit reports only to stdout. No
inference, analysis or generator code is imported. The signed incidence
matrix below avoids the edge-averaging and advanced indexing of analyze8.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent/'results'
BLOCKS = {'q27':51, 'q4':24, 'l8':16}
SEEDS = (38164019,38164061,38164103)
FAMILIES = ('num','cn','gr')
N = 48
ROLES = 'xmz'
VARS = ('Mx','Mm','Mz','Fx','Fm','Fz')
REC = ('A','d_t','d_w','d_o','d1_t','d1_w','d1_o','d2_t','d2_w','d2_o')
HEX = ('ttw','twt','wtt','tww','wtw','wwt')
LEGACY = ('A','plus','minus','plusO','minusO','plusP','minusP','plusQ','minusQ',
          'tiePlus','tieMinus','tiePlusO','tieMinusO') + HEX
LAY = ('PQ','QP','sPQ','sQP','FPQ','PQF','FQP','QPF')
CELLS = LAY + ('PQtoQP','QPtoPQ','PQ_keepQ','PQ_restoreQ','PQ_last','PQ_rest','PQ_next',
               'QP_keepQ','QP_restoreQ','QP_last','QP_rest','QP_next')
# Indices into the final layout and intervention axes, by source file.
PARTS = {'PQ':((0,2),(0,2,9,10,11,12,13,14)), 'QP':((1,3),(1,3,8,15,16,17,18,19)),
         'FPQ':((4,),(4,)), 'PQF':((5,),(5,)), 'FQP':((6,),(6,)), 'QPF':((7,),(7,))}
LABELS = {'novel':('d1','d2'), 'duplicate':('d',)}
DIMS = {'Y':(20,6,10,6,N),'base':(8,6,16,N),'null':(8,6,10,N)}
WEIGHTS = np.asarray([[1, 1, 0, 0,-1,-1],    # x
                      [1, 0, 1,-1, 0,-1],    # m
                      [0, 1, 1,-1,-1, 0]])   # z
# A donor contributes iff its other two entries differ. The sign is fixed
# by whether the changed entry routes to t (+) or w (-).
for k, weights in enumerate(WEIGHTS):
    for tag, coeff in zip(HEX,weights):
        assert coeff == (1 if tag[k]=='t' else -1)*int(len(set(tag[:k]+tag[k+1:]))==2)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def same(x, y, detail):
    require(np.array_equal(x,y,equal_nan=np.asarray(x).dtype.kind=='f'),detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def program(seed):
    """Recover the 48 H=8 test rows independently of stored role labels."""
    def draw(label):
        digest = hashlib.sha256(f'phase1-v1/{SEEDS[seed]}/8/{label}'.encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:16],'little'))
    # No repeated quadruple occurs in these short prefixes.
    rng = draw('test/tables')
    rows = np.array([rng.permutation(8) for _ in range(4*N)]).reshape(N,4,8)
    p,q,po,qo = rows.transpose(1,0,2)
    rng = draw('test/xju')
    roles = []
    for _ in range(6):
        keys, loc = rng.permutation(8), rng.permutation(8)
        offsets = [0,*rng.permutation([1,2,3,4,5,6,7])[:2]]
        roles.extend(keys[(loc[:,None]+offsets) % 8])
    x,j,u = np.stack(roles).T
    rng = draw('five-roles')
    v,m,e,z = np.array([rng.permutation(sorted(set(range(8))-set(t)))[:4] for t in roles]).T
    rng = draw('five-book')
    book = np.array([rng.permutation(10) for _ in range(N)])
    rng = draw('phase7/recipient-q-order')
    sqo = np.array([rng.permutation(8) for _ in range(N)])
    row = np.arange(N)
    r,t,w,o,f = (p[row,k] for k in (x,j,u,e,z))
    a,b,c,d = (book[row,q[row,k]] for k in (r,t,w,f))
    return dict(P=p,Q=q,po=po,qo=qo,x=x,j=j,u=u,v=v,m=m,e=e,z=z,book=book,sqo=sqo,
                r=r,t=t,w=w,o=o,a=a,b=b,c=c,d=d,d1=book[:,8],d2=book[:,9])


def check_parts(root, name, original, data, hashes):
    """Re-read individual raw files and compare values, including all masks."""
    for index,(label,(layouts,cells)) in enumerate(PARTS.items()):
        rel = 'parts/'+Path(name).stem+'_'+label+'.npz'
        file = root/rel
        digest = sha(file)
        require(digest==data['part_sha'][index],(rel,'sha'))
        if hashes is not None:
            require(digest==hashes[rel],(rel,'collector'))
        nv = 6 if index<2 else 3
        with np.load(file, allow_pickle=False) as p:
            same(p['layouts'],[LAY[i] for i in layouts],(rel,'layout axis'))
            same(p['cells'],[CELLS[i] for i in cells],(rel,'cell axis'))
            same(p['variants'],VARS[:nv],(rel,'variants'))
            same(p['bare'],data['bare'],(rel,'tokens'))
            for key in ('checked','rchecked','reused','seconds','gpu'):
                same(p[key],data[key][index],(rel,key))
            for kind in DIMS:
                for suffix in ('token','score'):
                    field = kind+'_'+suffix
                    selected = list(cells if kind=='Y' else layouts)
                    same(data[field][selected,:nv],p['R'+field],(rel,'rotation',field))
                    same(original[field][selected],p[field],(rel,'replication',field))


def check_shard(root, name, original, data, tags, tests, hashes):
    for k,v in original.items():
        if k not in ('donors','arms') and not k.startswith(('Y_','null_','base_')):
            same(data[k],v,(name,'metadata',k))
    for k,v in tags.items():
        same(data[k],v,(name,'program',k))
    for key,axis in [('donors',HEX),('arms',REC+HEX),('recipients',REC),('layouts',LAY),
                     ('variants',VARS),('cells',CELLS),('bare',np.arange(15,25))]:
        same(data[key],axis,(name,key))
    same(original['donors'],LEGACY,(name,'legacy donors'))
    same(original['arms'],LEGACY+REC[1:],(name,'legacy arms'))
    same(data['checked'],[8,8,1,1,1,1] if tests else [0]*6,(name,'legacy direct'))
    same(data['rchecked'],[27,27,3,3,3,3] if tests else [0]*6,(name,'rotation direct'))
    same(data['reused'],[0]*6 if tests else [360,36,0,0,0,0],(name,'reuse'))
    require(data['part_sha'].shape==(6,) and np.all(data['seconds']>0),(name,'part manifest'))
    check_parts(root,name,original,data,hashes)
    for kind,dims in DIMS.items():
        y,s = data[kind+'_token'],data[kind+'_score']
        require(y.dtype.kind=='i' and y.shape==dims and s.dtype.kind=='f'
                and s.shape==dims+(10,),(name,'shape',kind))
        require((y[2:,3:]==-1).all() and np.isnan(s[2:,3:]).all(),(name,'fixed panel mask',kind))
        for t,v in [(y[:2],s[:2]),(y[2:,:3],s[2:,:3])]:
            require(np.isfinite(v).all() and (t>=0).all(),(name,'missing winners',kind))
            hit = (t>=15)&(t<=24)
            val = v[hit]
            same(val.max(-1),val[np.arange(len(val)),t[hit]-15],(name,'winner vs scores',kind))
    for ext in ('token','score'):
        y,b,h = (data[k+'_'+ext] for k in DIMS)
        same(b[:,:,:10],h,(name,'null replay',ext))
        same(b[:2,:3,10:],b[:2,3:,10:],(name,'M and F donors',ext))
        same(b[:,0],original['base_'+ext][:,[0,*range(19,28),*range(13,19)]],(name,'Mx base',ext))
        same(h[:,0],original['null_'+ext],(name,'Mx null',ext))
        same(y[:2,0],original['Y_'+ext][:2,:,13:],(name,'Mx intervention',ext))
        same(y[10,:3],y[0,:3],(name,'PQ keepQ',ext))
        for edit in range(10):
            same(y[11,:3,edit],y[0,:3,0],(name,'PQ restoreQ',ext,edit))
        for i in (15,16):
            same(y[i,:3,0],y[1,:3,0],(name,'QP null edit',ext,i))


def evaluate(z):
    """Per-program signed sums. Six vertices, no input-edge enumeration."""
    out = {}
    for panel, idx, count in [('M',slice(0,3),20),('F',slice(3,6),2)]:
        y = z['Y_token'][:count,idx]
        log = z['Y_score'][:count,idx].astype(float)
        intact = z['base_token'][:2,idx] == z['bare'][z['a']]
        # Gate strict scores on the matching original hit for that orientation.
        before_t = y[:,:,0]==z['bare'][z['b']]
        before_w = y[:,:,0]==z['bare'][z['c']]
        for edit,labels in LABELS.items():
            clean = intact[:,:,0].all((0,1)) & intact[:,:,10:].all((0,1,2))
            combined = {}
            for label in labels:
                ti,wi,oi = (REC.index(label+'_'+slot) for slot in 'two')
                clean &= intact[:,:,[ti,wi,oi]].all((0,1,2))
                def hit(ix,digit=label):
                    return (y[:,:,ix]==z['bare'][z[digit]]).astype('i2')
                def delta(digit):
                    diff = log[:,:,ti]-log[:,:,wi]
                    flat = diff.reshape(-1,N,10)
                    return flat[:,np.arange(N),z[digit]].reshape(diff.shape[:-1])
                # Convert the six t-minus-w differences to x,m,z by matrix
                # multiplication. Each row has four signed contributions.
                def linear(v,w=WEIGHTS):
                    return w @ v
                th,wh,oh = hit(ti),hit(wi),hit(oi)
                label_values = dict(
                    pp=linear(th-wh),
                    logit=linear(delta(label)-delta('a')),
                    T_pp=linear((th-oh)*before_t,WEIGHTS>0)+linear((wh-oh)*before_w,WEIGHTS<0),
                    aligned_pp=linear((th-wh)*before_t,WEIGHTS>0)+linear((wh-th)*before_w,WEIGHTS<0))
                if edit=='novel':
                    other = 'd1' if label=='d2' else 'd2'
                    label_values['label_pp'] = linear((th-wh)-(hit(ti,other)-hit(wi,other)))
                for name,value in label_values.items():
                    combined[name] = combined.get(name,0)+value
            result = {key:val*(1. if key=='logit' else 100.)/(4*len(labels))
                      for key,val in combined.items()}
            for i in range(count):
                out[panel,edit,CELLS[i]] = (clean, {k:v[i] for k,v in result.items()})
    return out


def measures(A, ext):
    xx,xm,xz, mx,mm,mz, zx,zm,zz = A.flat
    alpha = (mm+zz-mz-zm)/2
    diag = A.trace()/3
    off = (A.sum()-A.trace())/6
    values = dict(K=alpha,diag_off=diag-off)
    if ext in ('pp','logit'):
        for i,row in enumerate(ROLES):
            for j,col in enumerate(ROLES):
                values['D'+row+col] = A[i,j]
            values['C'+row] = (3*A[i,i]-A[i].sum())/2
        values.update(diag=diag, off=off, xx_xm=xx-xm, xx_xz=xx-xz,
                      mm_mx=mm-mx, mm_mz=mm-mz, zz_zx=zz-zx, zz_zm=zz-zm,
                      vs_x=(mm+zz-mx-zx)/2, move_m=(xx+mm-mx-xm)/2, move_z=(xx+zz-zx-xz)/2)
    return {k+'_'+ext:v for k,v in values.items()}


def primary_k(D,block_weights):
    """Recalculate paired, seed-stratified percentiles for the 12 K results."""
    k = (D[1,1]+D[2,2]-D[1,2]-D[2,1])/2
    means = k.reshape(3,3,6,8).mean(axis=(1,3))
    stat = np.einsum('abc,bc->a',block_weights,means)/18
    lo,hi,blo,bhi = np.percentile(stat,[2.5,97.5,2.5/6,100-2.5/6])
    return dict(mean=k.mean(), lo=lo, hi=hi, lo_bonf=blo, hi_bonf=bhi, draws=10000, comparisons=6,
                groups=18, programs=144, units=432, measure='K_pp', group='pooled', sample='all', edit='novel')


def expected(model, pieces):
    matrix,primary = {},{}
    seed,alphabet,_ = np.indices((3,3,N)).reshape(3,-1)
    groups = {'pooled':seed>=0, **{f:alphabet==i for i,f in enumerate(FAMILIES)},
              **{'seed'+str(i):seed==i for i in range(3)}}
    rng = np.random.default_rng(2026123108)
    weights = np.stack([rng.multinomial(6,[1/6]*6,10000) for _ in range(3)],axis=1)
    for item in pieces[0]:
        panel,edit,cell = item
        intact = np.concatenate([z[item][0] for z in pieces])
        fields = {k:np.concatenate([z[item][1][k] for z in pieces],axis=-1)
                  for k in pieces[0][item][1]}
        if cell in ('PQ','QP') and edit=='novel':
            primary[model,panel,cell] = dict(block=BLOCKS[model],adjusted_family='rotation_'+panel,
                                              **primary_k(fields['pp'],weights))
        masks = [('all',name,mask) for name,mask in groups.items()]
        if cell in ('PQ','QP') and intact.any():
            masks.append(('core_clean','pooled',intact))
        source = cell.split('_')[0]
        target = source
        if cell.startswith('s'):
            source = source[1:]
        if cell in ('PQtoQP','QPtoPQ'):
            source,target = cell.split('to')
        for sample,group,take in masks:
            key = model,panel,cell,edit,group,sample
            count = int(take.sum())
            retained = take.reshape(3,3,N).any(1)
            rows = dict(block=BLOCKS[model], units=count, programs=int(retained.sum()),
                        groups=int(retained.reshape(18,8).any(1).sum()),
                        donor_layout=source, recipient_layout=target,
                        actual_block=BLOCKS[model]+int(cell.endswith('_next')),
                        n_per_coordinate=count*4*len(LABELS[edit]))
            for ext,values in fields.items():
                a = values[:,:,take].mean(axis=-1)
                rows.update(measures(a,ext))
                if ext=='pp':
                    for role,line in zip(ROLES,a):
                        rows['max_'+role] = ''.join(ROLES[j] for j in np.flatnonzero(line==max(line)))
                    rows['all_rows_strict'] = int(all(rows['max_'+r]==r for r in ROLES))
            matrix[key] = rows
    return matrix,primary


def read_csv(file, models, columns, include=lambda row:True):
    found = {}
    with file.open('r', newline='', encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            if row['model'] in models and include(row):
                key = tuple(row.pop(k) for k in columns)
                require(key not in found,(file.name,'duplicate',key))
                found[key] = {k:v for k,v in row.items() if v!=''}
    return found


def match(expected, observed, label, exact=True):
    require(set(expected)==set(observed),
            (label,'rows',len(expected),len(observed),list(set(expected)^set(observed))[:5]))
    total = 0
    worst = 0.
    for key,values in expected.items():
        got = observed[key]
        if exact:
            require(set(got)==set(values),(label,key,'fields',set(got)^set(values)))
        for name,answer in values.items():
            value = got[name]
            if isinstance(answer,str):
                require(answer==value,(label,key,name,answer,value))
            else:
                error = abs(float(answer)-float(value))
                require(error<=1e-9,(label,key,name,answer,value))
                worst = max(error,worst)
            total += 1
    return total, worst


def compare(root, models, matrix, primary):
    keys = ('model','receiver','cell','edit','group','sample')
    found = read_csv(root/'matrix8.csv',models,keys)
    stats = {'matrix8.csv':match(matrix,found,'matrix8')}
    obs = read_csv(root/'primary8.csv',models,keys[:3])
    stats['primary8.csv'] = match(primary,obs,'primary8')
    # Optional when rotating data are audited without the x-only report.
    if (root/'six7.csv').exists():
        obs = read_csv(root/'six7.csv',models,('model','cell','edit','family'),
                       lambda r:r['sample']=='all')
        equal = {}
        for (model,panel,cell,edit,group,sample),values in matrix.items():
            if panel=='M' and cell in ('PQ','QP') and sample=='all':
                fields = {'D'+k+'_'+suffix:values['Dx'+k+'_'+suffix]
                          for k in ROLES for suffix in ('pp','logit')}
                for ext in ('pp','logit'):
                    fields['C_'+ext] = values['Cx_'+ext]
                equal[model,cell,edit,group] = fields
        stats['six7.csv'] = match(equal,obs,'x-only',False)
    return stats


def audit(root, models=None):
    full = not models
    models = models or tuple(BLOCKS)
    require(len(set(models))==len(models),'repeated model')
    manifest = root/'verified.json'
    hashes = json.loads(manifest.read_text(encoding='utf-8'))['parts'] if manifest.exists() else None
    if full:
        require(hashes is not None and len(hashes)==162,'missing or incomplete verified.json')
        expected_files = {f'{m}_{s}_{f}_0.npz' for m in models for s in range(3) for f in FAMILIES}
        for family in ('work','rotate'):
            require({p.name for p in (root/family).glob('*.npz')}==expected_files,('shards',family))
        require({'parts/'+p.name for p in (root/'parts').glob('*.npz')}==set(hashes),'raw inventory')
    totals = dict(complete=False, sha256={}, work_sha256={}, files=0, B=N, original_parts_verified=0,
                  recorded_hook_checks=0, exact_reuses=0, rotation_panel_predictions=0,
                  shared_x_predictions=0, identity_replays=0, models=list(models), seeds=list(SEEDS))
    matrix,primary = {},{}
    for model in models:
        parts = []
        for seed in range(3):
            tags = program(seed)
            for fam in FAMILIES:
                name = f'{model}_{seed}_{fam}_0.npz'
                original = root/'work'/name
                rotated = root/'rotate'/name
                totals['sha256'][name] = sha(rotated)
                totals['work_sha256'][name] = sha(original)
                with np.load(original,allow_pickle=False) as w, np.load(rotated,allow_pickle=False) as r:
                    batch = dict(r)
                    check_shard(root,name,dict(w),batch,tags,seed==0 and fam=='num',hashes)
                totals['files'] += 1
                totals['original_parts_verified'] += 6
                totals['recorded_hook_checks'] += int(batch['rchecked'].sum())
                totals['exact_reuses'] += int(batch['reused'].sum())*N
                totals['rotation_panel_predictions'] += int(np.count_nonzero(batch['Y_token']>=0))
                totals['shared_x_predictions'] += int(batch['Y_token'][:2,0].size)
                totals['identity_replays'] += int(np.count_nonzero(batch['null_token']>=0))
                parts.append(evaluate(batch))
        summary,endpoints = expected(model,parts)
        matrix.update(summary)
        primary.update(endpoints)
    stats = compare(root,models,matrix,primary)
    totals.update(complete=full, matrix_rows=len(matrix), adjusted_intervals=len(primary),
                  matched_main_fields={k:v[0] for k,v in stats.items()},
                  max_abs_difference={k:v[1] for k,v in stats.items()},
                  primary=[dict(model=m,receiver=panel,cell=cell,**vals)
                           for (m,panel,cell),vals in primary.items()])
    return totals


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--models',nargs='+',choices=tuple(BLOCKS),
                        help='validate selected complete checkpoints, no audit file written')
    args = parser.parse_args()
    report = audit(args.root,args.models)
    if report['complete']:
        dest = args.root/'audit8.json'
        tmp = dest.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        tmp.replace(dest)
    print(json.dumps({k:v for k,v in report.items() if k not in ('sha256','work_sha256','primary')},
                     allow_nan=False,indent=2))
