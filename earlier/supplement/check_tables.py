"""Validate typeset numerical rows against archived CSVs. No weights or nonstandard packages."""
import csv
import re
from pathlib import Path
from functools import lru_cache
from statistics import mean

ROOT = Path(__file__).resolve().parent
@lru_cache(None)
def data(phase, filename):
    path = Path(f'phase{phase}/results/{filename}.csv') if phase else Path(filename+'.csv')
    source = ROOT/path
    if not source.exists():
        source = ROOT/'reports'/path
    with source.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))

def get(phase, filename, **filters):
    rows = [r for r in data(phase,filename) if all(r[k]==v for k,v in filters.items())]
    assert len(rows)==1, (filename,filters,len(rows))
    return rows[0]

def numbers(row, keys):
    return [100*float(row[k]) for k in keys.split()]

tables_checked = set()

@lru_cache(None)
def table(name, label):
    source = ROOT.parent/(name+'.tex')
    if not source.is_file():
        source = ROOT/'table_rows.txt'
    text = source.read_text(encoding='utf-8')
    marker = r'\label{tab:'+label+'}'
    assert text.count(marker)==1, (source.name,label,text.count(marker))
    rows = text.split(marker,1)[1].split(r'\bottomrule',1)[0]
    tables_checked.add(label)
    return rows

count = 0
def compare(source, tag, expected, precision=None):
    global count
    row, = [s for s in source.splitlines() if s.startswith(tag+' &')]
    printed = [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?',row[len(tag):])]
    assert len(printed)==len(expected), (tag,printed,expected)
    places = precision if precision is not None else [2]*len(expected)
    assert len(places)==len(expected)
    for actual,value,digits in zip(printed,expected,places):
        tolerance = 0 if digits==0 else 0.5*10**(-digits)+1e-7
        assert abs(actual-value) <= tolerance, (tag,actual,value)
        count+=1

for m, phase, short, name, depth in [
    ('q4',1,'Qwen 4B','Qwen3-4B',36),
    ('l8',1,'Llama 8B','Llama-3.1-8B-Instruct',32),
    ('q27',2,'Qwen 27B','Qwen3.8-27B',64)]:
    def cross(family='pooled'):
        return get(2,'cross_model',model=m,minus='',heldout='all',family=family)
    pooled = cross()
    folds = [get(phase,'fold_check',model=m,heldout=i,family='pooled')
             for i in ('931271','931283','931291')]
    assert pooled['blocks']=='+'.join(f['block'] for f in folds)
    block, = {int(f['block']) for f in folds}
    compare(table('transfer','cross'), name, [block,depth]+numbers(pooled,
            'clean clean_donor room shuffle transfer transfer_lo transfer_hi'))
    compare(table('details','targets'), short,
            numbers(pooled,'null other rewrite')+[100*mean(float(f['swap']) for f in folds)]
            +[100*float(f['difference']) for f in folds])
    compare(table('details','rooms'), short,
            sum((numbers(cross(f),'room transfer') for f in ('num','cn','gr')),[]))
    def acc(arm):
        return 100*float(get(phase,'down_run/down_arms',model=m,seed='pooled',
                             family='all',arm=arm)['Sa'])
    contrast = get(phase,'down_run/down_contrasts',model=m,seed='pooled',
                   arm='A_raw',control='A_raw_peer',metric='Sa')
    compare(table('reuse','receiver'),short,[acc(a) for a in
            ('plain','gold','A_hard','A_soft','A_raw','A_raw_peer')]
            +numbers(contrast,'change lo95 hi95'))
    selected = [get(phase,'calib/calib_selected',model=m,family='all',goal='missing',
                  seed=str(i),dose='raw',rule='rank') for i in range(3)]
    assert all(float(c['gain'])==2 for c in selected)
    steering=[int(c['layer']) for c in selected]
    compare(table('details','steer'), short,steering+[
        100*float(get(phase,'verify/verify_arms',model=m,book='pooled',seed='all',
                      family='all',arm='1_pos',rule=r)[key])
        for key in ('A_x','CU_missing') for r in ('token','rank')])

for i,(setting,old) in enumerate([('pforty','40_big'),('peight','48_pos')]):
    initial,new=[],[]
    for code in ('01234567','23456789'):
        for key,rule,endpoint in [('A_x','token','A_x_correct'),('CU_missing','token','CU_missing'),
                                  ('CU_missing','rank','CU_strict_rank')]:
            if code=='23456789' and key=='A_x':
                continue
            initial.append(float(get(0,'outcomes',rooms='pooled',exit_code=code,
                                     arm=old,outcome=endpoint)['percent']))
            new.append(100*float(get(2,'fixed/fixed_arms',seed='all',family='all',
                             book=code,arm=str(i)+'_pos',rule=rule)[key]))
    compare(table('experiments','initialrep'),'256 initial & '+chr(92)+setting,initial)
    compare(table('experiments','initialrep'),'768 shared & '+chr(92)+setting,new)
    compare(table('identification','rep'),chr(92)+setting,new)

for key,raw,peer,n in [('all',288,194,2304),('0',264,176,294),('nonzero',24,18,2010)]:
    r=get(2,'supp/key_bias',key=key)
    assert [int(r[k]) for k in ('joint_raw_count','joint_peer_count','observations')]==[raw,peer,n]

# Recover raw full-vocabulary hit counts at the selected block and the next.
import statistics
raw = [s for s in table('robustness','raw').splitlines()
       if '&' in s and 'Model' not in s]
assert len(raw)==6
for row,(m,phase,block) in zip(raw, [('q4',1,24), ('q4',1,25), ('l8',1,16),
                                      ('l8',1,17),('q27',2,51),('q27',2,52)]):
    cells = [int(s.strip().replace(',','')) for s in row.rstrip('\\').split('&')[1:]]
    def causal(arm,quantity):
        c = get(phase,'causal_report',model=m,seed='all',rule='bare',arm=arm,layer=str(block))
        n = 3*int(c['programs'])
        assert n==2304
        return round(n*float(c[quantity]))
    actual = [block,causal('rewrite','token_change')]+[
        causal(arm,'patched_target') for arm in ('rewrite','swap','edit')]
    assert actual==cells, (m,block,cells,actual)
    count += len(cells)
# Always reading key 0 succeeds exactly on the programs with key 0.
rows = table('reuse','strict').splitlines()
for tag,key in [('0','0'),('1--7','nonzero'),('All','all')]:
    row, = [r for r in rows if r.startswith(tag+' &')]
    obs = [int(s.strip().replace(',','')) for s in row.rstrip('\\').split('&')[1:]]
    v=get(2,'supp/key_bias',key=key)
    target=[int(v[f]) for f in ('observations','joint_raw_count','joint_peer_count')]
    target.append(0 if key=='nonzero' else int(get(2,'supp/key_bias',key='0')['observations']))
    assert obs==target,(obs,target)
    count+=len(obs)
rates=[statistics.mean(100*float(get(2,'supp/key_bias',key=str(i))[k]) for i in range(8))
       for k in ('joint_raw','joint_peer')]
assert [round(r,2) for r in rates]==[12.39,8.30]


# Check the independently reconstructed records when the paired script has run.
paired=ROOT/'paired'/'results'
if (paired/'equal_key.csv').is_file():
    def read_output(name):
        with (paired/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    def confirm(a,b):
        if str(a)!=str(b):
            assert abs(float(a)-float(b))<1e-9, (a,b)
    for filename,original,keys in [
        ('cross_model','cross_model',['model','minus','heldout','family']),
        ('key_bias','supp/key_bias',['key'])]:
        refs=data(2,original)
        recomputed=read_output(filename)
        assert len(refs)==len(recomputed)
        for row in recomputed:
            ref=get(2,original,**{k:row[k] for k in keys})
            for k,expected in ref.items():
                confirm(row[k],expected)
    for m,phase in [('q4',1),('l8',1),('q27',2)]:
        row,=read_output('receiver_'+m)
        for arm in ('plain','gold','A_hard','A_soft','A_raw','A_raw_peer','blank','zero'):
            confirm(row[arm],get(phase,'down_run/down_arms',model=m,seed='pooled',
                                 family='all',arm=arm)['Sa'])
        for control,label in [('A_raw_peer','peer'),('blank','blank'),('zero','zero')]:
            ref=get(phase,'down_run/down_contrasts',model=m,seed='pooled',arm='A_raw',
                    control=control,metric='Sa')
            for suffix,key in [('', 'change'),('_lo','lo95'),('_hi','hi95')]:
                confirm(row['raw_minus_'+label+suffix],ref[key])
    for row in read_output('fixed'):
        arm={'40':'0_pos','48':'1_pos'}[row['layer']]
        book={'0-7':'01234567','2-9':'23456789'}[row['exits']]
        for column,rule,metric in [('intact','token','A_x'),('token','token','CU_missing'),
                                   ('rank','rank','CU_missing')]:
            confirm(row[column],get(2,'fixed/fixed_arms',seed='all',family='all',
                    book=book,arm=arm,rule=rule)[metric])
    for r in read_output('raw_counts'):
        m=r['model']
        for k,arm,metric in [('changed','rewrite','token_change'),('rewrite','rewrite','patched_target'),
                             ('swap','swap','patched_target'),('q_edit','edit','patched_target'),
                             ('replay','rewrite','null_target'),('other','rewrite','other_target')]:
            expected=get(2 if m=='q27' else 1,'causal_report',seed='all',rule='bare',model=m,
                         layer=r['block'],arm=arm)
            assert int(r[k])==round(float(expected[metric])*int(r['trials']))
    print('Reconstructed estimates match the independently archived model, key, receiver and steering reports.')

# Compare the three-cycle table against counts and the grouped paired intervals.
def measure(family,scope):
    return get(0,'cycles/expected/estimates',family=family,layer='51',scope=scope,measure='D')
def interval(row):
    return [float(row[k]) for k in ['mean','lo','hi']]
def outcomes(family,layer,scope):
    return get(0,'cycles/expected/outcomes',mode='token',subset=family,layer=str(layer),scope=scope)
for family,tag in zip(('num','cn','gr','pooled'),('Digits','Chinese','Greek','All')):
    n=int(outcomes(family,51,'all')['cycle_trials'])
    fields=[n]
    for scope in ('last','all'):
        r=outcomes(family,51,scope)
        assert float(r['ctrl_room'])==float(r['ctrl_rule'])==0
        fields.extend(round(n*float(r[k])/100) for k in ('room','rule'))
        fields.extend(interval(measure(family,scope)))
    fields.extend(interval(measure(family,'all-last')))
    compare(table('pilot','cycle'),tag,fields)
for layer in range(50,54):
    for scope,caption in [('last','final'),('rest','preceding'),('all','full')]:
        if scope=='rest' and layer!=51:continue
        r=outcomes('pooled',layer,scope)
        expected=[round(46.08*float(r[k])) for k in ('original','room','rule','outside_three','P_only','Q_only')]
        compare(table('robustness','cyclecounts'),f'{layer} {caption}',expected)
for layer,room,exit_acc in [(40,99.13,97.18),(51,93.75,98.65),(52,93.49,100.)]:
    for readout,expected in (('Ax_room',room),('Ax_exit',exit_acc)):
        actual=get(2,'probe_report',seed='all',layer=str(layer),readout=readout)
        assert abs(100*float(actual['read'])-expected)<.00501
for digit in range(8):
    rr=get(2,'supp/key_bias',key=str(digit))
    counts=[int(rr[k]) for k in ['observations','hit_blank_count','hit_raw_count','hit_peer_count','joint_raw_count','joint_peer_count']]
    delta=numbers(rr,'joint_raw_minus_peer joint_raw_minus_peer_lo joint_raw_minus_peer_hi')
    compare(table('reuse','addresses'),str(digit),counts+delta)
rr=get(2,'supp/key_bias',key='nonzero_pair')
assert [int(rr[k]) for k in ('observations','joint_raw_count','joint_peer_count')]==[1728,23,16]
# Fresh programs. All files in fixed/results are produced by the CPU recount
# and the crossed comparison before this script runs.
def fresh(filename, **filters):
    return get(0,'fixed/results/'+filename,**filters)

def trial_counts(row, names, n):
    result=[]
    for key in names.split():
        hits = n*float(row[key])/100
        assert abs(hits-round(hits))<1e-8, (key,hits)
        result.append(round(hits))
    return result

for model,tag,block,following in [('q27','Qwen 27B',51,(52,)),
                                   ('q4','Qwen 4B',24,(25,)),
                                   ('l8','Llama 8B',16,(17,18))]:
    def full(layer):
        f = dict(mode='token',subset='pooled',layer=str(layer),scope='all')
        c = fresh('cycles_'+model,**f)
        p = fresh('payload_'+model,donor='cycle',**f)
        assert int(c['cycle_trials'])==int(p['n'])==4608
        assert int(c['renderings'])==int(p['pair_n'])==2304
        return c,p

    c,p=full(block)
    n=int(p['n'])
    track=[int(p[k]) for k in ('old_room','follow_target','follow_off','specific')]
    assert track[0]==trial_counts(c,'room',n)[0] and track[3]<=track[1]<=track[0]
    main=[block]+track
    for metric,delta in [('primary_pp',track[1]-track[2]),
                         ('marginal_pp',int(p['target_d'])-int(p['off_d']))]:
        summary=fresh('payload_ci_'+model,mode='token',subset='pooled',donor='cycle',
                      layer=str(block),scope='all',contrast='level',measure=metric)
        assert int(summary['n'])==n and int(summary['draws'])==10000
        triplet=interval(summary)
        assert abs(triplet[0]-float(p[metric]))<1e-8
        assert abs(triplet[0]-100*delta/n)<1e-8
        main.extend(triplet)
    compare(table('transfer','main'),tag,main,[0]*5+[2]*6)

    # X counts all new-digit hits at the two within-cycle addresses. It
    # differs from aligned_pp, which also requires an old room hit.
    crossed=fresh('crossed',model=model)
    match,other=int(crossed['aligned']),int(crossed['opposite'])
    assert (int(crossed['n']),match,other)==(n,int(p['target_d']),int(p['opposite_d']))
    contrast=[float(crossed[k]) for k in ('pp','lo','hi')]
    assert abs(contrast[0]-100*(match-other)/n)<1e-8
    compare(table('cycles','within'),tag,[match,other]+contrast,[0,0,2,2,2])

    hits=trial_counts(c,'original room rule ctrl_room ctrl_rule',n)
    direction=100*(hits[1]-hits[2]-hits[3]+hits[4])/n
    assert abs(direction-float(c['D']))<1e-8
    last=fresh('cycles_'+model,mode='token',subset='pooled',layer=str(block),scope='last')
    for scope,metric in [('all',direction),('all-last',direction-float(last['D']))]:
        summary=fresh('cycles_ci_'+model,family='pooled',layer=str(block),scope=scope,measure='D')
        triplet=interval(summary)
        assert abs(triplet[0]-metric)<1e-8
        hits.extend(triplet)
    compare(table('profiles','direction'),tag,hits,[0]*5+[2]*6)

    for layer in (block,)+following:
        c,p=full(layer)
        row=[float(c['D']),float(p['primary_pp'])]
        row.extend(float(c[k]) for k in ('logit_room','logit_rule','P_only','Q_only','edit'))
        assert abs(row[2]-row[3]-float(c['logit_D']))<1e-8
        compare(table('profiles','layercontrols'),tag+' & '+str(layer),row,[2,2,3,3,2,2,2])
        count+=1  # The block ID was used as part of the exact row label.

# Check the unsteered and calibrated operating points independently of
# whether the release contains the narrative or just the TeX table rows.
subset=dict(model='q27',seed='all',family='all',book='01234567',rule='token')
base=get(2,'fixed/fixed_arms',arm='base',**subset)
calibrated=get(2,'verify/verify_arms',arm='0_pos',**subset)
assert [int(base[k]) for k in ('n','CU_direct_count','CU_missing_count')]==[2304,2304,0]
assert int(calibrated['n'])==2304
assert [round(x,2) for x in numbers(calibrated,'CU_missing A_x')]==[20.83,24.83]
print(f'Passed {count} numeric entries in {len(tables_checked)} tables, '
      'selected probes, unsteered and calibrated baselines, and equal-key scores.')
