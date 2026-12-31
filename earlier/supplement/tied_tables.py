"""Regenerate nine tables from the phase-five recount or check their typeset rows."""
from pathlib import Path
import csv
from functools import lru_cache
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE/'tied'/'results'
MODELS=(('q27','Qwen 27B'),('q4','Qwen 4B'),('l8','Llama 8B'))
TESTS=(('cycle','Cycle','unrelated'),('tie','Shared','tieO'))

@lru_cache(None)
def load(model,file):
    with (ROOT/f'{file}5_{model}.csv').open(encoding='utf-8-sig',newline='') as f:
        cols=['site','donor','mode','edit','subset']
        if file=='ci':cols+=['measure']
        data={}
        for r in csv.DictReader(f):
            key=tuple(r[c] for c in cols)
            assert key not in data
            data[key]=r
        return data

def get(m,donor,edit='novel',site='main',group='pooled',mode='token'):
    return load(m,'sweep' if edit=='sweep' else 'summary')[site,donor,mode,edit,group]

def interval(m,donor,metric='X_pp',edit='novel',site='main',group='pooled'):
    return load(m,'ci')[site,donor,'token',edit,group,metric]

def fmt(x,digits=2):
    s=f'{float(x):.{digits}f}'
    if float(s)==0:s=s.lstrip('-')
    return s.replace('-',r'$-$')

def ci(row,adjust=False):
    suffix='_bonf' if adjust else ''
    return '{} [{}, {}]'.format(*(fmt(row[k]) for k in ('mean','lo'+suffix,'hi'+suffix)))

def row(*values):
    return ' & '.join(map(str,values))+r'\\'

def build():
    result={k:[] for k in ['sameq','sweep','robust5','controls5','family5','design5','fourteen','ordercontrols','bound5']}
    with (ROOT/'order5.csv').open(encoding='utf8', newline='') as f:
        extra={(r['model'],r['donor'],r['sample'],r['measure']):r for r in csv.DictReader(f) if r['family']=='pooled'}
    with (ROOT/'paired_bounds.csv').open(encoding='utf8', newline='') as f:
        bounds={(r['model'],r['donor'],r['layout']):r for r in csv.DictReader(f)}
    for m,name in MODELS:
        def pair(d,metric,clean='all'):
            return extra[m,d,clean,metric]

        if m!=MODELS[0][0]:
            for k,v in result.items():v.append(r'\midrule')
        for layout,order in [('PQ','pq'),('QP','qp')]:
            b=bounds[m,'tie',layout]
            nul=bounds[m,'tieO',layout]
            cyc=bounds[m,'cycle',layout]
            assert int(b['pairs'])==9216 and int(b['outputs'])==18432
            assert int(b['favors'])-int(b['opposes'])==int(pair('tie','X_pp')[order+'_count'])
            assert int(b['coherent_both'])==int(pair('tie','coherent_both')[order+'_count'])
            result['bound5'].append(row(name,layout,b['favors'],b['opposes'],b['other_flips'],b['disagree'],
                '{} [{}, {}]'.format(*(fmt(b['pair_min_error_pct'+s]) for s in ['','_lo','_hi'])),
                fmt(nul['pair_min_error_pct']),b['all3_coherent'],cyc['all3_coherent']))
        for d,tag,ctrl in TESTS:
            joint=pair(d,'coherent_both')
            four=pair(d,'all_four_target')
            both=pair(d,'X_pp','common_clean')
            assert int(joint['n'])==2304
            result['fourteen'].append(row(name,tag,four['pq_count'],four['qp_count'],joint['pq_count'],joint['qp_count'],
                '{} [{}, {}]'.format(*(fmt(joint[key]) for key in ['delta_pp','delta_lo','delta_hi'])),
                both['units'],fmt(both['pq']),fmt(both['qp'])))
            e=get(m,d)
            assert int(e['n'])==9216
            x=interval(m,d)
            paired=interval(m,d+'-'+ctrl)
            assert abs(float(x['mean'])-float(e['X_pp']))<1e-9
            result['sameq'].append(row(name,tag,e['target_d'],e['opposite_d'],ci(x,True),ci(paired),
                                      fmt(e['X_logit'],3)))
            sweep=get(m,d,'sweep')
            assert int(sweep['n'])==4608
            result['sweep'].append(row(name,tag,sweep['both_target'],sweep['both_opposite'],
                sweep['both_off'],ci(interval(m,d,'double_X_pp','sweep')),fmt(sweep['label_X_pp']),sweep['specific']))
            clean=get(m,d,group='clean')
            result['robust5'].append(row(name,tag,fmt(get(m,d,'duplicate')['X_pp']),
                ci(interval(m,d,edit='novel-duplicate')),fmt(get(m,d,site='reverse')['X_pp']),
                ci(interval(m,d,site='reverse-main')),fmt(get(m,d,site='next')['X_pp'])))
            family=[' / '.join(fmt(get(m,d,site=s,group=g)['X_pp']) for s in ('main','reverse'))
                    for g in ('num','cn','gr')]
            result['family5'].append(row(name,tag,*family,*[fmt(get(m,d,group=g)['X_pp']) for g in
                ['seed0','seed1','seed2']],clean['n'],fmt(clean['X_pp'])))
            old=get(m,d,'duplicate')
            assert int(old['n'])==4608
            base=lambda col: fmt(int(old[col])*100/4608)
            result['design5'].append(row(name,tag,base('base_A'),base('base_donor'),old['old_room'],
                old['old_opposite'],old['old_answer'],fmt(e['primary_pp']),fmt(e['marginal_pp']),
                fmt(get(m,d,mode='strict')['X_pp'])))
        for d,tag in [('cycle','Cycle'),('unrelated','Other cycle'),('tie','Shared'),('tieO','Other shared'),
                      ('P',r'$p$ only'),('Q',r'$q$ only'),('A','Original'),('intact','Intact')]:
            e=get(m,d)
            if d in ('cycle','tie','P','Q','unrelated','tieO'):
                results=[pair(d,k) for k in ['base_A','base_donor','X_pp','old_hit']]
                assert abs(float(results[2]['pq'])-float(e['X_pp']))<1e-9
                assert abs(float(results[2]['qp'])-float(get(m,d,site='reverse')['X_pp']))<1e-9
                result['ordercontrols'].append(row(name,tag,*[fmt(q[key]) for q in results for key in ('pq','qp')]))
            result['controls5'].append(row(name,tag,e['target_d'],e['opposite_d'],e['off_d'],
                fmt(e['X_pp']),fmt(e['marginal_pp']),fmt(e['X_d'],3),fmt(e['X_a'],3),fmt(e['X_logit'],3)))
    return {k:'\n'.join(v) for k,v in result.items()}

def validate():
    for tag,expected in build().items():
        p=HERE.parent/('primarytable.tex' if tag=='sameq' else 'tiedmethods.tex')
        if not p.exists():p=HERE/'table_rows.txt'
        text=p.read_text(encoding='utf8')
        body=text.split(r'\label{tab:'+tag+'}')[1].split(r'\bottomrule')[0]
        assert body.split(r'\midrule',1)[1].strip()==expected,tag
        print('Checked table',tag)

if __name__=='__main__':validate()
