"""Readable checks for the three paired analyses, from recomputed files only."""
from pathlib import Path
import csv
import sys
folder=Path(__file__).resolve().parent/'results'
def read(file):
    with (folder/(file+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def row(rows,**kw):
    found,=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    return found
def summarize(name):
    l={'l8':16,'q4':24,'q27':51}[name]
    cyc=read('cycles_'+name)
    pay=read('payload_'+name)
    ci=read('cycles_ci_'+name)
    pi=read('payload_ci_'+name)
    def score(r,*keys):
        return ' '.join(f'{float(r[k]):.3f}' for k in keys)
    def track(r):return ' '.join(r[k] for k in ['n','old_room','follow_target','follow_off','specific','follow_opposite','pair_both_follow','pair_both_specific'])
    print(name,'-- cycles: A intact, original, room, rule, D | tracking: n old target off specific opposite both both-specific | net pp')
    for k in ('pooled','num','cn','gr','seed0','seed1','seed2','clean','clean_matched','strict'):
        opts=dict(mode='strict' if k=='strict' else 'token',subset='pooled' if k=='strict' else k,layer=l,scope='all')
        c=row(cyc,**opts)
        p=row(pay,donor='cycle',**opts)
        print(k,score(c,'base_A','original','room','rule','D'),'|',track(p),'|',score(p,'primary_pp'))
    print('Extra sensitivity | tracking | net pp, marginal')
    for k in ('d0','d_nonzero','plus','minus'):
        p=row(pay,donor='cycle',layer=l,mode='token',subset=k,scope='all')
        print(k,track(p),score(p,'primary_pp','marginal_pp'))
    print('Donor | tracking | net pp, marginal')
    for d in ('cycle','unrelated','P','Q','A','intact'):
        p=row(pay,donor=d,layer=l,mode='token',subset='pooled',scope='all')
        print(d,track(p),score(p,'primary_pp','marginal_pp'))
    print('layer scope D primary P_only Q_only edit G H CU_net logit_D logit_room logit_rule original')
    for n in range(l-1,l+3):
        for scope in ['last','rest','all']:
            opts=dict(layer=n,scope=scope,mode='token',subset='pooled')
            c=row(cyc,**opts)
            p=row(pay,donor='cycle',**opts)
            print(n,scope,score(c,'D'),score(p,'primary_pp'),score(c,'P_only','Q_only','edit','G','H','CU_net','logit_D','logit_room','logit_rule','original'))
    for k in ('D','logit_D'):
        for scope in ('all','all-last'):
            print(k,scope,score(row(ci,family='pooled',layer=l,scope=scope,measure=k),'mean','lo','hi'))
    for k in ('primary_pp','marginal_pp','aligned_pp','specific_pct'):
        print(k,score(row(pi,mode='token',donor='cycle',layer=l,subset='pooled',scope='all',measure=k),'mean','lo','hi'))
if __name__=='__main__':
    for name in sys.argv[1:] or ['q27','q4','l8']:summarize(name)
