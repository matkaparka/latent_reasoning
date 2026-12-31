"""Construct the three fresh-program appendix tables directly from the recounts."""
from pathlib import Path
import csv

root = Path(__file__).resolve().parent
results = root/'fixed'/'results'
models = [('q27','Qwen 27B','51'), ('q4','Qwen 4B','24'), ('l8','Llama 8B','16')]

def read(name):
    with (results/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def val(x):
    return ('%.2f'%float(x)).replace('-',r'$-$')

def row(*cols):
    return ' & '.join(map(str,cols))+r'\\'

def build():
    glyph, donors, batch = [], [], []
    paired = {(a['model'],a['measure'],a['family']):a for a in read('paired_models') if not a['subtract']}
    for m,name,layer in models:
        def main(a):
            return a['layer']==layer and a['mode']=='token' and a['scope']=='all'
        p = {(a['subset'],a['donor']):a for a in read('payload_'+m) if main(a)}
        c = {a['subset']:a for a in read('cycles_'+m) if main(a)}
        if glyph:
            glyph.append(r'\midrule')
        for fam,alphabet in [('num','Digits'),('cn','Chinese'),('gr','Greek')]:
            a = p[fam,'cycle']
            assert a['n']=='1536'
            def ci(metric,k):
                b=paired[m,metric,fam]
                assert abs(float(b['mean'])-float(k))<1e-8
                return f"{val(b['mean'])} [{val(b['lo'])}, {val(b['hi'])}]"
            glyph.append(row(name,alphabet,a['old_room'],a['follow_target'],a['follow_off'],
                             ci('tracking',a['primary_pp']),ci('D',c[fam]['D'])))
        a = c['pooled']
        batch.append(row(name, *[val(a[k]) for k in ('base_A','base_plus','base_minus')],
                         *[val(p['seed'+str(i),'cycle']['primary_pp']) for i in range(3)],
                         *[val(c['seed'+str(i)]['D']) for i in range(3)]))
    for donor,desc in [('cycle','Joint cycle'),('unrelated','Unrelated cycle'),('P',r'$p$ only'),
                       ('Q',r'$q$ only'),('A','Original donor'),('intact','No transplant')]:
        entries = []
        for m,_,layer in models:
            a, = [x for x in read('payload_'+m) if x['donor']==donor and x['subset']=='pooled' and main(x)]
            entries.extend([a['follow_target'],a['follow_off'],val(a['primary_pp'])])
        donors.append(row(desc,*entries))
    return dict(glyph='\n'.join(glyph),batch='\n'.join(batch),donors='\n'.join(donors))

if __name__=='__main__':
    src = root.parent/'fresh.tex'
    if not src.is_file():
        src=root/'table_rows.txt'
    tex = src.read_text(encoding='utf8')
    for tag,items in build().items():
        table=tex.split(r'\label{tab:'+tag+'}')[1].split(r'\bottomrule')[0]
        assert table.split(r'\midrule',1)[1].strip()==items,tag
        print('Checked appendix table',tag)
