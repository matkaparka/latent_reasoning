"""Verify all four crossed-layout cells and the nine bootstrap intervals."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE/'order6'/'phase6'/'results'
MODELS = [('q27','Qwen 27B'),('q4','Qwen 4B'),('l8','Llama 8B')]
LAYOUT = {'0':'PQ','1':'QP'}


def read(file):
    with (DATA/file).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def primary(row):
    return tuple(row[k] for k in ('donor','family','sample','edit')) == ('tie','pooled','all','novel')


def fmt(x):
    return f'{float(x):.2f}'


def line(*values):
    return (' & '.join(values)+r'\\').strip()


def build():
    cells={(r['model'],r['cell']):r for r in read('cells6.csv') if primary(r)}
    intervals={(r['model'],r['contrast']):r for r in read('effects6.csv')
               if primary(r) and r['measure']=='X_pp' and r['contrast'] in ('donor','recipient','interaction')}
    same={(r['model'],r['cell']):r['percent'] for r in read('compatible6.csv')
          if r['sample']=='all' and r['measure']=='original_correct'}
    assert len(cells)==len(same)==12 and len(intervals)==9
    upper=[]
    lower=[]
    for m,label in MODELS:
        if upper:upper.append(r'\midrule')
        for c in ['00','01','10','11']:
            r=cells[m,c]
            assert r['D']+r['R']==c
            assert (r['n'],r['units'],r['n42'])==('9216','2304','768')
            assert abs(100*(int(r['target'])-int(r['opposite']))/9216-float(r['X_pp']))<1e-10
            upper.append(line(label if c=='00' else '',LAYOUT[c[0]],LAYOUT[c[1]],fmt(same[m,c]),
                              r['target'],r['opposite'],fmt(r['X_pp']),r['coherent14'],r['coherent42']))
        fields=[]
        for term in ['donor','recipient','interaction']:
            r=intervals[m,term]
            fields.append('{} [{}, {}]'.format(*(fmt(r[k]) for k in ['mean','lo_bonf','hi_bonf'])))
        lower.append(line(label,*fields))
    return [upper,lower]


def validate():
    source=HERE.parent/'crossorder.tex'
    if not source.is_file():source=HERE/'table_rows.txt'
    parts=source.read_text(encoding='utf8').split(r'\label{tab:crossedlayouts}')
    assert len(parts)==2
    actual=parts[1].split(r'\bottomrule',2)
    assert len(actual)==3
    for i,expected in enumerate(build()):
        lines=actual[i].split(r'\midrule',1)[1].strip().splitlines()
        assert [s.strip() for s in lines]==expected,('crossedlayouts',i,lines,expected)
    print('Checked crossedlayouts, 12 cells and 9 adjusted contrasts.')


if __name__=='__main__':validate()
