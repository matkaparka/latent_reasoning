"""Shared, frozen experiment indices. Observations are indexed by, not filtered by, program."""
from design7 import DONORS,RECS,ARMS,SIX,LAYOUTS,BLOCKS,ip
from design import DONORS as OLD
B=48
SPECIAL=('A','plus','minus','tiePlus','tieMinus')
OPS=('keepQ','restoreQ','last','rest','next')
CELLS=LAYOUTS+('PQtoQP','QPtoPQ')+tuple(i+'_'+op for i in ('PQ','QP') for op in OPS)
GROUPS=('PQ','QP','FPQ','PQF','FQP','QPF')
def layouts(key):
    return (key,'s'+key) if key in ('PQ','QP') else (key,)
def tasks(key):
    if key not in ('PQ','QP'):return (key,)
    return (key,'s'+key,key[::-1]+'to'+key)+tuple(key+'_'+op for op in OPS)
def columns(cell):
    return DONORS if cell in ('PQ','QP') else SPECIAL if '_' in cell else OLD
assert sorted(sum((tasks(t) for t in GROUPS),()))==sorted(CELLS)
