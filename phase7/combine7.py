"""Combine only complete balanced program blocks. All arrays are paired in the same order."""
from schema7 import *
from design7 import make
from pathlib import Path
import numpy as np,json,hashlib
root=Path(__file__).resolve().parent/'results'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def combine(model,seed,fam):
    name=f'{model}_{seed}_{fam}_0'
    out=root/'work'/(name+'.npz')
    files=[root/'parts'/f'{name}_{k}.npz' for k in GROUPS]
    if not all(f.is_file() for f in files):return False
    sums=[sha(f) for f in files]
    if out.is_file():
        with np.load(out,allow_pickle=False) as saved:
            if saved['part_sha'].tolist()==sums:return True
    group=ip.data(seed,8,'test')
    _,aux=make(group,seed)
    data={k:v[:B] for k,v in aux.items()}
    for k in ('x','j','u','P','Q','po','qo'):data[k]=group[k][:B]
    data.update(donors=DONORS,recipients=RECS,arms=ARMS,layouts=LAYOUTS,cells=CELLS,part_sha=sums)
    for kind,dims in [('Y',(len(CELLS),len(RECS),len(DONORS),B)),('base',(len(LAYOUTS),len(ARMS),B)),('null',(len(LAYOUTS),len(RECS),B))]:
        data[kind+'_token']=np.full(dims,-1,np.int32)
        data[kind+'_score']=np.full(dims+(10,),np.nan,np.float32)
    for k in ('gpu','seconds','checked'):data[k]=[]
    for key,f in zip(GROUPS,files):
        with np.load(f,allow_pickle=False) as r:
            assert tuple(r['layouts'])==layouts(key) and tuple(r['cells'])==tasks(key)
            assert np.array_equal(data.setdefault('bare',r['bare']),r['bare'])
            assert int(r['checked'])==int(seed==0 and fam=='num')*len(tasks(key))
            for k in ('gpu','seconds','checked'):data[k].append(r[k].item())
            for kind in ('Y','base','null'):
                names=CELLS if kind=='Y' else LAYOUTS
                ix=[names.index(n) for n in (tasks(key) if kind=='Y' else layouts(key))]
                for k in (kind+'_token',kind+'_score'):data[k][ix]=r[k]
    for i,k in enumerate(CELLS):
        expected=[d in columns(k) for d in DONORS]
        for j,on in enumerate(expected):
            assert np.all((data['Y_token'][i,:,j]>=0)==on)
            assert np.all(np.isfinite(data['Y_score'][i,:,j])==on)
    for part in ('token','score'):
        old=data['base_'+part]
        assert np.array_equal(data['null_'+part],old[:,[ARMS.index(g) for g in RECS]])
        assert np.isfinite(old).all()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.part').open('wb') as h:np.savez_compressed(h,**data)
    out.with_suffix('.part').replace(out)
    print(name,'validated',int(sum(data['seconds'])),'card seconds',flush=True)
    return True
def main():
    jobs=[combine(m,s,f) for m in BLOCKS for s in ip.SEEDS for f in ip.FAM]
    print('Merged',sum(jobs),'of',len(jobs))
    return sum(jobs)
if __name__=='__main__':main()
