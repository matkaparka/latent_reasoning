"""Check integrity and combine raw predictions to two fully paired panels."""
from combine7 import *
from combine7 import combine as original
from design8 import ARMS8,VARIANTS

def combine8(model,seed,fam):
    if not original(model,seed,fam):return False
    name=f'{model}_{seed}_{fam}_0'
    out=root/'rotate'/(name+'.npz')
    files=[root/'parts'/f'{name}_{k}.npz' for k in GROUPS]
    sums=[sha(f) for f in files]
    if out.is_file():
        with np.load(out,allow_pickle=False) as saved:
            if saved['part_sha'].tolist()==sums:return True
    with np.load(root/'work'/(name+'.npz'),allow_pickle=False) as w:
        data={k:w[k] for k in w.files if not k.startswith(('Y_','base_','null_'))}
        data.update(variants=VARIANTS,donors=SIX,arms=ARMS8,rchecked=[],reused=[])
        shapes=dict(Y=(len(CELLS),6,10,6,B),base=(len(LAYOUTS),6,16,B),null=(len(LAYOUTS),6,10,B))
        for kind,dims in shapes.items():
            data[kind+'_token']=np.full(dims,-1,np.int32)
            data[kind+'_score']=np.full(dims+(10,),np.nan,np.float32)
        for key,f in zip(GROUPS,files):
            core=key in ('PQ','QP')
            with np.load(f,allow_pickle=False) as r:
                assert tuple(r['variants'])==(VARIANTS if core else VARIANTS[:3])
                tests=seed==0 and fam=='num'
                assert int(r['rchecked'])==(27 if core else 3)*tests
                assert int(r['reused'])==(0 if tests else {'PQ':360,'QP':36}.get(key,0))
                for field in ('rchecked','reused'):data[field].append(int(r[field]))
                for kind in shapes:
                    names=CELLS if kind=='Y' else LAYOUTS
                    ix=[names.index(n) for n in (tasks(key) if kind=='Y' else layouts(key))]
                    for k in (kind+'_token',kind+'_score'):
                        z=r['R'+k]
                        data[k][ix,:z.shape[1]]=z
        for kind,dims in shapes.items():
            tok=data[kind+'_token']
            sc=data[kind+'_score']
            present=np.zeros(dims[:2],bool)
            present[:,:3]=True
            present[:2,:]=True
            assert np.all(tok[present]>=0) and np.all(tok[~present]==-1)
            assert np.isfinite(sc[present]).all() and np.isnan(sc[~present]).all()
        for ext in ('token','score'):
            y,base,z=(data[k+'_'+ext] for k in ('Y','base','null'))
            assert np.array_equal(z,base[:,:,:10],equal_nan=True)
            assert np.array_equal(y[:2,0],w['Y_'+ext][:2,:,-6:])
            assert np.array_equal(base[:,0],w['base_'+ext][:,[ARMS.index(k) for k in ARMS8]])
            assert np.array_equal(base[:2,:3,:, ...][:,:,10:],base[:2,3:,10:])
            assert np.array_equal(y[CELLS.index('PQ_keepQ'),:3],y[0,:3])
            assert np.all(y[CELLS.index('PQ_restoreQ'),:3]==y[0,:3,:1])
            for k in ('PQ','QP'):
                for op in ('keepQ','restoreQ'):
                    assert np.array_equal(y[CELLS.index(k+'_'+op),:3,0],y[CELLS.index(k),:3,0])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.part').open('wb') as h:np.savez_compressed(h,**data)
    out.with_suffix('.part').replace(out)
    print(name,'rotation verified',sum(data['rchecked']), 'direct',sum(data['reused']),'exact reuses',flush=True)
    return True

def main():
    jobs=[combine8(m,s,f) for m in BLOCKS for s in ip.SEEDS for f in ip.FAM]
    print('Merged',sum(jobs),'of',len(jobs))
    return sum(jobs)
if __name__=='__main__':main()
