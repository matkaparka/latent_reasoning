"""Post hoc comparison by location of a fixed edit within the candidate pair."""
from pathlib import Path
import csv
import sys
import numpy as np
base=Path(__file__).resolve().parent
if (base/'tied').is_dir():
    base=base/'tied'
sys.path.insert(0,str(base))
import inputs_phase as ip

def counts(root,model):
    # Group by the edited address. Compare donors on exactly the same recipient.
    a=np.zeros((2,2,2,2,3),dtype=int)  # layout, donor type, relative position, label, n/match/opposite
    for batch in ip.SEEDS:
        tables=ip.data(batch,8,'test')
        pos=np.argsort(tables['qo'],axis=1)
        for family in ip.FAM:
            with np.load(root/f'{model}_{batch}_{family}.npz',allow_pickle=False) as z:
                data=z['Y_token']
                assert z['dataset']==ip.fingerprint(tables)
                t,w=z['t'],z['w']
                ix=np.arange(len(t))
                t_first=pos[ix,t]<pos[ix,w]
                rows,cols=z['recipients'].tolist(),z['donors'].tolist()
                for order,site in enumerate([0,2]):
                    for kind,donors in enumerate([('plus','minus'),('tiePlus','tieMinus')]):
                        for k,letter in enumerate(['t','w']):
                            for j,label in enumerate(['d1','d2']):
                                out=data[site,rows.index(label+'_'+letter)]
                                digit=z['bare'][z[label]]
                                good=out[cols.index(donors[k])]==digit
                                bad=out[cols.index(donors[1-k])]==digit
                                earlier=t_first if k==0 else ~t_first
                                for group,keep in enumerate([earlier,~earlier]):
                                    a[order,kind,group,j]+=[keep.sum(),good[keep].sum(),bad[keep].sum()]
    totals=a.sum(3)
    assert np.all(totals[:,:,:,0]==4608)
    for order,layout in enumerate(['PQ','QP']):
        for kind,donor in enumerate(['cycle','tie']):
            for group,position in enumerate(['earlier','later']):
                n,g,b=totals[order,kind,group]
                yield dict(model=model,layout=layout,donor=donor,edited_row=position,
                           n=n,match=g,opposite=b,delta_pp=100*(g-b)/n)
def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    out=base/'results'
    root=base/'data'/'patch'
    if not root.is_dir():root=out/'patch'
    rows=[r for model in ['q27','q4','l8'] for r in counts(root,model)]
    with (out/'paired_bounds.csv').open(encoding='utf8',newline='') as f:
        for pair in csv.DictReader(f):
            if pair['donor'] not in ('cycle','tie'):continue
            selected=[r for r in rows if all(r[k]==pair[k] for k in ['model','layout','donor'])]
            assert sum(r['match'] for r in selected)==int(pair['target'])
            assert sum(r['opposite'] for r in selected)==int(pair['opposite'])
    check=[(r['match'],r['opposite']) for r in rows if r['layout']=='QP' and r['donor']=='tie']
    print('Shared donors, exits first, by edited row (earlier, later)',check)
    assert check==[(4602,480),(4189,0),(3693,336),(3627,102),(4539,427),(4096,6)]
    with (out/'position5.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':main()
