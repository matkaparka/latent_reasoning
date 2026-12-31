"""Reproduce both estimators and descriptive matched model differences."""
from pathlib import Path
import json,sys,csv,itertools
import analyse as a
import numpy as np
import payload_stats as ps
from audit4 import audit
from design import BLOCKS
root=Path(__file__).resolve().parent/'results'

def run(models):
    final=set(models)==set(BLOCKS)
    root.mkdir(exist_ok=True)
    review=audit(root.parent/'data',partial=not final)
    if final:
        assert review['complete'] and review['manifest_shards_verified']==27
        (root/'audit.json').write_text(json.dumps(review,indent=1))
    out={}; w=a.samples()
    assert np.array_equal(w,ps.weights()/96)
    for name in models:
        assert review['models'][name]['shards']==9
        m=a.run(name,review)
        ps.run(name)
        data=ps.read(name)
        counts,val=ps.measures(data,'token')
        for li,l in enumerate(BLOCKS[name]):
            for si,s in enumerate(ps.SCOPES):
                site=review['models'][name]['pooled']['sites'][f'L{l}_{s}']
                for di,label in enumerate(('cycle','unrelated','P_only','Q_only','A_donor','intact')):
                    ref=site['payload'][label]
                    for key,k in [('target_joint','follow_target'),('off_joint','follow_off'),('stable_off','specific'),('before_room','old_room'),('target_d','target_d'),('off_d','off_d')]:
                        assert ref[key]==counts[k][li,si,di].sum(),(name,label,l,s,key)
        cy=val['primary_pp'][1,2,0]
        assert abs(cy.mean()-review['models'][name]['strict_pp'])<1e-10
        out[name]={'D':100*m['D'][1,2], 'tracking':cy.reshape(-1,2).mean(-1),
                   'marginal':val['marginal_pp'][1,2,0].reshape(-1,2).mean(-1)}
    rows=[]
    for first,second in [*((n,None) for n in models),*itertools.combinations(models,2)]:
        for metric,y in out[first].items():
            x=y if not second else y-out[second][metric]
            for ix,fam in enumerate(('pooled','num','cn','gr')):
                scores=a.groups(x,None if ix==0 else ix-1)
                estimate,low,high=a.ci(scores,w)
                row=dict(model=first,subtract=second or '',measure=metric,family=fam,mean=estimate,lo=low,hi=high)
                rows.append(row)
    if final:
        a.write('paired_models',rows)
        print('Validated all model, layer, scope and donor combinations.')
if __name__=='__main__':run(sys.argv[1:] or list(BLOCKS))
