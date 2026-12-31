"""Exploratory paired response changes and arithmetic interaction of hit rates."""
from analyse import *
def tab(z,save=True):
    m=compute(z,'token')
    a,b,c=z['abc']
    w=samples()
    rows=[]
    for li,l in enumerate(LAYERS):
        for typ,arms,tgt,control in [('room',['plus','minus'],[b,c],['plusO','minusO']),
                                     ('rule',['plus','minus'],[c,b],['plusO','minusO']),
                                     ('rewrite',['rewrite'],[b],['other'])]:
            def hit(k,t):
                return (z['token'][li,:,ARM.index(k)]==t).astype(float)
            def response(names):
                return np.stack([hit(k,t) for k,t in zip(names,tgt)],axis=1)
            y=response(arms)
            ctrl=response(control)
            zero=response(['A']*len(arms))
            delta=y-ctrl
            last,rest,whole=y.astype(bool)
            for fi,fam in enumerate(('pooled',)+ip.FAM):
                mask=np.ones(len(a),bool) if fi==0 else np.repeat(np.tile(np.arange(3),3),256)==fi-1
                def number(q):return int(q[:,mask].sum())
                def effect(arr):
                    return ci(groups(arr.mean(0),fi-1 if fi else None),w)*100
                d=effect(delta[2]-delta[0])
                interaction=effect(delta[2]-delta[0]-delta[1])
                raw_interaction=effect(y[2]-y[0]-y[1]+zero[0])
                rows.append(dict(family=fam,layer=l,outcome=typ,n=int(mask.sum()*len(arms)),
                    last=number(last),rest=number(rest),all=number(whole),both_last_all=number(last&whole),
                    gained=number(~last&whole),lost=number(last&~whole),only_full=number(whole&~last&~rest),
                    raw_interaction=raw_interaction[0],full_minus_last=d[0],diff_lo=d[1],diff_hi=d[2],
                    interaction=interaction[0],interaction_lo=interaction[1],interaction_hi=interaction[2]))
    if save:write('paired',rows)
    return rows
if __name__=='__main__':tab(read())
