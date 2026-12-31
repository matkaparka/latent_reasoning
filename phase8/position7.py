"""Exploratory label-versus-slot analysis of the Phase 8 replication predictions.

    python -B position7.py [q27 q4 l8] [--root results] [--out results]

No model inference. The default input is work/{model}_{seed}_{fam}_{start}.npz.
These secondary comparisons were developed after seeing Phase 7 outcomes.
Apply the same definitions to the independently generated Phase 8 cohort.

For tie and cycle, the two donors specify rooms t and w respectively. For A
and intact, the candidate is the real room r. A transfers the original
unshuffled suffix into the indicated recipient. Intact reads the unpatched
recipient. Let i be the candidate's original slot in Q. Let k be the room
displayed in slot i after shuffling. For unedited prompts the competing
predictions are Q[candidate] and Q[k], also compared against Q[r] and, for
paired donors, Q[opposite candidate]. Values are decoded via book[Q].
All winners are full-vocabulary exact token IDs. On unfiltered data these
predictions may coincide, so marginal hit rates do not generally sum to one.

position7.csv describes unedited responses. The base_* rates score the
original, unshuffled response against the SAME candidates, including the
future slot value Q[k]. These rates allow a within-program comparison of
shuffled and unshuffled outputs. "distinct" removes slot/label coincidences
and cases where the new occupant equals r or the other candidate. For A and
intact the logical row IS r, so distinct excludes both t and w instead. The
"both_distinct" subset keeps both orientations of a case only if both pass.
A positive slot_minus_logical_pp favors the old slot. The supplementary
program_balanced_* summaries weight eligible programs equally, whereas the
main rates weight eligible program-rendering-orientation observations equally.
For distinct cases, the four rooms outside r, t, w and k provide a descriptive
background. Out-of-table tokens count as misses for all four indicators.
An excess above this background does not distinguish a mixture across
examples from joint use of multiple cues on individual inputs.

position_edits7.csv compares edits of t, w, and o. For paired donors the
logical and opposite rates are the matching and opposite replacement
probabilities, and X is their difference. For A and intact the logical row
r was never edited, so these fields are empty. The old slot can be tested
directly after a move ONLY if one of the recorded edited rows now occupies
it. The "slot_tested" subset is restricted to such moves. Its slot_edit_pct
is the probability of the inserted digit winning after editing k. Compare
it with editing the matching logical row for paired donors or with the mean
of the two remaining edits for A/intact. "slot_is_opposite" and "slot_is_off"
split paired tests by whether k is the opposite candidate or unrelated o.
For paired donors, the third edit changes neither the assigned logical row
nor the old slot. It changes o when the slot is the opposite candidate, and
the opposite candidate when the slot is o. The two component subsets can be
inspected separately. Comparisons with this edit are exploratory controls.
The two unused digits are primary within this exploratory comparison. The
repeated-digit analysis is a sensitivity check because the digit is also
present elsewhere. No missing interventions are imputed. No filtering uses
model predictions.

Each rate has its own denominator. n is the number of oriented renderings
(or, for edits, oriented renderings times replacement digits). programs
counts distinct logical programs. For tie and cycle n_t and n_w give counts
by orientation. For the other controls n_r counts single queries. The
pointwise, unadjusted 95% intervals use 10,000 paired bootstrap draws of
whole consecutive eight-program groups within each seed, with all symbols,
orientations and edits kept together. Draws empty for a subset are omitted.
position_ci7.csv gives intervals for levels and within-unit differences.
No interval in this exploratory script is part of either primary family.
"""
from pathlib import Path
import argparse
import os
import csv
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE = Path(__file__).resolve().parent
BLOCKS = {"q27":51,"q4":24,"l8":16}
FAM = ("num","cn","gr")
LAY = ("PQ","sPQ","QP","sQP")
DONORS = ("A","tiePlus","tieMinus","plus","minus")
RECS = ("A",)+tuple(d+"_"+k for d in ("d","d1","d2") for k in "two")
PAIRS = {"tie":("tiePlus","tieMinus"),"cycle":("plus","minus"),"A":("A",),"intact":("A",)}
BOOT_SEED, DRAWS = 2026123108,10000


def write(path,rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def extract(f):
    """Convert one archived shard to arrays with the program index first."""
    z = {k:f[k] for k in ("qo","sqo","r","t","w","o","a","b","c","d","d1","d2")}
    b = len(z["a"])
    row = np.arange(b)
    bare = f["bare"]
    assert bare.shape==(10,) and len(set(bare))==10
    for key in ("qo","sqo","Q"):
        assert np.all(np.sort(f[key],axis=1)==np.arange(8))
    assert np.all(np.sort(f["book"],axis=1)==np.arange(10))
    q = f["book"][row[:,None],f["Q"]]
    assert np.array_equal(f["P"][row,f["x"]],z["r"])
    for room,digit in (("r","a"),("t","b"),("w","c")):
        assert np.array_equal(q[row,z[room]],z[digit])
    assert np.all(np.diff(np.sort(np.stack([z[k] for k in "rtwo"]),axis=0),axis=0)>0)
    for d in ("d1","d2"):
        assert not (q==z[d][:,None]).any()
    z["q"] = q
    z["bare"] = np.broadcast_to(bare,(b,10))
    def ix(src,keys):
        names = f[src].astype(str).tolist()
        return [names.index(k) for k in keys]
    rcols,dcols = ix("recipients",RECS),ix("donors",DONORS)
    yy = f["Y_token"][ix("cells",LAY)][:,rcols][:,:,dcols]
    assert yy.shape==(4,10,5,b) and (yy>=0).all()
    zz = f["base_token"][ix("layouts",LAY)][:,ix("arms",RECS)]
    assert zz.shape==(4,10,b) and (zz>=0).all()
    z["y"] = np.moveaxis(yy,-1,0)
    z["base"] = np.moveaxis(zz,-1,0)
    return z


def combine(pieces,n):
    z = {k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    assert n>0 and n%8==0
    for key in ("q","qo","sqo","r","t","w","o","a","b","c","d","d1","d2"):
        a = z[key].reshape(3,3,n,-1)
        assert (a==a[:,:1]).all(),key
    assert np.all(z["bare"]==z["bare"][0])
    z["bare"] = z["bare"][0]
    z["n"] = n
    return z


def load(root,model):
    pieces = []
    n = None
    for s in range(3):
        for fam in FAM:
            prefix = f"{model}_{s}_{fam}_"
            seen = 0
            for start,path in sorted((int(p.stem[len(prefix):]),p)
                                     for p in (root/"work").glob(prefix+"*.npz")):
                assert start==seen,(path,start,seen)
                with np.load(path,allow_pickle=False) as f:
                    part = extract(f)
                seen += len(part["r"])
                pieces.append(part)
            if n is None:
                n = seen
            if seen!=n or not seen:
                raise ValueError(f"Unbalanced or missing data {prefix}: {seen} vs {n}")
    return combine(pieces,n)


class Paired:
    def __init__(self,n):
        self.n=n
        g=n//8
        rng=np.random.default_rng(BOOT_SEED)
        self.draws=np.hstack([rng.multinomial(g,np.full(g,1/g),size=DRAWS) for _ in range(3)]).astype(float)
        self.jobs=[]

    def add(self,row,mask,v,metric,balanced=False):
        # v is a fraction or a signed rate difference for each rendering and orientation.
        assert v.shape==mask.shape
        nums=np.where(mask,v,0.).reshape(3,3,self.n,-1).sum((1,3))
        den=mask.reshape(3,3,self.n,-1).sum((1,3)).astype(float)
        if balanced:
            np.divide(nums,den,out=nums,where=den>0)
            den=(den>0).astype(float)
        nums=100*nums.reshape(-1,8).sum(1)
        den=den.reshape(-1,8).sum(1)
        assert den.sum()>0 and np.isfinite(nums).all()
        row[metric]=nums.sum()/den.sum()
        self.jobs.append((row,metric,nums,den))

    def intervals(self):
        rows=[]
        for start in range(0,len(self.jobs),64):
            batch=self.jobs[start:start+64]
            num=np.stack([v[2] for v in batch])@self.draws.T
            den=np.stack([v[3] for v in batch])@self.draws.T
            ok=den>0
            np.divide(num,den,out=num,where=ok)
            num[~ok]=np.nan
            lo,hi=np.nanquantile(num,[.025,.975],axis=1)
            for i,(row,metric,_,_) in enumerate(batch):
                summary={k:row[k] for k in ("model","block","cell","donor","edit","sample","family","programs","n")}
                rows.append(dict(**summary,metric=metric,mean=row[metric],lo=lo[i],hi=hi[i],
                                 draws=int(ok[i].sum())))
        return rows


def groups(z,pair):
    U = len(z["r"])
    t,w,r,o = (z[k] for k in "twro")
    dual = len(PAIRS[pair])==2
    room = np.stack([t,w],axis=1) if dual else r[:,None]
    oldpos = np.argsort(z["qo"],axis=1)[np.arange(U)[:,None],room]
    slot = z["sqo"][np.arange(U)[:,None],oldpos]
    assert np.array_equal(z["qo"][np.arange(U)[:,None],oldpos],room)
    moved = room!=slot
    distinct = (slot!=r[:,None]) & (slot!=t[:,None]) & (slot!=w[:,None])
    assert not (distinct & ~moved).any()
    occupied = np.stack([slot==z[k][:,None] for k in "two"],axis=2)
    assert (occupied.sum(2)<=1).all()
    slot_tested = occupied.any(2) & moved
    masks = dict(all=np.ones_like(moved),same_slot=~moved,moved=moved,distinct=distinct,
                 slot_tested=slot_tested,slot_is_off=slot==o[:,None])
    if dual:
        both = lambda x:np.broadcast_to(x.all(1)[:,None],x.shape)
        masks.update(both_moved=both(moved),both_distinct=both(distinct),
                     slot_is_opposite=slot==room[:,::-1],slot_is_truth=slot==r[:,None])
        assert np.array_equal(slot_tested,masks["slot_is_opposite"]|masks["slot_is_off"])
    else:
        assert np.array_equal(slot_tested,(~distinct & moved) | (slot==o[:,None]))
    for name,mask in masks.items():
        if not mask.any():
            continue
        yield name,"pooled",mask,room,slot,occupied
        if name in ("distinct","moved","slot_tested","both_moved"):
            for j,fam in enumerate(FAM):
                sub=mask & (np.arange(U)//z["n"]%3==j)[:,None]
                if sub.any():
                    yield name,fam,sub,room,slot,occupied


def info(model,z,cell,donor,sample,family,mask,edit="none",nlabels=1):
    oriented = mask.reshape(3,3,z["n"],-1)
    nsub = int(mask.sum())
    paired = mask.shape[1]==2
    groups = oriented.any((1,3)).reshape(-1,8).any(1)
    return dict(model=model,block=BLOCKS[model],cell=cell,donor=donor,edit=edit,
                sample=sample,family=family,programs=int(oriented.any((1,3)).sum()),
                groups=int(groups.sum()),oriented_programs=int(oriented.any(1).sum()),
                oriented_units=nsub,n=nlabels*nsub,
                n_t=int(mask[:,0].sum())*nlabels if paired else "",
                n_w=int(mask[:,1].sum())*nlabels if paired else "",
                n_r="" if paired else nlabels*nsub)


def winners(z,cell,pair):
    if pair=="intact":
        return z["base"][:,LAY.index(cell),:,None]
    cols=[DONORS.index(d) for d in PAIRS[pair]]
    return z["y"][:,LAY.index(cell)][:,:,cols]


def unedited(row,z,base,shuffle,mask,room,slot,jobs):
    ids = z["bare"][z["q"]]
    ii = np.arange(len(room))[:,None]
    targets = dict(logical=ids[ii,room],slot=ids[ii,slot],truth=ids[ii,z["r"][:,None]])
    if room.shape[1]==2:
        targets["opposite"] = targets["logical"][:,::-1]
    events = {k:shuffle[:,0]==v for k,v in targets.items()}
    old = {k:base[:,0]==v for k,v in targets.items()}
    events["other"] = ~np.logical_or.reduce(list(events.values()))
    for k,flag in events.items():
        row[k]=int(flag[mask].sum())
        jobs.add(row,mask,flag,k+"_pct")
        if k in ("logical","slot","truth"):
            jobs.add(row,mask,old[k],"base_"+k+"_pct")
            jobs.add(row,mask,flag.astype(float)-old[k],k+"_change_pp")
    diff = events["slot"].astype(float)-events["logical"]
    jobs.add(row,mask,diff,"slot_minus_logical_pp")
    jobs.add(row,mask,diff,"program_balanced_slot_minus_logical_pp",balanced=True)
    if row["sample"] in ("distinct","both_distinct"):
        if room.shape[1]==2:
            assert sum(row[k] for k in events)==row["n"]
        eligible = np.arange(8)[None,None,:]!=slot[...,None]
        for key in "rtw":
            eligible &= np.arange(8)[None,None,:]!=z[key][:,None,None]
        assert np.all(eligible.sum(2)[mask]==4)
        remaining = ((shuffle[:,0,:,None]==ids[:,None,:]) & eligible).sum(2)
        assert (remaining<=1).all()
        row["other_four_hits"]=int(remaining[mask].sum())
        jobs.add(row,mask,remaining/4,"other_four_mean_pct")
        for k in ("slot","logical"):
            jobs.add(row,mask,events[k]-remaining/4,k+"_minus_other_four_pp")
    return row


def edit_counts(z,prediction,labels):
    """Number of hits per unit, orientation and edited row, summing inserted labels."""
    routes = np.array([[RECS.index(d+"_"+k) for k in "two"] for d in labels])
    # [U, label, edited row, orientation] -> [U, orientation, edited row]
    new = z["bare"][np.stack([z[d] for d in labels],axis=1)]
    return (prediction[:,routes]==new[:,:,None,None]).sum(axis=1).transpose(0,2,1)


def edited(row,z,raw,raw_base,mask,room,occupied,k,jobs):
    # Fixed coordinate for matching/opposite, physical occupant varies by program.
    dual = room.shape[1]==2
    def rates(x):
        out={}
        if dual:
            out["logical_edit"]=np.stack([x[:,0,0],x[:,1,1]],axis=1)
            out["opposite_edit"]=np.stack([x[:,0,1],x[:,1,0]],axis=1)
            out["off_edit"]=x[:,:,2]
        if row["sample"] in ("slot_tested","slot_is_opposite","slot_is_off"):
            assert occupied.any(2)[mask].all()
            out["slot_edit"]=(x*occupied).sum(axis=2)
            out["two_controls_total"]=x.sum(axis=2)-out["slot_edit"]
        return out
    metrics,base = rates(raw),rates(raw_base)
    if not metrics:
        return None
    for name,v in metrics.items():
        row[name]=int(v[mask].sum())
        if name=="two_controls_total":
            continue
        jobs.add(row,mask,v/k,name+"_pct")
        jobs.add(row,mask,base[name]/k,"base_"+name+"_pct")
        jobs.add(row,mask,(v-base[name])/k,name+"_change_pp")
    if dual:
        x = (metrics["logical_edit"]-metrics["opposite_edit"])/k
        x0 = (base["logical_edit"]-base["opposite_edit"])/k
        jobs.add(row,mask,x,"X_pp")
        jobs.add(row,mask,x0,"base_X_pp")
        jobs.add(row,mask,x-x0,"X_change_pp")
        jobs.add(row,mask,x,"program_balanced_X_pp",balanced=True)
    if "slot_edit" in metrics:
        ctrl = "logical_edit" if dual else "two_controls_total"
        scale = 1 if dual else 2
        contrast = "slot_minus_logical_edit_pp" if dual else "slot_minus_controls_pp"
        diff = (metrics["slot_edit"]-metrics[ctrl]/scale)/k
        ref = (base["slot_edit"]-base[ctrl]/scale)/k
        jobs.add(row,mask,metrics["two_controls_total"]/(2*k),"two_controls_mean_pct")
        jobs.add(row,mask,diff,contrast)
        jobs.add(row,mask,ref,"base_"+contrast)
        jobs.add(row,mask,diff-ref,"change_"+contrast)
        jobs.add(row,mask,diff,"program_balanced_"+contrast,balanced=True)
        if dual:
            third = metrics["two_controls_total"]-metrics["logical_edit"]
            assert np.all((third[mask]>=0)&(third[mask]<=k))
            row["third_edit"] = int(third[mask].sum())
            jobs.add(row,mask,third/k,"third_edit_pct")
            for term in ("slot","logical"):
                jobs.add(row,mask,(metrics[term+"_edit"]-third)/k,term+"_minus_third_edit_pp")
        if row["sample"]=="slot_is_opposite":
            assert np.isclose(row[contrast],-row["X_pp"])
    return row


def compute(model,z):
    rows,edits = [],[]
    jobs = Paired(z["n"])
    for cell in ("sPQ","sQP"):
        for pair in PAIRS:
            base=winners(z,cell[1:],pair)
            shuffle=winners(z,cell,pair)
            digits = {"novel":("d1","d2"),"duplicate":("d",)}
            counts={e:(edit_counts(z,shuffle,labels),edit_counts(z,base,labels))
                    for e,labels in digits.items()}
            for name,family,mask,room,slot,occupied in groups(z,pair):
                meta = info(model,z,cell,pair,name,family,mask)
                rows.append(unedited(meta,z,base,shuffle,mask,room,slot,jobs))
                for edit,labels in digits.items():
                    meta = info(model,z,cell,pair,name,family,mask,edit,len(labels))
                    row = edited(meta,z,*counts[edit],mask,room,occupied,len(labels),jobs)
                    if row is not None:
                        edits.append(row)
    intervals=jobs.intervals()
    def fetch(row,metric):
        q = [r for r in intervals if all(r[k]==row[k] for k in
                 ("model","cell","donor","family","sample","edit")) and r["metric"]==metric]
        assert len(q)==1
        return q[0]
    for row in rows+edits:
        if (row["family"]!="pooled" or row["cell"]!="sQP" or
            (row["edit"],row["sample"]) not in (("none","distinct"),("novel","slot_tested"))):
            continue
        metric = ("slot_minus_logical_pp" if row["edit"]=="none" else
                  "slot_minus_logical_edit_pp" if row["donor"] in ("tie","cycle")
                  else "slot_minus_controls_pp")
        item = fetch(row,metric)
        print(model,row["cell"],row["donor"],row["sample"],row["n"],
              metric,f"{item['mean']:.3f} [{item['lo']:.3f}, {item['hi']:.3f}]")
    return rows,edits,intervals


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli=argparse.ArgumentParser(description="Exploratory physical slot vs. logical label comparison.")
    cli.add_argument("models",nargs="*")
    cli.add_argument("--root",type=Path,default=HERE/"results")
    cli.add_argument("--out",type=Path)
    a=cli.parse_args()
    models = a.models or list(BLOCKS)
    if not set(models)<=set(BLOCKS) or len(set(models))!=len(models):
        cli.error("Provide q27, q4 and/or l8 at most once each")
    outputs = {"position7":[],"position_edits7":[],"position_ci7":[]}
    common = {}
    for model in models:
        z = load(a.root,model)
        for key in ("q","qo","sqo","r","t","w","o","a","b","c","d","d1","d2"):
            assert np.array_equal(z[key],common.setdefault(key,z[key])),key
        for table,part in zip(outputs,compute(model,z)):
            outputs[table].extend(part)
    out = a.out or a.root
    out.mkdir(parents=True,exist_ok=True)
    for key,rows in outputs.items():
        write(out/(key+".csv"),rows)
        print(key,len(rows),"rows")


if __name__=="__main__":
    main()
