"""Phase 8. Paired replication of the original x-query contrasts and order controls.

Usage: python -B analyze7.py [q27 q4 l8] [--root results] [--out results]
Only the work/*.npz files and NumPy are needed. Use --n-per-seed to explicitly
select a balanced prefix (multiple of eight). With no such argument, include
every stored program and require the same prefix in every stratum.

Each seed contributes N programs, with three paired symbol renderings each.
The current programs use three fresh seeds. No prior outcomes enter these
estimates. Keep renderings, edges and edits paired within a logical program.
The file number 7 denotes the replicated design, not the cohort.

OUTPUTS
  competence7.csv counts exact, unpatched, full-vocabulary wins per prompt.
  six_donors7.csv counts each new donor by the assigned room of x.
  cells7.csv gives rates, counts and denominators by donor pair. Y columns
  marked -1 are unmeasured and excluded, never converted to misses. Each pair
  is oriented so the first donor predicts room t, the second w. For m1,m2,z1,z2
  this is the assigned room of the manipulated control coordinate, NOT x.
  A and intact duplicate one donor or one unpatched prediction across roles.
  "novel" uses the two separately inserted unused digits, "duplicate" the one
  existing digit. n = units * 2 * number of digits, units = program-renderings.
  nold = 2*units. nbase = 3*number of digits*units. T requires a hit on the
  old exit and is (follow_target - follow_off)/n. X=(target - opposite)/n
  omits the old-exit requirement. Quantities ending in _pp are in percentage
  points. X_logit compares the new-digit minus original-answer score margin.
  The joint 14 checks require two old predictions, four matching replacements
  and eight unchanged old predictions on opposite and unrelated edits.
  The 42-check denominator includes only programs with all three renderings.
  same_task_pct is a separate original-to-original transplant check, indexed
  by cell. It is not the unpatched accuracy of every edited prompt.
  On unused digits, both_* counts success with BOTH replacements for one
  orientation (denominator nold). label_X subtracts the crossed contrast for
  the other, absent replacement. For the shared-rule and six-donor pairs,
  disagree counts different winners on the same edited recipient (denominator
  n). The minimum error from ignoring the donor assignment is disagree/(2*n)
  for these pairs. This finite-sample bound says nothing about intact use.
  six7.csv reports Dx, Dm, Dz as equal means of two oriented edge Xs each.
  C = Dx - (Dm+Dz)/2 is the count-matched specificity contrast. It is not
  an accuracy or a proof of a particular circuit. x, m and z denote the
  three independently manipulated assignments. v is fixed in all six donors.
  movement7.csv conditions only on physical slot changes in the shuffled
  recipient Q. Both sPQ and PQ (and sQP and QP) use the same rows. The
  all_programs denominator is unfiltered. both_moved requires a change in
  each candidate's position. new_slots further excludes reassignment to
  either candidate's prior slot. reversed_rank requires a change in the
  relative order of t and w. These subsets are exploratory.
  effects7.csv includes paired intervals for levels, differences and controls.
  primary7.csv selects only the two prespecified families. The six C estimates
  and 15 layout differences in X have separate Bonferroni adjustments. Their
  denominators and adjustments do not change during partial model runs.
  bootstrap7.csv records seed, grouping and common analysis parameters.
  audit7.csv tests numerical identities implied by the intervention design.
  compatible7.csv separately repeats the earlier descriptive stability filter:
  stable_control selects on 28 original-donor outcomes and all 18 unpatched
  responses across PQ, QP and their two crossed transfers. The shuffled and
  padded panels use their own analogous filter. These selected summaries do
  use transplanted control outcomes and never enter the primary analysis.

"all" is the primary denominator. For a given donor and edit set, common_clean
requires all relevant original, donor and edited prompts correct unpatched in
all corresponding layouts (PQ and QP only for the six new donors). core_clean
restricts this check to the two unpadded, unshuffled layouts. common_support
requires all 8*28 base prompts correct. all_models_clean intersects common_clean
across three checkpoints. paired_clean in effects7 uses the common unpatched
correctness of only the cells being differenced. Clean subsets are secondary.
No clean selection uses patched answers. For the six-donor comparison every
selection is shared across its six donors. All resampling draws use identical
within-seed groups of eight programs across cells, renderings and conditions.
"""
from pathlib import Path
import argparse
import csv
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
BLOCKS = {"q27": 51, "q4": 24, "l8": 16}
FAM = ("num", "cn", "gr")
SEEDS = (0, 1, 2)
ENTROPY = (38164019, 38164061, 38164103)
BSEED, BCOUNT = 2026123108, 10000
LAYOUTS = ("PQ", "QP", "sPQ", "sQP", "FPQ", "PQF", "FQP", "QPF")
OPS = ("keepQ", "restoreQ", "last", "rest", "next")
CROSSED = ("PQtoQP", "QPtoPQ")
CELLS = LAYOUTS + CROSSED + tuple(f"{k}_{op}" for k in ("PQ","QP") for op in OPS)
PAIRS = {"cycle":("plus","minus"), "tie":("tiePlus","tieMinus"),
         "other":("plusO","minusO"), "otherTie":("tiePlusO","tieMinusO"),
         "P":("plusP","minusP"), "Q":("plusQ","minusQ"),
         "A":("A","A"), "intact":("A","A")}
SIX = ("ttw","twt","wtt","tww","wtw","wwt")
EDGES = {"x1":("ttw","wtw"), "x2":("twt","wwt"),
         "m1":("ttw","tww"), "m2":("wtt","wwt"),
         "z1":("twt","tww"), "z2":("wtt","wtw")}
for edge,(plus,minus) in EDGES.items():
    i = "xmz".index(edge[0])
    assert [j for j,(v,w) in enumerate(zip(plus,minus)) if v!=w] == [i]
    assert plus.count("t")==minus.count("w")==2 and plus[i]=="t"
ALL_PAIRS = {**PAIRS, **EDGES}
LABELS = {"novel":("d1","d2"), "duplicate":("d",)}
LAYOUT_MAIN = (("sQP","QP"),("sPQ","PQ"),("FQP","PQF"),("QPF","FQP"),("PQF","FPQ"))
AUX = ("a","b","c","d","d1","d2","t","w")
EXPECTED_DONORS = set(k for p in ALL_PAIRS.values() for k in p)
EXPECTED_RECIPIENTS = {"A"} | {f"{d}_{j}" for d in ("d","d1","d2") for j in "two"}
BASE_TARGET = {"plusP":"b","minusP":"c","plusQ":"c","minusQ":"b"}


def layout_pair(cell):
    if cell in CROSSED:
        return tuple(cell.split("to"))
    if cell.startswith("s"):
        return cell[1:],cell
    k = cell.split("_")[0]
    return k,k


def write(path, rows):
    assert rows, f"No records for {path}"
    tmp = path.with_suffix(".tmp")
    names = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f,fieldnames=names)
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def arrays(root, model, nmax=None):
    """Load one checkpoint. Flatten units in [seed, rendering, program] order."""
    directory = root/"work"
    pieces = []
    n = None
    names = {}
    bare = None
    layout_support = None
    for seed in SEEDS:
        for fam in FAM:
            prefix = f"{model}_{seed}_{fam}_"
            paths = sorted((int(p.stem[len(prefix):]),p)
                           for p in directory.glob(prefix+"*.npz"))
            seen = 0
            for start,path in paths:
                if nmax and seen>=nmax:
                    break
                assert start==seen,(path,seen)
                with np.load(path,allow_pickle=False) as f:
                    for key,expected in (("cells",CELLS),("layouts",LAYOUTS),
                            ("donors",EXPECTED_DONORS),("recipients",EXPECTED_RECIPIENTS),
                            ("arms",EXPECTED_DONORS|EXPECTED_RECIPIENTS)):
                        seq = tuple(f[key].astype(str).tolist())
                        assert len(seq)==len(expected) and set(seq)==set(expected),(path,key,seq)
                        assert names.setdefault(key,seq)==seq,(path,key)
                    if bare is None:
                        bare = f["bare"].astype(np.int64)
                    assert np.array_equal(bare,f["bare"]) and np.unique(bare).size==10
                    small = {k:f[k] for k in AUX}
                    b = len(small["a"])
                    assert all(x.shape==(b,) for x in small.values())
                    digits = np.stack([small[k] for k in AUX[:6]])
                    assert digits.min()>=0 and digits.max()<10
                    assert (np.diff(np.sort(digits,axis=0),axis=0)>0).all()
                    assert (small["t"]!=small["w"]).all()
                    keep = min(b,nmax-seen) if nmax else b
                    row = {k:v[:keep] for k,v in small.items()}
                    for key in ("qo","sqo"):
                        order = f[key]
                        assert order.shape==(b,8) and np.all(np.sort(order,axis=1)==np.arange(8))
                        row[key] = order[:keep].T
                    for kind,shape in (("Y",(len(CELLS),10,19,b)),("base",(8,28,b))):
                        y = f[kind+"_token"]
                        score = f[kind+"_score"]
                        assert y.shape==shape and score.shape==shape+(10,), (path,y.shape)
                        assert np.all(y>=-1)
                        valid = y>=0
                        assert np.isfinite(score[valid]).all(),path
                        if kind=="Y":
                            support = valid[...,0]
                            assert (valid==support[...,None]).all(),path
                            if layout_support is None:
                                layout_support = support.copy()
                            assert np.array_equal(support,layout_support),path
                        else:
                            assert valid.all(),path
                        row[kind+"_token"] = y[...,:keep]
                        row[kind+"_score"] = score[...,:keep,:]
                    pieces.append(row)
                    seen += keep
            if n is None:
                n = seen
            if not n or n%8 or seen!=n or (nmax and seen!=nmax):
                raise ValueError(f"Unbalanced or absent shards: {model} seed{seed} {fam} N={seen}, expected {nmax or n} positive and divisible by 8")
    z = dict(names,bare=bare,n=n)
    for key in tuple(pieces[0]):
        z[key] = np.concatenate([part.pop(key) for part in pieces],
                                axis=-2 if key.endswith("_score") else -1)
    z["base_ok"] = z["base_token"] == np.stack([bare[z[BASE_TARGET.get(k,"a")]]
                                               for k in z["arms"]])[None]
    # All three alphabet renderings should concern identical logical problems.
    for k in AUX:
        v = z[k].reshape(3,3,n)
        assert (v==v[:,:1]).all(),(model,k)
    for k in ("qo","sqo"):
        v = z[k].reshape(8,3,3,n)
        assert (v==v[:,:,:1]).all(),(model,k)
    return z


def expected_columns(cell):
    if "_" in cell:
        return {"A","plus","minus","tiePlus","tieMinus"}
    if cell in ("PQ","QP"):
        return EXPECTED_DONORS
    return EXPECTED_DONORS-set(SIX)


def audit(model,z):
    rows = []
    for cell in z["cells"]:
        i = z["cells"].index(cell)
        y = z["Y_token"][i]
        for j,d in enumerate(z["donors"]):
            if d in expected_columns(cell):
                assert (y[:,j]>=0).all(),(model,cell,d)
            else:
                assert (y[:,j]==-1).all(),(model,cell,d)
    def check(name,left,right):
        u,v = left[0],right[0]
        s,t = left[1].astype(float),right[1].astype(float)
        rows.append(dict(model=model,check=name,n=u.size,
                         token_mismatch=int((u!=v).sum()),
                         score_mismatch=int((s!=t).sum()),digit_scores=s.size,
                         max_abs_score=float(np.max(np.abs(s-t)))))
    def role(cell,rows=slice(None)):
        idx = z["cells"].index(cell)
        cols = [z["donors"].index(k) for k in ("A","plus","minus","tiePlus","tieMinus")]
        return tuple(z["Y_"+field][idx][:,cols][rows] for field in ("token","score"))
    # When P precedes Q, the edit can affect Q and the replaced suffix only.
    check("PQ_keepQ_vs_PQ",role("PQ_keepQ"),role("PQ"))
    nrows = len(z["recipients"])
    unchanged = [z["recipients"].index("A")]*nrows
    check("PQ_restoreQ_vs_PQ_unedited",role("PQ_restoreQ"),role("PQ",unchanged))
    for k in ("PQ","QP"):
        for op in ("keepQ","restoreQ"):
            check(k+"_"+op+"_unedited",role(k+"_"+op,unchanged[:1]),role(k,unchanged[:1]))
    return rows


def eligible(z,cell,donor,edit):
    """Unpatched competence of original, donors and all relevant edits."""
    d,r = layout_pair(cell)
    if donor=="intact":
        d = r
    idx,ix = z["layouts"].index,z["arms"].index
    ds = SIX if donor=="six" else ALL_PAIRS[donor]
    recipients = ["A"]+[f"{k}_{j}" for k in LABELS[edit] for j in "two"]
    return (z["base_ok"][idx(d),[ix(k) for k in ds]].all(0) &
            z["base_ok"][idx(r),[ix(k) for k in recipients]].all(0))


def clean_masks(z):
    masks = {}
    for donor in (*PAIRS,"six"):
        for edit in LABELS:
            valid = [eligible(z,cell,donor,edit) for cell in LAYOUTS]
            masks[donor,edit,"core_clean"] = np.logical_and.reduce(valid[:2])
            masks[donor,edit,"common_clean"] = np.logical_and.reduce(valid[:2] if donor=="six" else valid)
    return masks


def row_events(z,cell,donor,edit):
    """Return per-rendering raw counts (two orientations) and per-unit rates."""
    pair = ALL_PAIRS[donor]
    d,r = layout_pair(cell)
    li,ai = z["layouts"].index,z["arms"].index
    ci,di,ri = z["cells"].index(cell),z["donors"].index,z["recipients"].index
    if donor=="intact":
        d = r
    tags = np.stack([z[k] for k in LABELS[edit]])
    nlab,units = tags.shape
    repl = z["bare"][tags][:,None]
    answer = z["bare"][z["a"]]
    rooms = np.stack([z["bare"][z[k]] for k in ("b","c")])
    names = [k+"_"+pos for k in LABELS[edit] for pos in "two"]
    rows = [ri(k) for k in names]
    tst = z["Y_token"][ci]
    oldA = tst[ri("A"),di("A")]
    if donor=="intact":
        ridx = [ai(k) for k in z["recipients"]]
        token = np.repeat(z["base_token"][li(r),ridx,None,:],2,axis=1)
        score = np.repeat(z["base_score"][li(r),ridx,None,:,:],2,axis=1).astype(float)
    else:
        cols = [di(k) for k in pair]
        token = tst[:,cols]
        score = z["Y_score"][ci][:,cols].astype(float)
    assert token.shape==(10,2,units) and np.all(token>=0)
    old_y = token[ri("A")]
    old = old_y==rooms
    correct = z["base_ok"]
    events = dict(base_A=correct[li(r),ai("A")],
                  base_donor=correct[li(d),[ai(k) for k in pair]].sum(0),
                  base_edited=correct[li(r),[ai(k) for k in names]].sum(0),
                  base_all=eligible(z,cell,donor,edit),
                  same_task=oldA==answer,
                  old_hit=old.sum(0),old_opposite=(old_y==rooms[::-1]).sum(0),
                  old_answer=(old_y==answer).sum(0),both_old=old.all(0))
    def unpack(raw):
        w = raw[rows].reshape(nlab,3,2,units,*raw.shape[3:])
        return (np.stack((w[:,0,0],w[:,1,1]),axis=1),
                np.stack((w[:,1,0],w[:,0,1]),axis=1),w[:,2])
    target,opposite,off = unpack(token)
    t,o,f = target==repl,opposite==repl,off==repl
    exact = t & old
    checks = old.all(0) & t.all((0,1)) & (off==rooms).all((0,1)) & (opposite==rooms).all((0,1))
    events.update(all_target=t.all((0,1)),all_opposite=o.all((0,1)),
                  all_off=f.all((0,1)),joint=checks)
    for name,flag in dict(target=t,opposite=o,off=f,follow_target=exact,
                          follow_opposite=o & old,follow_off=f & old,
                          specific=exact & (off==rooms),target_answer=target==answer,
                          opposite_answer=opposite==answer,off_answer=off==answer).items():
        events[name] = flag.sum((0,1))
    rates = {}
    n = 2*nlab
    for key,v in events.items():
        if key=="joint":
            continue
        denom = (2 if key in ("base_donor","old_hit","old_answer","old_opposite") else
                 3*nlab if key=="base_edited" else
                 1 if key in ("base_A","base_all","both_old","same_task","all_target","all_opposite","all_off") else n)
        rates[key+"_pct"] = v.astype(float)*(100/denom)
    for key,left,right in (("X_pp","target","opposite"),("T_pp","follow_target","follow_off"),
                           ("aligned_pp","follow_target","follow_opposite"),
                           ("off_pp","target","off"),("old_direction_pp","old_hit","old_opposite")):
        rates[key] = rates[left+"_pct"]-rates[right+"_pct"]
    if edit=="novel":
        rates["coherent14_pct"] = 100.*checks
        for name,wins,flag in (("target",target,t),("opposite",opposite,o),("off",off,f)):
            events["both_"+name] = flag.all(0).sum(0)
            events["both_"+name+"_strict"] = (flag.all(0) & old).sum(0)
            rates["both_"+name+"_pct"] = 50.*events["both_"+name]
            rates["label_"+name+"_pp"] = 100.*(
                flag.sum((0,1))-(wins==repl[::-1]).sum((0,1)))/n
        rates["double_X_pp"] = rates["both_target_pct"]-rates["both_opposite_pct"]
        rates["label_X_pp"] = rates["label_target_pp"]-rates["label_opposite_pp"]
    if donor in ("tie","otherTie") or donor in EDGES:
        # Match and reverse donors on exactly the same edited recipient.
        # opposite is indexed by donor, so swap its orientation axis here.
        events["disagree"] = (target!=opposite[:,::-1]).sum((0,1))
        events["forward"] = (t & ~o[:,::-1]).sum((0,1))
        events["backward"] = (o[:,::-1] & ~t).sum((0,1))
        events["other_change"] = events["disagree"]-events["forward"]-events["backward"]
        assert np.all(events["other_change"]>=0)
        assert np.array_equal(events["forward"]-events["backward"],events["target"]-events["opposite"])
        rates["min_error_pct"] = 50.*events["disagree"]/n
    tar,opp,other = unpack(score)
    def component(change, indices):
        return np.take_along_axis(change,indices[...,None],axis=-1)[...,0].mean((0,1))
    for key,ref in (("X",opp),("off",other)):
        diff = tar-ref
        rates[key+"_d"] = component(diff,tags[:,None])
        rates[key+"_a"] = component(diff,z["a"][None,None])
        rates[key+"_logit"] = rates[key+"_d"]-rates[key+"_a"]
    if donor in ("A","intact"):
        assert np.array_equal(events["target"],events["opposite"])
        assert np.allclose(rates["X_logit"],0)
    assert np.all(events["joint"]<=events["all_target"])
    return events,rates


def macro_masks(z):
    n = z["n"]
    u = 9*n
    masks = {"pooled":np.ones(u,dtype=bool)}
    for family,name in enumerate(FAM):
        masks[name] = np.arange(u)//n%3==family
    for seed in SEEDS:
        masks[f"seed{seed}"] = np.arange(u)//(3*n)==seed
    return masks


def samples(z,donor,edit,clean,shared,macros):
    base = "six" if donor in EDGES else donor
    for name,m in macros.items():
        yield name,"all",m
    for sample in ("common_clean","core_clean"):
        if base=="six" and sample=="core_clean":
            continue
        m = clean[base,edit,sample]
        if m.any():
            yield "pooled",sample,m
    support = z["support"]
    if support.any():
        yield "pooled","common_support",support
    if shared is not None:
        m = shared[base,edit,"common_clean"]
        if m.any():
            yield "pooled","all_models_clean",m


def counts(events,rates,mask,edit):
    nlab = len(LABELS[edit])
    units = int(mask.sum())
    eligible = mask.reshape(3,3,-1)
    group = eligible.all(1)
    n42 = int(group.sum()) if edit=="novel" else 0
    out = dict(units=units,programs=int(eligible.any(1).sum()),
               n=units*2*nlab,nold=2*units,nbase=3*units*nlab,n42=n42)
    out.update({k:int(v[mask].sum()) for k,v in events.items() if k!="joint"})
    out.update({k:float(v[mask].mean()) for k,v in rates.items() if k!="coherent42_pct"})
    if edit=="novel":
        out["coherent14"] = int(events["joint"][mask].sum())
        if n42:
            out["coherent42"] = int((events["joint"].reshape(3,3,-1).all(1) & group).sum())
            out["coherent42_pct"] = 100*out["coherent42"]/n42
    assert np.isclose(out["X_pp"],100*(out["target"]-out["opposite"])/out["n"])
    assert np.isclose(out["T_pp"],100*(out["follow_target"]-out["follow_off"])/out["n"])
    return out


def competence(model,z,macros):
    result = []
    for i,layout in enumerate(z["layouts"]):
        valid = np.isin(z["base_token"][i],z["bare"])
        for j,arm in enumerate(z["arms"]):
            for family,mask in macros.items():
                correct = z["base_ok"][i,j,mask]
                result.append(dict(model=model,layout=layout,arm=arm,family=family,
                                   target=BASE_TARGET.get(arm,"a"),units=correct.size,
                                   correct=int(correct.sum()),accuracy_pct=100*correct.mean(),
                                   outside_digits=int((~valid[j,mask]).sum())))
    return result


def six_donor_rows(model,z,macros):
    result = []
    for cell in ("PQ","QP"):
        ci,li = z["cells"].index(cell),z["layouts"].index(cell)
        for donor in SIX:
            room = donor[0]
            other = "w" if room=="t" else "t"
            token = z["Y_token"][ci,:,z["donors"].index(donor)]
            base = z["base_ok"][li,z["arms"].index(donor)]
            old = token[z["recipients"].index("A")]==z["bare"][z["b" if room=="t" else "c"]]
            for edit,labels in LABELS.items():
                def hit(pos):
                    return np.stack([token[z["recipients"].index(k+"_"+pos)]==z["bare"][z[k]]
                                     for k in labels]).sum(0)
                match,opp,off = hit(room),hit(other),hit("o")
                for family,m in macros.items():
                    units = int(m.sum())
                    n = units*len(labels)
                    result.append(dict(model=model,block=BLOCKS[model],cell=cell,donor=donor,
                        x=room,m=donor[1],z=donor[2],edit=edit,family=family,
                        units=units,correct=int(base[m].sum()),accuracy_pct=100*base[m].mean(),
                        n=n,old_hit=int(old[m].sum()),target=int(match[m].sum()),
                        opposite=int(opp[m].sum()),off=int(off[m].sum()),
                        target_pct=100*match[m].sum()/n,opposite_pct=100*opp[m].sum()/n,
                        X_pp=100*(match[m]-opp[m]).sum()/n,
                        T_pp=100*((match[m]-off[m])*old[m]).sum()/n))
    return result


class Paired:
    """Shared resampling matrix. All input estimates are means over units."""
    def __init__(self,n):
        self.n = n
        g = n//8
        rng = np.random.default_rng(BSEED)
        self.draws = np.hstack([rng.multinomial(g,np.full(g,1/g),size=BCOUNT)
                                for _ in SEEDS]).astype(float)
        self.jobs = []

    def group(self,v):
        return v.reshape(3,3,-1,8).sum((1,3)).reshape(-1).astype(float)

    def add(self,meta,measure,contrast,v,mask,k=0):
        if not mask.any():
            return
        if measure=="coherent42_pct":
            assert meta["edit"]=="novel"
            eligible = mask.reshape(3,3,-1).all(1)
            if not eligible.any():
                return
            # The caller provides an already-combined program outcome in this case.
            num = np.where(eligible,v,0).reshape(-1,8).sum(1)
            den = eligible.reshape(-1,8).sum(1).astype(float)
        else:
            num = self.group(np.where(mask,v,0))
            den = self.group(mask)
        assert np.isfinite(num).all() and den.sum()>0
        tag = "six" if k==6 else "order" if k==15 else ""
        data = dict(**meta,measure=measure,contrast=contrast,units=int(den.sum()),
                    adjusted_family=tag,comparisons=k or "")
        self.jobs.append((data,num,den,k))

    def intervals(self):
        rows = []
        for start in range(0,len(self.jobs),64):
            jobs = self.jobs[start:start+64]
            nums = np.stack([v[1] for v in jobs])
            weights = np.stack([v[2] for v in jobs])
            estimate = nums.sum(1)/weights.sum(1)
            den = weights @ self.draws.T
            out = nums @ self.draws.T
            ok = den>0
            np.divide(out,den,out=out,where=ok)
            if ok.all():
                lo,hi = np.quantile(out,[.025,.975],axis=1)
            else:
                out[~ok] = np.nan
                lo,hi = np.nanquantile(out,[.025,.975],axis=1)
            for i,(item,_,_,k) in enumerate(jobs):
                low,high = np.quantile(out[i],[.025/k,1-.025/k]) if k else ("","")
                rows.append(dict(**item,mean=float(estimate[i]),lo=lo[i],hi=hi[i],
                                 lo_bonf=low,hi_bonf=high,draws=int(ok[i].sum())))
        self.jobs.clear()
        return rows


def combinations():
    """A paired coefficient vector for each follow-up."""
    contrast = {a+"-"+b:{a:1,b:-1} for a,b in LAYOUT_MAIN}
    for a,b in (("QP","PQ"),("sQP","sPQ"),("FQP","FPQ"),("QPF","PQF"),
                ("FQP","QP"),("FPQ","PQ"),("PQF","PQ"),("QPF","QP"),
                ("QPtoPQ","PQ"),("PQtoQP","PQ"),("QP","QPtoPQ"),("QP","PQtoQP")):
        contrast[a+"-"+b]={a:1,b:-1}
    contrast["interaction"]={"QP":1,"PQtoQP":-1,"QPtoPQ":-1,"PQ":1}
    contrast["shuffle_by_order"]={"sQP":1,"sPQ":-1,"QP":-1,"PQ":1}
    contrast["filler_by_order"]={"QPF":1,"FQP":-1,"PQF":-1,"FPQ":1}
    for key in ("PQ","QP"):
        for op in OPS:
            alt = key+"_"+op
            contrast[alt+"-"+key]={alt:1,key:-1}
        contrast[key+"_keepQ-restoreQ"]={key+"_keepQ":1,key+"_restoreQ":-1}
    return contrast


def metadata(model,donor,edit,family,sample):
    return dict(model=model,block=BLOCKS[model],donor=donor,edit=edit,family=family,sample=sample)


def six_summary(z,panels,model,edit,masks,jobs):
    """Each coordinate is an equally weighted pair of oriented edges."""
    table = []
    all_c = {}
    for cell in ("PQ","QP"):
        values = {}
        for metric in ("X_pp","X_logit","T_pp","off_pp","target_pct","opposite_pct",
                       "base_donor_pct","off_pct","old_hit_pct","X_d","X_a"):
            terms = {}
            for key in "xmz":
                v = [panels[cell,key+side][1][metric] for side in ("1","2")]
                terms[key] = (v[0]+v[1])/2
            if metric in ("X_pp","X_logit"):
                suffix = metric[1:]
                for k in terms:
                    values["D"+k+suffix] = terms[k]
                values["C"+suffix] = terms["x"]-(terms["m"]+terms["z"])/2
            else:
                for k in terms:
                    values[k+"_"+metric] = terms[k]
        all_c[cell] = values
        for family,sample,mask in masks:
            meta = metadata(model,"six",edit,family,sample)
            row = dict(**meta,cell=cell,units=int(mask.sum()),n_per_coordinate=int(mask.sum())*4*len(LABELS[edit]))
            row.update({key:float(v[mask].mean()) for key,v in values.items()})
            table.append(row)
            for measure in ("Dx_pp","Dm_pp","Dz_pp","C_pp","C_logit","Dx_logit","Dm_logit","Dz_logit"):
                primary = (family=="pooled" and sample=="all" and edit=="novel" and measure=="C_pp")
                if family!="pooled" and (edit!="novel" or measure not in ("Dx_pp","Dm_pp","Dz_pp","C_pp")):
                    continue
                jobs.add(meta,measure,cell,values[measure],mask,6 if primary else 0)
    for family,sample,mask in masks:
        if family!="pooled":
            continue
        meta = metadata(model,"six",edit,family,sample)
        for measure in ("Dx_pp","Dm_pp","Dz_pp","C_pp","C_logit"):
            jobs.add(meta,measure,"QP-PQ",all_c["QP"][measure]-all_c["PQ"][measure],mask)
    return table


def level_requests(jobs,meta,cell,mask,rates):
    d,edit = meta["donor"],meta["edit"]
    if meta["family"]!="pooled":
        if d not in ("cycle","tie") or edit!="novel" or cell not in LAYOUTS:
            return
        metrics = ("X_pp","T_pp","X_logit")
    elif meta["sample"]!="all":
        if d not in ("cycle","tie") or edit!="novel":
            return
        metrics = ("X_pp","T_pp","X_logit","coherent14_pct","coherent42_pct")
    elif d in ("cycle","tie") and edit=="novel":
        metrics = ("X_pp","X_logit","T_pp","old_direction_pp","target_pct","opposite_pct",
                   "off_pct","coherent14_pct","coherent42_pct","base_A_pct","base_donor_pct",
                   "base_edited_pct","aligned_pp","off_pp","X_d","X_a","double_X_pp","label_X_pp")
        if d=="tie":
            metrics += ("same_task_pct","min_error_pct")
    elif d in ("A","intact"):
        return
    else:
        metrics = ("X_pp","X_logit","T_pp")
    for measure in metrics:
        if measure in rates:
            jobs.add(meta,measure,cell,rates[measure],mask)


def contrast_requests(z,jobs,model,panels,edit,macros,clean):
    main = {a+"-"+b for a,b in LAYOUT_MAIN}
    for donor in ("cycle","tie","other","otherTie","P","Q"):
        controls = donor not in ("tie","cycle")
        for label,coeff in combinations().items():
            if not all((cell,donor) in panels for cell in coeff):
                continue
            if (controls or edit=="duplicate") and label not in main|{"QP-PQ","interaction"}:
                continue
            use = [("pooled","all",macros["pooled"])]
            if not controls and edit=="novel":
                good = np.logical_and.reduce([panels[cell,donor][0]["base_all"] for cell in coeff])
                use.append(("pooled","paired_clean",good))
                if label in main|{"interaction","QP-PQ"}:
                    use.append(("pooled","common_clean",clean[donor,edit,"common_clean"]))
                    if donor=="tie":
                        use.extend((name,"all",v) for name,v in macros.items() if name!="pooled")
            for family,sample,mask in use:
                meta = metadata(model,donor,edit,family,sample)
                core = not controls and edit=="novel" and family=="pooled"
                metrics = ["X_pp","X_logit","T_pp"] if core else ["X_pp"]
                if core and sample=="all":
                    metrics += ["coherent14_pct","coherent42_pct"]
                    if donor=="tie":
                        metrics += ["same_task_pct","base_A_pct"]
                for metric in metrics:
                    value = sum(weight*panels[cell,donor][1][metric] for cell,weight in coeff.items())
                    primary = (core and donor=="tie" and sample=="all" and metric=="X_pp" and label in main)
                    jobs.add(meta,metric,label,value,mask,15 if primary else 0)
    for donor,other in (("cycle","other"),("tie","otherTie")):
        meta = metadata(model,donor+"-"+other,edit,"pooled","all")
        for cell in CELLS:
            if (cell,other) not in panels:
                continue
            for metric in ("X_pp","X_logit","T_pp","old_direction_pp"):
                value = panels[cell,donor][1][metric]-panels[cell,other][1][metric]
                jobs.add(meta,metric,cell,value,macros["pooled"])


def movement_rows(z,panels,model,edit,jobs,macros):
    idx = np.arange(z["t"].size)
    t,w = z["t"],z["w"]
    assert np.all(t!=w)
    positions = np.argsort(z["qo"],axis=0)
    moved = np.argsort(z["sqo"],axis=0)
    t0,w0 = positions[t,idx],positions[w,idx]
    t1,w1 = moved[t,idx],moved[w,idx]
    both = (t0!=t1) & (w0!=w1)
    masks = dict(all_programs=macros["pooled"],both_moved=both,
                 new_slots=both & (t0!=w1) & (w0!=t1),reversed_rank=(t0<w0)!=(t1<w1))
    out = []
    for name,subset in masks.items():
        for family,rendering in macros.items():
            if name!="both_moved" and family!="pooled":
                continue
            mask = subset & rendering
            if not mask.any():
                continue
            for donor in PAIRS:
                for base in ("PQ","QP"):
                    alt = "s"+base
                    meta = metadata(model,donor,edit,family,name)
                    for cell in (base,alt):
                        events,rates = panels[cell,donor]
                        row = counts(events,rates,mask,edit)
                        out.append(dict(**meta,cell=cell,**row))
                    if (name!="all_programs" and donor in ("tie","cycle") and
                        family=="pooled" and edit=="novel"):
                        for metric in ("X_pp","X_logit","T_pp","same_task_pct"):
                            first = panels[base,donor][1][metric]
                            second = panels[alt,donor][1][metric]
                            jobs.add(meta,metric,base,first,mask)
                            jobs.add(meta,metric,alt,second,mask)
                            jobs.add(meta,metric,alt+"-"+base,second-first,mask)
    return out


def compatibility(z,model,panels):
    """Original donor and shared-rule accuracy sensitivity on exact matched groups."""
    jobs = Paired(z["n"])
    groups = dict(crossed=("PQ","PQtoQP","QPtoPQ","QP"),
                  shuffled=("PQ","sPQ","QP","sQP"),
                  padded=("FPQ","PQF","FQP","QPF"))
    ids = [z["recipients"].index(k) for k in ("A","d1_t","d1_w","d1_o","d2_t","d2_w","d2_o")]
    rows = []
    for panel,cs in groups.items():
        raw = {}
        complete = np.ones_like(z["a"],dtype=bool)
        for cell in cs:
            v = z["Y_token"][z["cells"].index(cell),ids,z["donors"].index("A")]
            ok = v==z["bare"][z["a"]]
            all_ok = ok.all(0)
            events,rates = panels[cell,"tie"]
            complete &= events["base_all"] & all_ok
            raw[cell] = dict(original_correct=100.*ok[0],edited_correct=100.*ok[1:].mean(0),
                             stable=100.*all_ok,valid_digit=100.*np.isin(v[0],z["bare"]),
                             shared_X=rates["X_pp"],shared_joint14=rates["coherent14_pct"])
        for sample,m in (("all",np.ones_like(complete)),("stable_control",complete)):
            for cell in cs:
                for measure,value in raw[cell].items():
                    meta = dict(model=model,block=BLOCKS[model],panel=panel,sample=sample)
                    jobs.add(meta,measure,cell,value,m)
    for item in jobs.intervals():
        rows.append(dict(model=model,block=BLOCKS[model],panel=item["panel"],sample=item["sample"],
                         cell=item["contrast"],measure=item["measure"],units=item["units"],
                         percent=item["mean"],lo=item["lo"],hi=item["hi"],draws=item["draws"]))
    return rows


def analyze(model,z,clean,shared):
    macros = macro_masks(z)
    jobs = Paired(z["n"])
    cells,six,movement = [],[],[]
    z["support"] = z["base_ok"].all((0,1))
    for edit in LABELS:
        panels = {}
        for donor,pair in ALL_PAIRS.items():
            masks = tuple(samples(z,donor,edit,clean,shared,macros))
            for cell in CELLS:
                if not set(pair)<=expected_columns(cell):
                    continue
                events,rates = row_events(z,cell,donor,edit)
                if edit=="novel":
                    rates["coherent42_pct"] = 100.*events["joint"].reshape(3,3,-1).all(1)
                panels[cell,donor] = events,rates
                for family,sample,mask in masks:
                    meta = metadata(model,donor,edit,family,sample)
                    d,r = layout_pair(cell)
                    if donor=="intact":
                        d = r
                    row = counts(events,rates,mask,edit)
                    cells.append(dict(**meta,cell=cell,D=d,R=r,
                                      actual_block=BLOCKS[model]+int(cell.endswith("_next")),
                                      plus=pair[0],minus=pair[1],**row))
                    level_requests(jobs,meta,cell,mask,rates)
        six.extend(six_summary(z,panels,model,edit,tuple(samples(z,"six",edit,clean,shared,macros)),jobs))
        contrast_requests(z,jobs,model,panels,edit,macros,clean)
        movement.extend(movement_rows(z,panels,model,edit,jobs,macros))
        if edit=="novel":
            stable = compatibility(z,model,panels)
    effects = jobs.intervals()
    primary = [row for row in effects if row["adjusted_family"]]
    assert sum(r["adjusted_family"]=="six" for r in primary)==2
    assert sum(r["adjusted_family"]=="order" for r in primary)==5
    for row in primary:
        print(f"{model} {row['measure']} {row['contrast']} {row['mean']:.4f} "
              f"[{row['lo_bonf']:.4f}, {row['hi_bonf']:.4f}] adjusted pp",flush=True)
    return dict(cells=cells,six=six,effects=effects,primary=primary,movement=movement,compatible=stable,
                competence=competence(model,z,macros),six_donors=six_donor_rows(model,z,macros),
                audit=audit(model,z))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli = argparse.ArgumentParser(description="Paired post-intervention analysis on matched donors and table order.")
    cli.add_argument("models",nargs="*")
    cli.add_argument("--root",type=Path,default=HERE/"results")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--n-per-seed",type=int)
    args = cli.parse_args()
    models = args.models or list(BLOCKS)
    if not set(models)<=set(BLOCKS) or len(set(models))!=len(models):
        cli.error("Use q27 q4 l8 at most once each")
    if args.n_per_seed is not None and (args.n_per_seed<8 or args.n_per_seed%8):
        cli.error("Choose a positive multiple of 8")
    out = args.out or args.root
    out.mkdir(parents=True,exist_ok=True)
    data = {m:arrays(args.root,m,args.n_per_seed) for m in models}
    n = data[models[0]]["n"]
    for z in data.values():
        assert z["n"]==n
        assert all(np.array_equal(z[k],data[models[0]][k]) for k in (*AUX,"qo","sqo"))
    clean = {m:clean_masks(z) for m,z in data.items()}
    shared = None
    if set(models)==set(BLOCKS):
        shared = {key:np.logical_and.reduce([clean[m][key] for m in models])
                  for key in clean[models[0]]}
    report = {}
    for m in models:
        bundle = analyze(m,data[m],clean[m],shared)
        for key,rows in bundle.items():
            report.setdefault(key,[]).extend(rows)
    report["bootstrap"] = [dict(generator="PCG64",seed=BSEED,draws=BCOUNT,group=8,
         groups_per_seed=n//8,n_per_seed=n,seeds=len(SEEDS),programs=n*len(SEEDS),
         units=n*len(SEEDS)*len(FAM),symbols=" ".join(FAM),models=" ".join(models),
         source_seeds=" ".join(map(str,ENTROPY)),primary_six=6,primary_order=15)]
    for kind,rows in report.items():
        name = out/f"{kind}7.csv"
        write(name,rows)
        print(name.name,len(rows),"rows",flush=True)


if __name__=="__main__":
    main()
