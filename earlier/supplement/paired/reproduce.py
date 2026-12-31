"""Run all paired analyses offline. Requires Python and NumPy only."""
import csv
import cross_model as cm
import numpy as np

OUT = cm.ROOT / "results"


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ci(row, metric):
    lo, hi = (row[metric+s] for s in ("_lo","_hi"))
    return f"{100*row[metric]:.2f} [{100*lo:.2f}, {100*hi:.2f}]"


def receiver(model):
    z = cm.load_npz(model)
    arms = dict(zip(z["receiver_arms"].tolist(), z["receiver"].swapaxes(0,1)))
    target = 15 + cm.table_lookup(cm.program["S"], cm.a)[:, None]
    hit = {k: v == target for k,v in arms.items()}
    row = dict(model=model, **{k: v.mean() for k,v in hit.items()})
    row["invalid"] = ((arms["A_raw"] < 15) | (arms["A_raw"] > 22)).mean()
    # The original downstream analysis draws one batch at a time.
    rng = np.random.default_rng(841903)
    draws = np.zeros((cm.DRAWS,3))
    for s in cm.SEEDS:
        differences = np.stack([(hit["A_raw"][s].astype(float)-hit[k][s]).mean(0)
                                for k in ("A_raw_peer","blank","zero")], axis=-1)
        unit = differences.reshape(32,8,3).mean(1)
        weights = rng.multinomial(32,np.full(32,1/32),size=cm.DRAWS)
        draws += (weights/32) @ unit
    for j,k in enumerate(("A_raw_peer","blank","zero")):
        metric = "raw_minus_"+k.removeprefix("A_raw_")
        row[metric] = row["A_raw"]-row[k]
        row[metric+"_lo"], row[metric+"_hi"] = np.quantile(draws[:,j]/3,[.025,.975])
    return row


def keys():
    """Matched, peer and blank responses to both oracle-addressed edits."""
    z = cm.load_npz("q27")
    arms = z["receiver_arms"].tolist()
    y = z["receiver"][:,[arms.index(k) for k in ("blank","A_raw","A_raw_peer")]]
    target_edit, off_edit = z["edits"].transpose(2,0,1,3,4)
    S, a, b, c = cm.program["S"], cm.a, cm.b, cm.c
    first_key = cm.program["so"][:,:,0]
    def value(k):
        return 15 + cm.table_lookup(S,k)[:,None,None]
    goal, changed = value(a), value(c)
    hit = y == goal
    joint = hit & (target_edit==changed) & (off_edit==goal)
    x = np.stack([hit,joint,y==15+S[:,None,None,:,0],y==value(first_key),
                  (target_edit==changed).astype("i1")-(off_edit==changed)],axis=-1)

    # Evaluate the eight fixed addresses on S and both edited tables.
    d = (a+1)%8
    for _ in range(2):
        d = np.where((d==b)|(d==c),(d+1)%8,d)
    assert ((d!=a)&(d!=b)&(d!=c)).all()
    key = np.arange(8)
    values = S+15
    target_table = np.where(key==a[...,None],changed[:,0,0,:,None],values)
    off_table = np.where(key==d[...,None],changed[:,0,0,:,None],values)
    fixed = ((values==goal[:,0,0,:,None]) &
             (target_table==changed[:,0,0,:,None]) & (off_table==goal[:,0,0,:,None]))
    assert np.array_equal(fixed, a[...,None]==key)

    masks = dict(all=np.ones_like(a,bool),nonzero=a!=0,
                 nonzero_pair=(a!=0)&(a[:,np.arange(256)^1]!=0),zero_not_first=first_key!=0)
    masks.update({str(k):a==k for k in key})
    rng = np.random.default_rng(642901)
    weights = rng.multinomial(32,np.full(32,1/32),size=(cm.DRAWS,3)).reshape(-1,96)
    rows = []
    for label, mask in masks.items():
        den = mask.reshape(96,8).sum(1)*3
        sums = (x*mask[:,None,None,:,None]).sum(2).reshape(3,3,32,8,5).sum(3)
        sums = sums.transpose(0,2,1,3).reshape(96,15)
        total = sums.sum(0).reshape(3,5)
        obs = total/den.sum()
        boot = (weights@sums).reshape(-1,3,5)/(weights@den)[:,None,None]
        row = dict(key=label,programs=int(mask.sum()),observations=int(den.sum()))
        for j,metric in enumerate(("hit","joint","S0","first","specific")):
            for k,name in enumerate(("blank","raw","peer")):
                row[metric+"_"+name] = obs[k,j]
                row[metric+"_"+name+"_count"] = int(total[k,j])
            delta = metric+"_raw_minus_peer"
            row[delta] = obs[1,j]-obs[2,j]
            row[delta+"_lo"], row[delta+"_hi"] = np.quantile(boot[:,1,j]-boot[:,2,j],[.025,.975])
        for k in key:
            row[f"fixed_{k}_count"] = 3*fixed[mask,k].sum()
        rows.append(row)
    return rows


def fixed_layers():
    z = cm.load_npz("fixed")
    for layer, gain, token, score in zip((40,48),(2,1),z["token"],z["score"]):
        for book in range(2):
            A,C,U = np.moveaxis(token[book],2,0) - (15+2*book)
            logits = score[book]
            unique = (logits==logits.max(-1,keepdims=True)).sum(-1)==1
            Cr,Ur = np.moveaxis(np.where(unique,logits.argmax(-1),-1),2,0)
            a,c = cm.a[:,None],cm.c[:,None]
            yield dict(layer=layer,gain=gain,exits=("0-7","2-9")[book],trials=A.size,
                       intact=(A==a).mean(),token=((C==a)&(U==c)).mean(),
                       rank=((Cr==a)&(Ur==c)).mean())


def main():
    print("Paired estimates in percent or percentage points, 95% percentile intervals")
    data = {m:cm.load(m) for m in cm.DEPTH}
    cross = cm.result_rows(data)
    save("cross_model", cross)
    for r in cross:
        if r["heldout"]=="all" and r["family"]=="pooled":
            print(r["model"]+("-"+r["minus"] if r["minus"] else ""),r["blocks"],
                  "room",ci(r,"room"),"transfer",ci(r,"transfer"))
    print("Model block changed rewrite swap Q-edit replay other (counts)")
    counts = [r for m in data for r in cm.raw_counts(m,data[m][1])]
    save("raw_counts",counts)
    for r in counts:
        print(*(r[k] for k in ("model","block","changed","rewrite","swap","q_edit","replay","other")))
    print("Receiver: model text gold hard soft raw peer and raw - peer")
    for m in data:
        r = receiver(m)
        save("receiver_"+m,[r])
        print(m,*(f"{r[k]*100:.2f}" for k in ("plain","gold","A_hard","A_soft","A_raw","A_raw_peer")),
              ci(r,"raw_minus_peer"))
    krows = keys()
    save("key_bias", krows)
    print("Key trials strict_raw strict_peer fixed_0 and strict difference")
    for r in krows:
        print(*(r[k] for k in ("key","observations","joint_raw_count","joint_peer_count","fixed_0_count")),
              ci(r,"joint_raw_minus_peer"))
    equal = {k:np.mean([r["joint_"+k] for r in krows[-8:]]) for k in ("raw","peer")}
    for k in range(8):
        equal[f"fixed_{k}"] = np.mean([r[f"fixed_{k}_count"]/r["observations"] for r in krows[-8:]])
    save("equal_key",[equal])
    print("Equal-key strict scores raw, peer, fixed",*(f"{equal[k]*100:.2f}" for k in ("raw","peer","fixed_0")))
    print("Fixed layer, gain, exits, intact, paired token, paired rank")
    layers = list(fixed_layers())
    save("fixed",layers)
    for r in layers:
        print(r["layer"],r["gain"],r["exits"],*(f"{r[k]*100:.2f}" for k in ("intact","token","rank")))


if __name__ == "__main__":
    main()
