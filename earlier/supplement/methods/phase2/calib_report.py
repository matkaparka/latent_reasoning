"""Calibration-only audit for sweep.py. No model dependencies.

python -B calib_report.py results/calib
python -B calib_report.py --self-test
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import inputs_phase as ip

MODELS = ("q27",)
DEPTH = 64
EXPECTED = len(MODELS)*len(ip.SEEDS)
GAINS = (.25, .5, 1., 1.5, 2.)
GOALS = ("joint", "missing")
DOSE = ("raw", "normalized")
FAMILY = ("all", *ip.FAM)
RANK = "rank"


def require(ok, note):
    if not ok:
        raise ValueError(note)


def truth(seed):
    t = ip.data(seed,8,"cal")
    r = np.arange(64)
    f = np.take_along_axis(t["Q"],t["P"],axis=1)
    a,b = f[r,t["x"]], f[r,t["j"]]
    require((a!=b).all(), "Ambiguous endpoints")
    return a,b


def version(dose, gain, sign=1):
    """Return active and norm-matched sham indices, in the order of the saved tensor."""
    offset = 2 + 20 * DOSE.index(dose) + 5 * int(sign < 0)
    i = offset + GAINS.index(gain)
    return i, i+10


def strict(L):
    tie = (L == L.max(axis=-1,keepdims=True)).sum(-1)>1
    return np.where(tie, -1, L.argmax(-1))


def decode(tok, alphabet):
    hit = np.zeros(tok.shape, dtype=bool)
    pred = np.full(tok.shape, -1, dtype=np.int8)
    for i, word in enumerate(alphabet):
        if word >= 0:
            np.equal(tok, word, out=hit)
            pred[hit]=i%8
    return pred


def metrics(y, a, b):
    """Input axes are family, prompt, block, condition, program."""
    ya, yc = y[:,0], y[:,1]
    ag, cg, direct = ya == a, yc == a, yc == b
    events = dict(A=ag, C=cg, joint=ag & cg, direct=direct,
                  joint_direct=ag & direct, unresolved_A=ya<0, unresolved_C=yc<0)
    # Return the pooled view followed by the three symbol-specific views.
    return {k: np.concatenate((v.mean((0,3))[None], v.mean(-1)),axis=0) for k,v in events.items()}


def inspect(model, seed, z, lock):
    D = int(lock["depth"])
    check_id = f"{model}_{seed}"
    if model in MODELS:
        require(D == DEPTH, f"Unexpected depth {D} in {check_id}")
    require(lock["model"]==model and lock["seed"]==seed, "Wrong lock "+check_id)
    for split in ("dir", "cal"):
        require(ip.fingerprint(ip.data(seed,8,split))==lock[split+"_hash"], "Mismatched input "+check_id)
    require(np.array_equal(z["G"],GAINS), "Gain grid changed")
    r, factor = z["relative"],z["factors"]
    require(r.shape==factor.shape==(D,) and np.isfinite(r).all() and (r>0).all(), "Bad dose ratio")
    require(np.allclose(factor,np.median(r)/r,rtol=1e-6), "Dose factors disagree")
    require(np.array_equal(r,lock["relative"]) and np.array_equal(factor,lock["normalized_gains"]), "JSON dose metadata")
    if "delta" in z:
        v = z["delta"]
        require(v.ndim==3 and len(v)==D and np.isfinite(v).all(), "Invalid direction")
    t, L = z["token"], z["score"]
    require(t.shape==(3,2,D,42,64) and L.shape==(*t.shape,16), "Wrong output shape")
    require((t>=0).all() and np.isfinite(L[...,:8]).all(), "Missing predictions")
    require(np.all(t[:,:,:,0]==t[:,:,:1,0]), "Baseline should repeat across cuts")
    require(np.all(L[:,:,:,0]==L[:,:,:1,0]), "Baseline logits changed across cuts")
    ids=np.concatenate([z["bare"],z["space"]])
    require(ids.shape==(16,) and np.all(ids[:8]>=0) and len(np.unique(ids[ids>=0]))==(ids>=0).sum(),
            "Invalid codebook")
    require(np.isneginf(L[...,ids<0]).all(), "Absent spellings must have score -inf")
    if (ids[8:]>=0).any():
        require(np.isfinite(L[...,8:][...,ids[8:]>=0]).all(), "Nonfinite valid alternative logit")
    bare=L[...,:8]
    tau = (t[:,:,:,0]!=t[:,:,:,1])
    err = np.abs(bare[:,:,:,0].astype(float)-bare[:,:,:,1])
    require(np.isclose(tau.mean(),lock["null_rate"],atol=1e-8), "Wrong replay token rate")
    require(np.isclose(err.mean(),lock["null_logit_mae"],atol=1e-7,rtol=1e-5), "Wrong replay MAE")
    a,b = truth(seed)
    y=strict(bare)
    rank_changes = y[:,:,:,0]!=y[:,:,:,1]
    scores={"rank": metrics(y,a,b)}
    decoded=decode(t,z["bare"])
    require(((decoded<0) | (np.take_along_axis(bare,decoded.clip(min=0)[...,None],-1)[...,0]
                           == bare.max(-1))).all(),"Greedy ID / candidate mismatch")
    scores["token"]=metrics(decoded,a,b)
    if (ids[8:]>=0).any():
        scores["token_space"]=metrics(decode(t,ids),a,b)
        scores["rank_space"]=metrics(strict(np.logaddexp(bare.astype(float),L[...,8:])),a,b)
    else:
        scores["token_space"],scores["rank_space"]=scores["token"],scores["rank"]
    null=[]
    for l in range(D):
        nu=err[:,:,l]
        null.append(dict(model=model,seed=seed,layer=l+1,depth=D,
                         n=tau[:,:,l].size,token_changes=int(tau[:,:,l].sum()),
                         strict_changes=int(rank_changes[:,:,l].sum()),
                         mae=float(nu.mean()),max_error=float(nu.max()),
                         A_delta=float(scores["rank"]["A"][0,l,1]-scores["rank"]["A"][0,l,0]),
                         C_delta=float(scores["rank"]["C"][0,l,1]-scores["rank"]["C"][0,l,0])))
    point = dict(model=model,seed=seed,D=D,relative=r,factor=factor,scores=scores,
                 directions=z.get("delta"),null=null)
    require(len(lock["selected"])==2, "Expected two selected configurations")
    for goal,frozen in zip(GOALS, lock["selected"]):
        chosen=select(point,"raw",goal)
        require(frozen["goal"]==goal and int(frozen["layer"])==chosen["layer"]
                and float(frozen["gain"])==chosen["gain"]
                and abs(float(frozen["score"])-chosen["objective"])<5.1e-9,
                "Selection mismatch "+check_id+" "+goal)
    return point


def objective(point, dose, goal, layer, gain, rule=RANK):
    m=point["scores"][rule]
    tag="joint" if goal=="joint" else "C"
    active,sham=version(dose,gain)
    return float(m[tag][0,layer-1,active]-m[tag][0,layer-1,sham])


def details(point,dose,layer,gain,rule=RANK,family=0,sign=1):
    D=point["D"]
    m=point["scores"][rule]
    l=layer-1
    f=point["factor"][l] if dose=="normalized" else 1.
    actual=gain*float(f)*sign
    pos,ctrl=version(dose,gain,sign) if gain else (0,1)
    row=dict(model=point["model"],seed=point["seed"],rule=rule,family=FAMILY[family],dose=dose,
             layer=layer,depth=D,rel_depth=layer/D,last_block=int(layer==D),gain=sign*gain,
             multiplier=actual,relative=float(point["relative"][l]),relative_shift=actual*float(point["relative"][l]))
    for name,values in m.items():
        y,z=values[family,l,pos],values[family,l,ctrl]
        row[name]=float(y)
        row[name+"_sham"]=float(z)
        row[name+"_diff"]=float(y-z)
    return row


def select(point,dose,goal,layer=None):
    """Exhaustive, independent reconstruction including deterministic tie-breaking."""
    m=point["scores"][RANK]
    ranking=[]
    for l in ([layer] if layer is not None else range(1,point["D"]+1)):
        for gain in GAINS:
            active,_=version(dose,gain)
            score=objective(point,dose,goal,l,gain)
            preserve=m["A"][0,l-1,active]
            ranking.append((round(score,8),round(float(preserve),8),-gain,-l))
    best=max(ranking)
    layer,gain=-best[3],-best[2]
    ties=[item for item in ranking if item[0]==best[0]]
    kept=[item for item in ties if item[1]==best[1]]
    row=details(point,dose,layer,gain)
    tok=details(point,dose,layer,gain,rule="token")
    target="joint" if goal=="joint" else "C"
    row.update(goal=goal,objective=row[target+"_diff"],locked=int(dose=="raw"),
               objective_ties=len(ties),layer_ties=len(set(t[3] for t in ties)),
               remaining_after_A_tie=len(kept),positive=int(best[0]>0),
               token_A=tok["A"],token_C=tok["C"],token_joint=tok["joint"],token_diff=tok[target+"_diff"])
    return row


def curve(point):
    for l in range(1,point["D"]+1):
        for rule in point["scores"]:
            for family in range(4):
                yield details(point,"baseline",l,0.,rule,family)
                for dose in DOSE:
                    for gain in GAINS:
                        for sign in (1,-1):
                            yield details(point,dose,l,gain,rule,family,sign)


def stability(points, picks):
    """Compare selections on *calibration* grids of the other seeds. No held-out claim."""
    rows=[]
    for i,source in enumerate(points):
        for j,other in enumerate(points):
            if i==j or other["model"]!=source["model"]:continue
            require(source["D"]==other["D"], "Model changed between seeds")
            for dose in DOSE:
                for goal in GOALS:
                    chosen=picks[i,dose,goal]
                    target=picks[j,dose,goal]
                    l,g=chosen["layer"],chosen["gain"]
                    score=objective(other,dose,goal,l,g)
                    cos=None
                    if source["directions"] is not None and other["directions"] is not None:
                        v,w=[p["directions"][l-1].astype(float).ravel() for p in (source,other)]
                        cos=float((v*w).sum()/np.sqrt((v*v).sum()*(w*w).sum()))
                    rows.append(dict(model=source["model"],source_seed=source["seed"],target_seed=other["seed"],
                             dose=dose,goal=goal,layer=l,gain=g,target_layer=target["layer"],target_gain=target["gain"],
                             same_layer=int(l==target["layer"]),same_point=int(l==target["layer"] and g==target["gain"]),
                             layer_distance=abs(l-target["layer"]),relative_depth_distance=abs(l-target["layer"])/source["D"],
                             source_objective=chosen["objective"],target_at_source_point=score,
                             target_maximum=target["objective"],regret=target["objective"]-score,cosine=cos))
    return rows


def scalar(x):
    return f"{100*x:.2f}"


def markdown(points,picks,stable,pending):
    lines=["# 冻结的选层规则与剂量校准复核", "",
       "**本页只使用发现集保存的方向信息和校准集预测。** 每个数据种子有 64 张校准表、每表三种房间符号。"
       "出口为 0–7。对各层同一后缀写入共享的 M−A 方向。所有配置在同一批校准表上评分。"
       "以下最大值受选择偏差影响，不代表留出性能。","",
       f"收到 {len(points)}/{EXPECTED} 对完整文件，已逐项核对数据指纹、剂量网格、空回放和两个原始锁定点。"]
    if pending:lines += ["","缺失或未配齐的组为 "+"、".join(pending)+"。"]
    if not points:return "\n".join(lines)
    lines+=["","A 是原题。C 将 x 行复制为 j 行，a 是原题答案也是 C 的缺失出口。回答 a 与 C 的明文冲突。"
       "joint 要求 A 与 C 同报 a，missing 只要求 C 报 a。选择依据为严格表内第一的命中率减同层、同增益随机。"
       "差值保留八位小数后平分，依次取 A 保留较高、倍率较小、层较早。不同目标可选中同一点。","",
       "表内率与首词元率均以百分比计，差用百分点。末块后没有后续块，干预可以直接改变读出。"
       "校准目标非正或许多设置并列时，选中层缺乏定位力。",""]
    def table(labels,rows):
        lines.extend(["| "+" | ".join(labels)+" |","| "+" | ".join(["---"]*len(labels))+" |"])
        for row in rows:lines.append("| "+" | ".join(map(str,row))+" |")
        lines.append("")
    for dose in DOSE:
        lines.extend(["## "+("原始倍率，已核对锁定文件" if dose=="raw" else "相对幅度归一化，描述性重选"),""])
        if dose=="normalized":
            lines+=["原始相对幅度等于方向矩阵范数除以原题同层后缀残差的均方根范数。"
                    "归一化按各自模型、种子内跨层中位数缩放，再乘同一组网格倍率。这些点没有替换原始锁定选择。",""]
        table(["模型","种子","目标","层","倍率","实际倍率","相对扰动 %","A","C 缺失","联合","目标差","首词元目标差","并列层","标记"],
              ([v["model"],v["seed"],v["goal"],f"{v['layer']}/{v['depth']}",v["gain"],f"{v['multiplier']:.4f}",
                *[scalar(v[k]) for k in ("relative_shift","A","C","joint","objective","token_diff")],v["layer_ties"],
                "、".join(s for s,test in [("末块",v["last_block"]),("非正",not v["positive"]),("A 低于半数",v["A"]<.5)] if test) or "—"]
               for (i,mode,g),v in picks.items() if mode==dose))
    lines+=["## 跨数据种子的稳定性","",
      "将一个种子选出的层号与倍率放到另一个种子的校准网格读取，保留后者自身的方向和归一化因子。"
      "差距为后者自身最大值减去该配置的目标差，包含选择偏差。成对统计是有序重复比较，不是独立复现次数。",""]
    table(["模型","剂量","目标","各批层×倍率","同层 / 比较","同点 / 比较","平均层距","对方校准差距","同层方向余弦"],
          stable_lines(points,picks,stable))
    lines+=["## 完整序列空干预回放","",
            "在相同原始提示上比较常规前向与后缀零增量回放。分母为 64 表 × 3 符号 × A/C × 所有层。"
            "反复比较相同原题不增加独立样本数。候选误差仅计裸数字。",""]
    table(["模型","种子","首选变化 / 总数","严格第一状态变化","平均绝对偏差","最大偏差"],
          ([p["model"],p["seed"],f"{sum(r['token_changes'] for r in p['null'])}/{sum(r['n'] for r in p['null'])}",
            sum(r["strict_changes"] for r in p["null"]),f"{np.mean([r['mae'] for r in p['null']]):.6f}",
            f"{max(r['max_error'] for r in p['null']):.5f}"] for p in points))
    lines+=["calib_curve.csv 逐层给出未动基线、原始与归一化剂量的正负向、同号随机及差值，分三种符号和合并。"
            "baseline 行的 sham 列表示空回放。token 按裸数字首词元，rank 按八候选严格第一，带 space 后缀的计分兼容前导空格。"
            "unresolved 在首词元口径为表外，在排序口径为并列。calib_layer.csv 给出逐层最佳正向倍率，calib_selected.csv 给出全层选择，"
            "calib_stability.csv 和 calib_null.csv 记录跨批比较及回放。CSV 中率与差均为比例。",""]
    return "\n".join(lines)


def stable_lines(points,picks,stable):
    for model in MODELS:
        for dose in DOSE:
            for goal in GOALS:
                vals=[picks[i,dose,goal] for i,p in enumerate(points) if p["model"]==model]
                if not vals:continue
                pairs=[r for r in stable if (r["model"],r["dose"],r["goal"])==(model,dose,goal)]
                cos=[r["cosine"] for r in pairs if r["cosine"] is not None]
                hits=lambda k: f"{sum(r[k] for r in pairs)}/{len(pairs)}" if pairs else "—"
                yield [model,dose,goal,"、".join(f"s{v['seed']}={v['layer']}×{v['gain']:g}" for v in vals),
                       hits("same_layer"),hits("same_point"),
                       f"{np.mean([r['layer_distance'] for r in pairs]):.2f}" if pairs else "—",
                       scalar(np.mean([r["regret"] for r in pairs])) if pairs else "—",
                       f"{np.mean(cos):.4f}" if cos else "—"]


def csv_file(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=None
        for row in rows:
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def report(folder):
    require(folder.is_dir(), "Expected calibration directory")
    points,pending=[],[]
    for model in MODELS:
        for seed in ip.SEEDS:
            code=f"{model}_{seed}"
            p=folder/(code+".npz")
            f=folder/(code+".json")
            if not p.is_file() or not f.is_file():
                pending.append(code)
                continue
            with np.load(p,allow_pickle=False) as archive:
                z=dict(archive)
            lock=json.loads(f.read_text(encoding="utf-8-sig"))
            item=inspect(model,seed,z,lock)
            points.append(item)
            del z
            print("Verified",code,lock["selected"],flush=True)
    picks={(idx,dose,goal):select(p,dose,goal) for idx,p in enumerate(points)
           for dose in DOSE for goal in GOALS}
    stable=stability(points,picks)
    csv_file(folder/"calib_curve.csv",(r for p in points for r in curve(p)))
    csv_file(folder/"calib_null.csv",(r for p in points for r in p["null"]))
    csv_file(folder/"calib_selected.csv",picks.values())
    def profile():
        for p in points:
            for dose in DOSE:
                for goal in GOALS:
                    for layer in range(1,p["D"]+1):
                        row=select(p,dose,goal,layer)
                        row["locked"]=0
                        yield row
    csv_file(folder/"calib_layer.csv",profile())
    csv_file(folder/"calib_stability.csv",stable)
    (folder/"calib.md").write_text(markdown(points,picks,stable,pending), encoding="utf8")
    print("Wrote",folder/"calib.md",f"({len(points)}/{EXPECTED})")


def self_test():
    # Force one tie in the raw joint grid, another optimum for the missing grid,
    # and a third optimum after normalization. No data or outputs are written.
    a,b=truth(0)
    y=np.empty((3,2,3,42,64),dtype="i4")
    y[:,0]=a
    y[:,1]=b
    y[:,1,0,3,:32]=a[:32]       # raw layer 1 gain .5, joint .5
    y[:,1,1,2,:32]=a[:32]       # raw layer 2 gain .25, joint .5
    y[:,1,2,6]=a                # raw layer 3 gain 2, missing 1
    y[:,0,2,6]=b                # but normal A damaged
    y[:,1,0,22,:48]=a[:48]     # normalized layer 1 gain .25, .75
    y[:,1,2,32]=a               # normalized sham alone must not win
    token=y+15
    L=np.zeros((*y.shape,16),dtype="f4")
    L[...,8:]=-np.inf
    np.put_along_axis(L,y[...,None],1.,axis=-1)
    z=dict(token=token,score=L,relative=np.array([1.,2.,4.]),factors=np.array([2.,1.,.5]),
           G=np.asarray(GAINS),bare=np.arange(15,23),space=np.full(8,-1),delta=np.ones((3,2,4)))
    choice=[dict(goal="joint",layer=2,gain=.25,score=.5),dict(goal="missing",layer=3,gain=2.,score=1.)]
    lock=dict(model="synthetic",seed=0,depth=3,relative=z["relative"].tolist(),normalized_gains=z["factors"].tolist(),
              null_rate=0.,null_logit_mae=0.,selected=choice,
              dir_hash=ip.fingerprint(ip.data(0,8,"dir")),cal_hash=ip.fingerprint(ip.data(0,8,"cal")))
    p=inspect("synthetic",0,z,lock)
    assert select(p,"raw","joint")["layer_ties"]==2
    assert select(p,"normalized","joint")["objective"]==.75
    assert select(p,"normalized","joint")["multiplier"]==.5
    assert len(list(curve(p)))==3*4*4*21
    points=[p,dict(p,seed=1)]
    picks={(i,d,g):select(t,d,g) for i,t in enumerate(points) for d in DOSE for g in GOALS}
    result=stability(points,picks)
    assert len(result)==8 and all(r["regret"]==0 and r["cosine"]==1 for r in result)
    assert "校准" in markdown(points,picks,result,[])
    assert strict(np.ones((2,8))).tolist()==[-1,-1]
    wrong=dict(lock,selected=[dict(choice[0],gain=.5),choice[1]])
    try:
        inspect("synthetic",0,z,wrong)
    except ValueError as exc:
        assert "Selection mismatch" in str(exc)
    else:
        raise AssertionError("A tampered lock passed")
    print("calib_report in-memory tests passed")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",default="results/calib",type=Path)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--partial",action="store_true",help="Read available calibration pairs")
    args=parser.parse_args()
    if args.partial and not args.self_test:args.folder.mkdir(parents=True,exist_ok=True)
    if args.self_test:
        self_test()
    else:
        report(args.folder)
