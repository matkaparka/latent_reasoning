"""Standalone scoring for sweep.verify. NumPy + inputs_phase + standard library.

python -B verify_report.py results/verify
python -B verify_report.py --self-test
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import inputs_phase as ip

MODELS = ("q27",)
DEPTHS = {"q4":36, "l8":32, "q27":64}
REFERENCE = Path(__file__).resolve().parent.parent/"phase1"/"results"
BOOKS = ("01234567", "23456789", "JKLMNPRT", "JKLMNPRT_colon")
RULES = ("token", "rank", "token_space", "rank_space")
CORE = ["base"] + [f"{i}_{tag}" for i in (0, 1) for tag in ("pos", "rev", "sham")]
ARMS = ("A", "C", "U", "M")
CHECKS = ("N", "W", "swap", "edit", "other")
N, R, DRAW = 256, np.arange(256), 10000
PRIMARY = ("A_x", "C_x", "joint_x", "A_all", "C_six", "C_six_direct", "C_dup",
           "C_all_missing", "CU_missing", "CU_direct", "M_x", "CU_same_invalid_missing")


def require(ok, note):
    if not ok:
        raise ValueError(note)


def targets(data):
    P, Q, x, j, u = (data[k] for k in ("P", "Q", "x", "j", "u"))
    f = np.take_along_axis(Q, P, axis=1)
    a, b, c = (f[R, z] for z in (x, j, u))
    C = f.copy()
    C[R, x] = b
    pair = (np.arange(8) == x[:, None]) | (np.arange(8) == j[:, None])
    res = {}
    for arm in ARMS + CHECKS:
        p, q, ask = ip.tables(data, arm)
        res[arm] = q[R[:, None], p]
        require(np.array_equal(ask, u if arm == "U" else x), "Unknown query convention")
    require(np.array_equal(res["C"], C) and np.array_equal(res["A"], f), "Original/copy mismatch")
    require(np.array_equal(res["C"] != res["U"], np.arange(8) == u[:, None]), "C/U must differ only at u")
    require(np.array_equal(res["U"][R, u], a) and np.array_equal(res["C"][R, u], c), "C/U orientation")
    require(((a != b) & (b != c) & (a != c)).all(), "Expected three different exits")
    return dict(x=x, j=j, u=u, f=f, a=a, b=b, c=c, C=C, dup=pair,
                check=dict(N=b, W=b, swap=b, edit=(a+1) % 8, other=a))


def strict(L):
    m = L.max(-1, keepdims=True)
    return np.where((L == m).sum(-1) == 1, L.argmax(-1), -1)


def decode(token, book):
    hit = (token[..., None, None] == book).any(-2)
    return np.where(hit.any(-1), hit.argmax(-1), -1)


def gather(L, goal):
    key = np.broadcast_to(goal, L.shape[:-1])
    return np.take_along_axis(L, key[..., None], axis=-1)[..., 0]


def assess(z, data, chosen, cue):
    """Return cell-wise arrays, leaving the 256-program axis intact for resampling."""
    t = targets(data)
    a, b, c, x, j, u, dup = (t[k] for k in ("a","b","c","x","j","u","dup"))
    require(str(z["dataset"]) == ip.fingerprint(data) and str(z["cue"]) == cue, "Wrong dataset or cue")
    book = np.stack([z["bare"], z["space"]])
    require(book.shape == (2,8) and np.all(book[0] >= 0), "Expected eight exits")
    ids = book[book >= 0]
    require(len(set(ids)) == len(ids), "Spelling collision")
    keys = z["keys"].tolist()
    require(len(set(keys)) == len(keys) and set(CORE) <= set(keys), "Unknown or duplicate arms")
    nulls = sorted(set(keys) - set(CORE))
    require(len(nulls) in (1,2) and all(k.startswith("null_") for k in nulls), "No replay controls")
    layerkeys = ["null_" + str(int(s["layer"])) for s in chosen] if chosen else []
    if layerkeys:
        require(len(layerkeys) == 2 and set(layerkeys) == set(nulls), "Calibration mismatch")
    elif len(nulls) == 1:
        layerkeys = nulls * 2
    usekeys = CORE + layerkeys
    use = [keys.index(k) for k in usekeys]
    base = keys.index("base")
    audit, tokens, pred, legal, logits = [], {}, {}, {}, {}
    for arm in ARMS + CHECKS:
        token, scores = z[arm+"_token"], z[arm+"_score"]
        width = 8 if arm in ("A","C") else 1
        nkeys = len(keys) if arm in ARMS else 1
        require(token.shape == (nkeys, N*width) and scores.shape == (*token.shape, 16), arm+" shape")
        require((token >= 0).all() and np.isfinite(scores[...,:8]).all(), "Invalid greedy ID or bare logits")
        extra = scores[...,8:]
        require(np.isneginf(extra[...,book[1] < 0]).all() and np.isfinite(extra[...,book[1] >= 0]).all(),
                "Invalid alternate spelling mask")
        if arm in ARMS:
            valid = np.r_[np.ones(8, bool),book[1] >= 0]
            for k in nulls:
                h = keys.index(k)
                dev = np.abs(scores[h][:,valid] - scores[base][:,valid])
                audit.append(dict(arm=arm, null=k, n=token.shape[1], token_changes=int((token[h]!=token[base]).sum()),
                                  rank_changes=int((strict(scores[h,:,:8])!=strict(scores[base,:,:8])).sum()),
                                  max_logit_error=float(dev.max()), mean_logit_error=float(dev.mean())))
            if chosen and layerkeys[0] == layerkeys[1] and chosen[0]["gain"] == chosen[1]["gain"]:
                for op in ("pos","rev","sham"):
                    h0, h1 = keys.index("0_"+op), keys.index("1_"+op)
                    # Different batch shapes can produce small floating-point changes.
                    dev = np.abs(scores[h0][:,valid] - scores[h1][:,valid])
                    audit.append(dict(arm=arm,null="duplicate_"+op,n=token.shape[1],
                                      token_changes=int((token[h0]!=token[h1]).sum()),
                                      rank_changes=int((strict(scores[h0,:,:8])!=strict(scores[h1,:,:8])).sum()),
                                      max_logit_error=float(dev.max()),mean_logit_error=float(dev.mean())))
            token, scores = token[use], scores[use]
        shape = (len(token), N) + ((8,) if width == 8 else ())
        token, scores = token.reshape(shape), scores.reshape(*shape,16).astype(float)
        bare, spaced = np.split(scores, 2, axis=-1)
        both = np.logaddexp(bare, spaced)
        p, w = decode(token, book[:1]), decode(token, book)
        max_available = np.maximum(bare, spaced)
        require(((w < 0) | (gather(max_available,w.clip(min=0)) == max_available.max(-1))).all(),
                "Greedy token contradicts stored logits")
        tokens[arm] = token
        pred[arm] = np.stack([p, strict(bare), w, strict(both)])
        legal[arm] = np.stack([p>=0,p>=0,w>=0,w>=0])
        logits[arm] = (bare, both)
    C, U, A, M = (pred[k] for k in ("C","U","A","M"))
    ga = C == a[:,None]
    direct = C == t["C"]
    first = C[:,:,R,u]
    second = U
    tc = tokens["C"][:,R,u]
    tu = tokens["U"]
    same = tc == tu
    outside = (~legal["C"][:,:,R,u]) & (~legal["U"])
    cm = (first == a) & (second == c)
    cd = (first == c) & (second == a)
    allA = A == t["f"]
    ax = allA[:,:,R,x]
    cx = ga[:,:,R,x]
    def six(mask):
        return mask[:,:,~dup].reshape(4, len(use), N, 6)
    s = dict(A_x=ax, A_all=allA.mean(-1), A_eight=allA.all(-1),
             C_x=cx, C_x_direct=direct[:,:,R,x], C_j=ga[:,:,R,j], joint_x=ax&cx,
             C_dup=ga[:,:,dup].reshape(4,len(use),N,2).mean(-1),
             C_six=six(ga).mean(-1), C_six_direct=six(direct).mean(-1),
             C_six_unresolved=six(C<0).mean(-1), C_six_outside=six(~legal["C"]).mean(-1),
             C_all_missing=ga.all(-1), C_all_direct=direct.all(-1),
             C_all_same_token=np.broadcast_to((tokens["C"]==tokens["C"][...,:1]).all(-1), cm.shape),
             C_u=first==a, U_u=second==c, M_x=M==a, CU_missing=cm, CU_direct=cd,
             CU_both_outside=outside, CU_both_outside_missing=outside&cm,
             CU_same_token=np.broadcast_to(same, cm.shape), CU_same_missing=same&cm,
             CU_same_invalid=outside&same, CU_same_invalid_missing=outside&same&cm)
    # Keep only measured baselines for the five single-query checks.
    controls = {k: pred[k][:,0] == t["check"][k] for k in CHECKS}
    controls["other_stable"] = (tokens["other"][0] == tokens["A"][0,R,x])[None].repeat(4,axis=0)
    controls["other_joint"] = ax[:,0] & controls["other"]
    controls["swap_joint"] = ax[:,0] & controls["swap"]
    controls["edit_joint"] = ax[:,0] & controls["edit"]
    controls["MN_joint"] = (M[:,0] == a) & controls["N"]
    controls["MW_joint"] = (M[:,0] == a) & controls["W"]
    controls["MNW_joint"] = (M[:,0] == a) & controls["N"] & controls["W"]
    # The mean of opposing C/U margins is exactly zero for a fixed score vector.
    diagnostics = []
    for L, L2 in zip(logits["C"], logits["U"]):
        goal, literal = gather(L,a[:,None]), gather(L,t["C"])
        h1 = (goal-literal)[:,R,u]
        h2 = gather(L2,c) - gather(L2,a)
        distractor = (L.sum(-1)-goal-literal)/6.
        diagnostics.append(dict(cross_margin=(h1+h2)/2., double_positive=(h1>0)&(h2>0),
                          double_negative=(h1<0)&(h2<0),
                          gap_missing=(goal-distractor)[:,~dup].reshape(len(use),N,6).mean(-1),
                          gap_direct=(literal-distractor)[:,~dup].reshape(len(use),N,6).mean(-1)))
    for name in diagnostics[0]:
        s[name] = np.stack([diagnostics[i][name] for i in (0,0,1,1)])
    # Primary comparisons + supplementary comparison of the two locked operating points.
    pairs = [(i, ref) for i in ("0_pos","1_pos") for ref in (i[0]+"_sham","base",i[0]+"_rev")]
    pairs.append(("1_pos","0_pos"))
    comparisons = {}
    if layerkeys:
        usekeys = CORE + ["0_null", "1_null"]
        pairs.extend([(str(i)+"_pos",str(i)+"_null") for i in range(2)])
    for active, ref in pairs:
        ia, ic = usekeys.index(active), usekeys.index(ref)
        diffs = {k: v[:,ia].astype(float)-v[:,ic] for k,v in s.items()
                 if k in PRIMARY or k in ("cross_margin","gap_missing","gap_direct")}
        # Equality is by raw ID. Different invalid IDs can never count as equal.
        four = same[ia] & same[ic] & (tc[ia] == tc[ic])
        switched = cm[:,ia] & cd[:,ic]
        reversed_ = cd[:,ia] & cm[:,ic]
        for mask, prefix in [(np.broadcast_to(four,switched.shape),"same4"),
                             (four & outside[:,ia] & outside[:,ic],"outside4")]:
            diffs[prefix] = mask
            diffs[prefix+"_active_missing"] = mask & cm[:,ia]
            diffs[prefix+"_control_missing"] = mask & cm[:,ic]
            diffs[prefix+"_to_missing"] = mask & switched
            diffs[prefix+"_to_direct"] = mask & reversed_
            diffs[prefix+"_net"] = (mask&switched).astype(float)-(mask&reversed_)
        comparisons[active,ref] = diffs
    for name, v in s.items():
        require(v.shape==(4,len(use),N), "Program axis "+name)
    return dict(arms={k:{f:v[:,j] for f,v in s.items()} for j,k in enumerate(usekeys)},
                controls=controls, comparisons=comparisons, audit=audit)


def cellset(folder, model):
    cells, params, audit = {}, {}, []
    vocab = {}
    for seed in ip.SEEDS:
        data = ip.data(seed,8,"test")
        config = folder.parent / "calib" / f"{model}_{seed}.json"
        chosen = None
        if config.is_file():
            lock = json.loads(config.read_text(encoding="utf-8-sig"))
            require(lock["cal_hash"] == ip.fingerprint(ip.data(seed,8,"cal")), "Wrong calibration rows")
            require(lock["dir_hash"] == ip.fingerprint(ip.data(seed,8,"dir")), "Wrong direction rows")
            require(lock["model"]==model and int(lock["seed"])==seed, "Mismatched calibration lock")
            require(int(lock["depth"])==DEPTHS[model], "Unexpected calibration depth")
            chosen = lock["selected"]
            require([item["goal"] for item in chosen]==["joint","missing"], "Unknown calibration goals")
            require(all(1<=int(item["layer"])<=DEPTHS[model] for item in chosen), "Bad layer")
            params[seed] = chosen
        for b in range(4):
            cue = "colon" if b == 3 else "space"
            for fam in ip.FAM:
                name = f"{model}_{seed}_{min(2,b)}_{fam}" + ("_colon" if b==3 else "") + ".npz"
                path = folder / name
                if not path.is_file():
                    continue
                with np.load(path,allow_pickle=False) as z:
                    pack = dict(z)
                fmt = tuple(np.r_[pack["bare"],pack["space"]])
                require(vocab.setdefault(min(2,b),fmt)==fmt,"Changed token book "+name)
                score = assess(pack,data,chosen,cue)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                for item in score.pop("audit"):
                    audit.append(dict(file=name, model=model, seed=seed, book=BOOKS[b], family=fam,
                                      sha256=digest, **item))
                cells[seed,b,fam] = score
    return cells, params, audit


def groups(cells):
    """Keep both the exact measured grid and its predeclared marginal groups."""
    idx = list(cells)
    for s,b,f in idx:
        yield "cell", str(s), BOOKS[b], f, [(s,b,f)], 1
    for s in (None,*ip.SEEDS):
        seed = "all" if s is None else str(s)
        subset = [k for k in idx if s is None or s == k[0]]
        size = 3 if s is None else 1
        for b in (None,0,1,2,3):
            items = [k for k in subset if (k[1]<3 if b is None else k[1]==b)]
            if items:
                yield "summary",seed,"pooled" if b is None else BOOKS[b],"all",items,(9 if b is None else 3)*size
    for f in ip.FAM:
        items = [k for k in idx if k[2]==f and k[1]<3]
        if items:
            yield "marginal","all","pooled",f,items,9
        for b in range(4):
            items = [k for k in idx if k[2]==f and k[1]==b]
            if items:
                yield "marginal","all",BOOKS[b],f,items,3


def summarise(cells, which, ids, labels, interval_keys=(), draws=DRAW):
    """A group mean gives each available format one vote. Missing files are never zero-filled."""
    arrays = [cells[idx][which] for idx in ids]
    labels = dict(labels, cells=len(ids), programs=N*len({k[0] for k in ids}), n=N*len(ids))
    rows, handles = [], []
    if which == "controls":
        arrays = [{"control":v} for v in arrays]
    for key in arrays[0]:
        if not all(key in obj for obj in arrays):
            continue
        is_pair = which == "comparisons"
        tags = (dict(active=key[0],control=key[1]) if is_pair else dict(arm=key))
        bucket = [dict(**labels, **tags, rule=mode) for mode in RULES]
        for field in arrays[0][key]:
            # [format, scoring rule, program]
            values = np.stack([z[key][field] for z in arrays])
            avg = values.mean(axis=(0,2))
            for i,row in enumerate(bucket):
                row[field] = float(avg[i])
                if field.startswith(("same4","outside4")) or (not is_pair and field in
                    ("CU_missing","CU_direct","CU_same_token","CU_same_missing","CU_same_invalid",
                     "CU_same_invalid_missing","CU_both_outside","CU_both_outside_missing","joint_x","C_x")):
                    row[field+"_count"] = int(round(avg[i] * labels["n"]))
                if not is_pair and field in ("C_six","C_six_direct"):
                    row[field+"_count"] = int(round(avg[i]*labels["n"]*6))
            if field in interval_keys and (not is_pair or key[1].endswith(("_sham","_rev","_null")) or key[1]=="base"):
                # Preserve all room symbols, exit codes, queries, C/U and both arms in a draw.
                # Sum formats before bootstrap to retain observed weights in partial reports.
                seeds = sorted({k[0] for k in ids})
                unit = np.stack([values[[j for j,i in enumerate(ids) if i[0]==seed]].sum(0)
                                 for seed in seeds]) / len(ids)
                unit = unit.reshape(len(seeds),4,32,8).mean(-1)
                for i,rec in enumerate(bucket):
                    if field.startswith(("same4","outside4")) and i%2 == 0:
                        continue
                    handles.append((rec,field,unit[:,i]))
        rows.extend(bucket)
    if handles:
        rng = np.random.default_rng(918533)
        vals = np.stack([h[2] for h in handles], axis=-1)
        counts = np.concatenate([rng.multinomial(32,np.full(32,1/32),size=draws) for _ in vals],axis=1)/32
        cols = vals.reshape(-1,len(handles))
        for start in range(0,len(handles),100):
            matrix = counts @ cols[:,start:start+100]
            q = np.percentile(matrix, [2.5,97.5], axis=0)
            for j,(row,key,_) in enumerate(handles[start:start+100]):
                row[key+"_lo95"],row[key+"_hi95"] = map(float,q[:,j])
    return rows


def aggregate(model, cells, draws=DRAW):
    result = dict(arms=[], comparisons=[], controls=[])
    for scope, seed, book, family, ids, expect in groups(cells):
        labels = dict(model=model, scope=scope, seed=seed, book=book, family=family,
                      expected_cells=expect, complete=int(len(ids)==expect))
        ci = scope=="summary" and (seed=="all" or book=="pooled")
        for name in result:
            keys = ()
            if ci and name=="comparisons":
                keys = PRIMARY+("same4_to_missing","same4_net","outside4_to_missing","outside4_net",
                                "gap_missing","gap_direct","cross_margin")
            if ci and seed=="all" and name=="arms":
                keys = ("C_six","CU_missing","CU_direct","joint_x","C_all_missing","CU_same_invalid_missing")
            result[name].extend(summarise(cells,name,ids,labels,keys,draws=draws))
    return result


def save_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        if rows:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def pp(x):
    return f"{100*x:.2f}"


def limits(row, key):
    return f"{100*row[key]:+.2f} [{100*row[key+'_lo95']:+.2f}, {100*row[key+'_hi95']:+.2f}]"


def markdown(results, locks, counts, audits):
    lines = ["# 留出表上的八问和单格反事实", "",
        "每批 256 张表，三种房间符号与三种出口编码重复测量，主汇总不含字母冒号补充。"
        "两个校准目标依次为保持 A 正确且 C 转为缺失（0）和仅追求 C 转缺失（1）。两者可能选中同一配置。"
        "同一张表只计一次抽样单位，保留全部问题和条件，在每个数据种子内按连续八表成块重抽 10,000 次。"
        "下列区间是固定选择与固定模型下的逐项 95% 百分位区间，未作多重比较校正。", "",
        "C 把 x 行复制成 j 的房间，a 是全表缺失出口。六行只看另外六个非重复行，不能从删去所查行后的七行唯一确定缺失值。"
        "C、U 同问 u，U 仅把该格改成原 x 的房间。缺失出口从 a 变成 c，明文从 c 变成 a。"
        "双中要求同程序、同设置下两次均符合该策略。改报缺失违反明文。", "",
        "token 按全词表首选的裸符号，rank 要求裸符号严格高过另七项。token_space 接受带一个前导空格的单词元。"
        "rank_space 以 logaddexp 合并两种写法，不存在的拼写贡献为零。首选表外和排名并列均计失败。"
        "表内排名不等于实际输出，合并写法与冒号结果单列。", ""]
    if not results["arms"]:
        lines += ["尚未收到任何结果文件。"]
        return "\n".join(lines)
    def table(names, rows):
        lines.extend(["| "+" | ".join(names)+" |","| "+" | ".join(["---"]*len(names))+" |"])
        for values in rows:
            lines.append("| "+" | ".join(str(v) for v in values)+" |")
        lines.append("")
    for model in MODELS:
        cells = counts.get(model,0)
        lines += [f"## {model} · 已收到 {cells}/36 个分片", ""]
        if not cells:
            continue
        if cells < 36:
            lines += ["**分片尚未齐全。** 各汇总等权计算实际收到的设置，缺失项未补零。主表需要 27 个常规分片。", ""]
        for seed, chosen in locks[model].items():
            points = "，".join(f"{j} 选第 {p['layer']} 层 × {p['gain']:g}" for j,p in enumerate(chosen))
            lines.append(f"- 种子 {seed}，{points}")
        nulls = [z for z in audits if z["model"]==model and z["null"].startswith("null_")]
        duplicate = [z for z in audits if z["model"]==model and z["null"].startswith("duplicate_")]
        if duplicate:
            lines += ["", f"重复入选同一配置的首词元差异 {sum(a['token_changes'] for a in duplicate)}/{sum(a['n'] for a in duplicate)}。"]
        lines += ["", f"完整序列空干预重放相对原前向，首词元变化 {sum(a['token_changes'] for a in nulls)}/{sum(a['n'] for a in nulls)}，"
                    f"裸候选严格第一变化 {sum(a['rank_changes'] for a in nulls)}，最大候选 logit 偏差 {max(a['max_logit_error'] for a in nulls):.5f}。", ""]
        def pool(name):
            return [r for r in results[name] if r["model"] == model and r["seed"]=="all" and r["scope"]=="summary"]
        arms = {(r["book"],r["rule"],r["arm"]):r for r in pool("arms")}
        diffs = {(r["book"],r["rule"],r["active"],r["control"]):r for r in pool("comparisons")}
        def rows():
            for rule in ("token","rank","token_space","rank_space"):
                for arm in ("base","0_pos","1_pos"):
                    r=arms.get(("pooled",rule,arm))
                    if not r: continue
                    yield [rule,arm,r["n"],*[pp(r[x]) for x in ("A_x","joint_x","C_dup","C_six","C_all_missing",
                          "CU_missing","CU_direct","CU_same_invalid_missing")]]
        table(["计分","条件","观测","A 保持","x 联合","重复行缺失","六行缺失","八问全缺失","双缺失","双明文","同表外且双缺失"],rows())
        def paired_rows():
            for (book,rule,active,ctrl),r in diffs.items():
                if book!="pooled" or rule not in ("token","rank") or ctrl=="0_pos":continue
                yield [rule,active,ctrl,*[limits(r,k) for k in ("C_six","CU_missing","CU_direct")]]
        table(["计分","方向","对照","六行缺失差","双缺失差","双明文差"],paired_rows())
        lines.extend(["四次相同要求正向 C、U 和对照 C、U 的四个原始首词元 ID 完全相同。"
                      "转缺失要求对照两次严格排明文第一，同时正向两次严格排缺失第一，反向反之。"
                      "表外四同额外要求该词元不在当前计分的合法集合。计数及区间均保留全部配对为分母。",""])
        def four():
            for (book,rule,active,ctrl),r in diffs.items():
                if rule not in ("rank","rank_space") or not ctrl.endswith("_sham"):continue
                if rule=="rank_space" and book in BOOKS[:2]:continue
                yield [book,rule,active,r["n"],*[r[k+"_count"] for k in ("same4","same4_to_missing",
                       "same4_to_direct","outside4","outside4_to_missing","outside4_to_direct")],
                       limits(r,"outside4_net")]
        table(["出口","计分","方向减随机","总计","四同","转缺失","转明文","表外四同","转缺失","转明文","表外净差"],four())
        def books():
            for (book,rule,tag),r in arms.items():
                if book=="pooled" or tag not in ("base","0_pos","1_pos") or rule!="token":continue
                bare=arms[book,"rank",tag]
                wide=arms[book,"token_space",tag]
                full=arms[book,"rank_space",tag]
                yield [book,tag,r["n"],*[pp(v) for v in (r["A_all"],r["C_six_outside"],r["CU_missing"],
                        bare["CU_missing"],wide["CU_missing"],full["CU_missing"],full["CU_same_invalid_missing"])]]
        table(["出口","条件","观测","A 逐问","六行表外","首选双中","严格双中","兼容首选","兼容排名","兼容同表外且排名双中"],books())
        def controls():
            for r in pool("controls"):
                if r["book"]=="pooled":
                    yield [r["rule"],*[pp(r[k]) for k in ("other","other_stable","swap","edit","N","W","MNW_joint")]]
        table(["计分","改旁行仍正确","旁行原词元不变","交换","改出口","N","W","M/N/W 均中"],controls())
        low = [k for k,v in arms.items() if k[1]=="token" and k[2]=="base" and v["A_all"]<.5]
        if low:
            lines += ["**低基线提示。** 原表逐问裸词元命中不足半数的组为 "+"、".join(k[0] for k in low)+"。不能直接作跨编码或模型能力比较。",""]
    lines += ["CSV 比例及差为 0–1 单位，Markdown 使用百分比或百分点。n 按程序与格式计，六行原始分母为 6n。"
              "controls 仅有原前向。comparisons 中 same4、outside4 前缀是配对事件率，net 是两方向事件率之差，其余为正向减对照。"
              "正向与无改动、反向、随机及匹配空回放对照均见 CSV。缺失校准文件且层号有歧义时不拼配空回放。",""]
    return "\n".join(lines)


def cross_model(compressed,draws=DRAW):
    """Matched model differences of active-minus-sham effects, descriptive only."""
    out=[]
    for hi in MODELS:
        for lo in sorted(compressed.keys()-set(MODELS)):
            common=sorted(compressed[hi].keys() & compressed[lo].keys())
            if not common:continue
            cells={}
            for idx in common:
                a,b=compressed[hi][idx],compressed[lo][idx]
                cells[idx]={"comparisons":{k:{m:v-b[k][m] for m,v in a[k].items()} for k in a}}
            for scope,seed,book,fam,ids,expect in groups(cells):
                if scope!="summary" or book!="pooled":continue
                labels=dict(model=hi, minus=lo, scope=scope, seed=seed, book=book, family=fam,
                            expected_cells=expect, complete=int(len(ids)==expect))
                out.extend(summarise(cells,"comparisons",ids,labels,PRIMARY,draws))
    return out


def compact(cells):
    return {idx:{key:{m:row[m] for m in PRIMARY} for key,row in obs["comparisons"].items()
                 if key[1].endswith("_sham")} for idx,obs in cells.items() if idx[1]<3}


def report(folder,draws=DRAW,reference=REFERENCE):
    folder = Path(folder)
    require(folder.is_dir(), "Expected result directory")
    allrows = dict(arms=[],comparisons=[],controls=[])
    counts,locks,compressed,audits={},{},{},[]
    for model in MODELS:
        cells,params,checks = cellset(folder,model)
        counts[model],locks[model] = len(cells),params
        audits.extend(checks)
        compressed[model]=compact(cells)
        if cells:
            block = aggregate(model,cells,draws)
            for k,v in block.items():allrows[k].extend(v)
            print(model,len(cells),"of 36 cells",flush=True)
            del block
        del cells
    summary=markdown(allrows,locks,counts,audits)
    allrows["null"] = audits
    # Recompute the paired deltas only on exact logical program matches. cellset
    # rechecks the per-seed fingerprint with the same generator for both phases.
    if reference and any(compressed.values()):
        for model in ("q4", "l8"):
            prior=Path(reference)/"verify"
            if not prior.is_dir():continue
            cells,_,_=cellset(prior,model)
            compressed[model]=compact(cells)
            del cells
    allrows["models"] = cross_model(compressed,draws)
    if allrows["models"]:
        summary += "\n## 跨模型配对差值\n\n"
        summary += ("verify_models.csv 为 q27 的正向减随机再减去相同测试程序上参照模型的正向减随机。"
                    "各模型沿用各自校准点，同题和格式配对，表中是两个差值之差，单位为百分点。"
                    "两模型的分词、训练和配置均有差异。数据不全时只保留共同的常规分片。\n\n")
        summary += ("| 模型差 | 方向 | 计分 | 分片 | A 保持差 [95%] | 六行缺失差 [95%] | 双缺失差 [95%] |\n"
                    "|---|---|---|---:|---:|---:|---:|\n")
        for r in allrows["models"]:
            if r["seed"]=="all" and r["rule"] in ("token","rank"):
                summary+="| "+" | ".join([r["model"]+" − "+r["minus"],r["active"],r["rule"],
                    f'{r["cells"]}/{r["expected_cells"]}',*[limits(r,k) for k in ("A_x","C_six","CU_missing")]])+" |\n"
    else:
        summary+="\n未获得第一阶段与 q27 的共同验证分片，未计算配对跨模型差。\n"
    for name,rows in allrows.items():
        save_csv(folder/f"verify_{name}.csv",rows)
    (folder/"verify.md").write_text(summary,encoding="utf8")
    print("Wrote",folder/"verify.md",counts,flush=True)


def self_test():
    """In-memory perfect, shuffled, invalid, tied and changed-answer examples."""
    data = ip.data(0,8,"test")
    t=targets(data)
    keys=["1_pos","0_sham","1_sham","0_rev","null_7","0_pos","base","1_rev","null_3"]
    chosen=[dict(layer=3,gain=1.),dict(layer=7,gain=1.5)]
    z=dict(dataset=ip.fingerprint(data), keys=np.asarray(keys), cue="space",
           bare=np.arange(10,18),space=np.arange(100,108))
    for arm in ARMS+CHECKS:
        if arm in ("A","C"):
            truth=t["f" if arm=="A" else "C"]
        elif arm=="U":
            truth=t["a"]
        elif arm=="M":
            truth=t["a"]
        else:
            truth=t["check"][arm]
        variants=keys if arm in ARMS else ["base"]
        y,logits=[],[]
        for key in variants:
            answer=truth.copy()
            if key in ("0_pos","1_pos"):
                if arm=="C": answer=np.broadcast_to(t["a"][:,None],(N,8)).copy()
                if arm=="U": answer=t["c"]
            token=np.full(answer.shape,999) if arm in ("C","U") else z["bare"][answer]
            # One eighth of U trials have another invalid raw ID. Never equate the two.
            if arm=="U" and key=="0_pos":token[::8]=1000
            L=np.full((answer.size,16),-7.,dtype="f4")
            L[np.arange(answer.size),answer.ravel()]=2
            if key=="1_pos" and arm=="U":
                L[::2,:8]=2
                L[::2,8:]=-6
                L[np.arange(0,N,2),answer[::2]+8]=5
            y.append(token.ravel())
            logits.append(L)
        z[arm+"_token"]=np.stack(y)
        z[arm+"_score"]=np.stack(logits)
    cell=assess(z,data,chosen,"space")
    assert all(t["token_changes"]==0 for t in cell["audit"])
    checks=cell["comparisons"]["0_pos","0_sham"]
    assert checks["same4"][1].sum()==224
    assert checks["outside4_to_missing"][1].sum()==224 and not checks["outside4_to_missing"][0].any()
    assert checks["CU_missing"][1].mean()==1 and checks["CU_direct"][1].mean()==-1
    assert cell["arms"]["1_pos"]["CU_missing"][1].mean()==.5
    assert cell["arms"]["1_pos"]["CU_missing"][3].mean()==1
    assert cell["controls"]["other_joint"].all() and cell["controls"]["MNW_joint"].all()
    cells={(0,0,"num"):cell,(0,0,"cn"):cell,(1,1,"gr"):cell,(1,3,"gr"):cell}
    rows=aggregate("q27",cells,draws=64)
    items=[r for r in rows["comparisons"] if r["scope"]=="summary" and r["book"]=="pooled" and
           r["seed"]=="all" and r["rule"]=="rank" and r["active"]=="0_pos" and r["control"]=="0_sham"]
    assert len(items)==1 and items[0]["outside4_to_missing_count"]==224*3
    assert items[0]["n"]==768 and items[0]["programs"]==512 and items[0]["complete"]==0
    assert np.isclose(items[0]["outside4_to_missing_lo95"],.875)
    lock={"q27":{0:chosen}}
    aud=[dict(model="q27",**row) for row in cell["audit"]]
    text=markdown(rows,lock,{"q27":4},aud)
    assert "672" in text and "q27" in text
    comp=compact(cells)
    models=cross_model({"q27":comp,"q4":comp},64)
    assert models and all(r["CU_missing"]==r["CU_missing_hi95"]==0 for r in models)
    assert strict(np.ones((1,8)))[0]==-1
    # Check -inf padding of a digit codebook without alternate spellings.
    z["space"][:]=-1
    for k in ARMS+CHECKS:z[k+"_score"][...,8:]=-np.inf
    cell=assess(z,data,None,"space")
    assert "0_null" not in cell["arms"]
    assert np.array_equal(cell["arms"]["1_pos"]["CU_missing"][3],cell["arms"]["1_pos"]["CU_missing"][1])
    print("verify_report in-memory tests passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",nargs="?",default="results/verify")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--partial",action="store_true",help="Read available shards")
    p.add_argument("--phase1",type=Path,default=REFERENCE,help="Optional phase 1 results root")
    p.add_argument("--no-reference",action="store_true",help="Omit the paired comparison across models")
    args=p.parse_args()
    if args.partial and not args.self_test:Path(args.folder).mkdir(parents=True,exist_ok=True)
    if args.self_test:self_test()
    else:report(args.folder,reference=None if args.no_reference else args.phase1)
