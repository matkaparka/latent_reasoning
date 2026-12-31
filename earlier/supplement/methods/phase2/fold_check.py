"""Qwen3.8-27B same-answer transplant, leave one complete program seed out.

python -B fold_check.py [results] [--partial]
The first CSV preserves the phase-1 schema and per-fold bootstrap exactly.
The second estimates average held-out differences with and without reselection.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import inputs_phase as ip

ROOT = Path(__file__).resolve().parent
MODEL = "q27"
DEPTH = 64
DRAWS = 10000
ARMS = ("A", "swap", "rewrite", "edit", "other")
COLUMNS = "model heldout family block null swap rewrite other difference lo hi".split()
POOLED = "model family folds programs blocks null swap rewrite other difference lo hi reselect_lo reselect_hi same_blocks".split()


def check(x, message):
    if not x:
        raise ValueError(str(message))


def csv_write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load(folder, model=MODEL, depth=DEPTH):
    """Return [training split, symbol, nonterminal layer, donor, table]."""
    jobs = []
    for seed in ip.SEEDS:
        a = ip.data(seed, 8, "test")
        r = np.arange(len(a["x"]))
        b = a["Q"][r, a["P"][r, a["j"]]]
        parts = []
        for family in ip.FAM:
            path = folder / "causal" / f"{model}_{seed}_{family}.npz"
            with np.load(path, allow_pickle=False) as z:
                check(str(z["dataset"]) == ip.fingerprint(a), path)
                keys = z["A_keys"].tolist()
                check(sorted(keys) == sorted(ARMS), path)
                bare, pred = z["bare"], z["A_patch_token"]
                check(bare.shape == (8,) and len(set(bare)) == 8 and (bare >= 0).all(), path)
                check(pred.shape == (depth, len(ARMS), 256) and (pred >= 0).all(), path)
                pred = pred[:-1, [keys.index(k) for k in ARMS]]
                parts.append(pred == bare[b])
        jobs.append(np.stack(parts))
    return np.stack(jobs)


def choose(values):
    # Integer counts avoid unstable ordering of ties. No averaged holdout value
    # enters the choice. Terminal block has already been removed in load().
    n = values.sum(axis=(1, 4), dtype=np.int64)
    score = n[:, :, 2] - n[:, :, 4]
    return (score.sum(0) - score).argmax(1)


def resample_summary(values, layers, draws):
    """Keep all arms and symbols together and preserve each eight-table block."""
    S, F, D, _, B = values.shape
    M = B // 8
    delta = values[:, :, :, 2].astype("i1") - values[:, :, :, 4]
    # [seed, block of eight, layer, family]
    blocks = delta.reshape(S,F,D,M,8).sum(-1, dtype=np.int32).transpose(0,3,2,1)
    rng = np.random.default_rng(821017)
    fixed, fresh, stable = [], [], 0
    for start in range(0, draws, 256):
        n = min(256, draws-start)
        c = rng.multinomial(M, np.full(M, 1/M), size=(n,S)).astype("f4")
        by_seed = np.stack([c[:,s] @ blocks[s].reshape(M,-1).astype("f4")
                            for s in range(S)],axis=1).reshape(n,S,D,F)
        train = by_seed.sum(-1)
        choice = (train.sum(1,keepdims=True)-train).argmax(-1)
        stable += (choice==layers).all(1).sum()
        for chosen, bucket in ((np.broadcast_to(layers,choice.shape),fixed),(choice,fresh)):
            held = by_seed[np.arange(n)[:,None],np.arange(S),chosen].sum(1,dtype="f8") / (S*B)
            bucket.append(np.column_stack([held.mean(1),held]))
    return [np.quantile(np.concatenate(x), [.025,.975], axis=0) for x in (fixed, fresh)], stable/draws


def compute(values, draws=DRAWS, model=MODEL):
    layers = choose(values)
    rows, pooled = [], []
    labels = ("pooled", *ip.FAM)
    for k, layer in enumerate(layers):
        boot = np.random.default_rng(8113+k).integers(0,32,(draws,32))
        for i, label in enumerate(labels):
            sub = values[k,:,layer]
            y = sub.mean(0) if not i else sub[i-1].astype("f8")
            diff = y[2] - y[4]
            lo,hi = np.quantile(diff.reshape(32,8).mean(1)[boot].mean(1), [.025,.975])
            rows.append(dict(model=model,heldout=int(ip.ENTROPY[k]),family=label,block=int(layer)+1,
                       null=y[0].mean(),swap=y[1].mean(),rewrite=y[2].mean(),other=y[4].mean(),
                       difference=diff.mean(),lo=lo,hi=hi))
    (fixed, fresh), stability = resample_summary(values, layers, draws)
    for i, label in enumerate(labels):
        part = [r for r in rows if r["family"]==label]
        avg = {k:np.mean([r[k] for r in part]) for k in ("null","swap","rewrite","other","difference")}
        pooled.append(dict(model=model,family=label,folds=len(layers),programs=256*len(layers),
                      blocks="+".join(str(t+1) for t in layers), **avg,
                      lo=fixed[0,i],hi=fixed[1,i],reselect_lo=fresh[0,i],
                      reselect_hi=fresh[1,i],same_blocks=stability))
    return rows, pooled


def markdown(rows, pooled, missing):
    text = ["# 同答案移植的跨数据种子选层复核", "",
            "沿用第一阶段的非末层选择规则。两个完整提示的明文答案均为 a。"
            "把供体提示末位的状态放入受体，检查完整词表的首词元是否正好等于裸数字 b。"
            "b 是供体对应的房间在受体第二张表中的出口。rewrite 同时交换映射并保持明文答案，"
            "other 只动无关行。两者都按 b 计分，全部测试题都进入分母。", ""]
    if missing:
        text += [f"当前收到 {9-len(missing)}/9 个移植分片。为避免临时改动分析口径，等九份齐全后再做交叉选层。",
                 "", "待到达的分片为 " + "、".join(missing) + "。", ""]
        return "\n".join(text)
    text += ["每轮独立留出一批 256 张表。仅在另外两批 512 张表上，用三种房间符号等权的 rewrite 减 other 命中率选择第 1–63 层，平分取较早者。"
             "选定后锁层，再报告留出批的空操作、交换、等价改写和无关修改。层号从 1 开始。", "",
             "| 评估种子 | 选层种子 | 层 | 空操作 % | 交换 % | 等价改写 % | 无关修改 % | 差值 pp [95%] |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["family"]!="pooled":continue
        train = "、".join(str(s) for s in ip.ENTROPY if s!=r["heldout"])
        text.append("| "+" | ".join([str(r["heldout"]),train,str(r["block"]),
                    *[f"{r[k]*100:.2f}" for k in ("null","swap","rewrite","other")],
                    f"{r['difference']*100:+.2f} [{r['lo']*100:+.2f}, {r['hi']*100:+.2f}]"])+" |")
    text += ["", "## 三轮留出预测合并", "",
             "每张表只作为留出题计一次。每轮选中的层同样用于分符号评估。"
             "按种子分层，将同一组连续八表为一块，重抽一万次，保留所有配对条件和符号。"
             "固定层区间沿用已经选出的三层。重选敏感性区间在每轮重抽后重复整套选层及留出计分流程。", "",
             "| 房间符号 | 等价改写 % | 无关修改 % | 差值 pp | 固定层 95% | 重选 95% |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in pooled:
        text.append("| "+" | ".join([r["family"],*[f"{r[k]*100:.2f}" for k in ("rewrite","other","difference")],
                   *[f"[{r[p+'lo']*100:+.2f}, {r[p+'hi']*100:+.2f}]" for p in ("","reselect_")]])+" |")
    text += ["",f"重抽后同时复现三轮选层的比例为 {100*pooled[0]['same_blocks']:.2f}%。"
             "三轮共用选层数据，不能当作三次独立模型训练。重抽仅衡量固定权重、固定程序生成方式下的变化，"
             "不提供搜索校正后的显著性。此实验仅测单个提示末位状态的移植，不能排除多位置联合传递或其他解释。", "",
             "fold_check.csv 沿用第一阶段逐轮数据格式，fold_summary.csv 给出按留出预测合并后的指标。CSV 使用比例。",""]
    return "\n".join(text)


def report(folder,partial=False):
    folder = Path(folder)
    missing = [f"{MODEL}_{s}_{f}.npz" for s in ip.SEEDS for f in ip.FAM
               if not (folder/"causal"/f"{MODEL}_{s}_{f}.npz").is_file()]
    if missing and not partial:
        raise FileNotFoundError("Incomplete cross-fitting set, use --partial to report coverage: " + ", ".join(missing))
    rows, pooled = ([],[]) if missing else compute(load(folder))
    folder.mkdir(parents=True, exist_ok=True)
    csv_write(folder/"fold_check.csv", COLUMNS, rows)
    csv_write(folder/"fold_summary.csv", POOLED, pooled)
    (folder/"fold_check.md").write_text(markdown(rows,pooled,missing),encoding="utf-8")
    print("fold_check", len(rows), "rows", pooled[:1])
    return rows, pooled


def self_test():
    data = np.zeros((3,3,4,5,256),dtype=bool)
    data[0,:,0,2,:192] = True
    data[1:, :,1,2,:128] = True
    assert choose(data).tolist()==[1,0,0]
    perturb = data.copy()
    perturb[0,:,2,2] = True
    assert choose(perturb)[0] == 1
    assert choose(np.zeros_like(data)).tolist()==[0,0,0]
    data[:] = False
    data[:,:,2,2] = True
    data[:,:,2,4,::2] = True
    rows, pooled = compute(data,100)
    assert len(rows)==12 and len(pooled)==4
    assert all(r["difference"]==.5 and r["lo"]==r["hi"]==.5 for r in rows+pooled)
    assert pooled[0]["same_blocks"]==1 and pooled[0]["reselect_lo"]==.5
    assert "768" not in markdown([],[],["pending"])
    assert "跨数据" in markdown(rows,pooled,[])
    print("fold_check in-memory tests passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=ROOT/"results")
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:self_test()
    else:report(args.folder,args.partial)
