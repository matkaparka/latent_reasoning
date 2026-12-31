"""Paired, cross-fitted comparison from the causal and probe shards only.

python -B cross_model.py results ../phase1/results
python -B cross_model.py --self-test
"""
import argparse
import json
import os
from pathlib import Path
for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import inputs_phase as ip
import probe_phase as pp
import fold_check as fc

ROOT = Path(__file__).resolve().parent
DEPTH = {"q27": 64, "q4": 36, "l8": 32}
PAIRS = (("q27","q4"), ("q27","l8"), ("q4","l8"))
FAMILIES = ("pooled", *ip.FAM)
FIELDS = ("room","shuffle","room_gain","clean","clean_donor","null","rewrite","other","transfer")
S, F, B = len(ip.SEEDS), len(ip.FAM), 256
GROUP = 8
DRAWS = 10000


def on_query(folder, model, seed):
    """A probe predictions at exactly the question used by the transplant."""
    path = folder/"probe_run"/f"probe_{model}_{seed}.npz"
    data = ip.data(seed, 8)
    test = ip.data(seed, 8, "test")
    depth = DEPTH[model]
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        fc.check(meta["model"] == model and meta["seed"] == seed and meta["data"] == ip.fingerprint(data), path)
        fc.check(meta["fit"] == pp.FIT == 128 and np.array_equal(z["blocks"], np.arange(1, depth+1)), path)
        fc.check(np.array_equal(z["shuffled"], pp.shuffled(seed)) and np.array_equal(z["family"], ip.FAM), path)
        fc.check(z["kind"].tolist() == ["true","shuffle"] and z["target"].tolist() == ["room","exit"], path)
        pred, truth = z["A_pred"], z["A_truth"]
        fc.check(pred.shape == (depth,2,2,F,B,8) and ((pred >= -1) & (pred < 8)).all(), path)
        fc.check(np.array_equal(truth, pp.targets(data)["A"][:, pp.FIT:]), path)
        fc.check(np.array_equal(truth[0], test["P"]), path)
        good = pred == truth[None,None,:,None]
        fc.check(np.array_equal(good.mean((3,4,5)), z["A_acc"]), path)
        selected = np.take_along_axis(good[:-1,:,0], test["x"][None,None,None,:,None], axis=-1)[...,0]
    # training label, symbol, nonterminal layer, program
    room, shuffle = selected.transpose(1,2,0,3)
    clean, donor = [], []
    i = np.arange(B)
    a = test["Q"][i,test["P"][i,test["x"]]]
    for fam in ip.FAM:
        path = folder/"causal"/f"{model}_{seed}_{fam}.npz"
        with np.load(path, allow_pickle=False) as z:
            fc.check(str(z["dataset"]) == ip.fingerprint(test), path)
            tokens, keys = z["A_base_token"], z["A_keys"].tolist()
            fc.check(tokens.shape == (5,B) and (tokens>=0).all(), path)
            goal = z["bare"][a]
            clean.append(tokens[keys.index("A")] == goal)
            donor.append(tokens[keys.index("rewrite")] == goal)
    return room, shuffle, np.stack(clean), np.stack(donor)


def load(folder, model):
    # Same donor target b, arm order, truth fingerprints and selection as fold_check.
    patch = fc.load(folder, model, DEPTH[model])
    layers = fc.choose(patch)
    null, _, rewrite, _, other = np.moveaxis(patch, 3, 0)
    room, shuffle, clean, donor = map(np.stack, zip(*(on_query(folder,model,s) for s in ip.SEEDS)))
    fields = (room, shuffle, room.astype("i1")-shuffle, clean[:,:,None], donor[:,:,None],
              null, rewrite, other, rewrite.astype("i1")-other)
    x = np.stack(np.broadcast_arrays(*fields), axis=-1)
    # Integer totals keep exact ties, even in float32 matrix multiplies.
    blocks = x.reshape(S,F,-1,B//GROUP,GROUP,len(FIELDS)).sum(4).transpose(0,3,2,1,4)
    return np.ascontiguousarray(blocks, dtype="f4"), layers


def measure(blocks, weights):
    """Re-select nonterminal layer independently in each model and every draw."""
    n = len(weights)
    by_seed = np.stack([weights[:,s] @ blocks[s].reshape(B//GROUP,-1) for s in ip.SEEDS], axis=1)
    by_seed = by_seed.reshape(n,S,-1,F,len(FIELDS))
    transfer = by_seed[..., FIELDS.index("transfer")].sum(-1)
    choice = (transfer.sum(1,keepdims=True)-transfer).argmax(-1)
    held = by_seed[np.arange(n)[:,None], np.arange(S), choice].astype("f8") / B
    held = np.concatenate((held.mean(2,keepdims=True), held), axis=2)
    held = np.concatenate((held.mean(1,keepdims=True), held), axis=1)
    return held, choice


def estimate(data, draws):
    baseline, samples, chosen = {}, {}, {}
    for model,(blocks,layers) in data.items():
        value, choice = measure(blocks, np.ones((1,S,B//GROUP),dtype="f4"))
        fc.check(np.array_equal(choice[0], layers), "Layer mismatch "+model)
        baseline[model] = value[0]
        samples[model] = np.empty((draws,*value.shape[1:]))
        chosen[model] = np.empty((draws,S),dtype="i2")
    rng = np.random.default_rng(821017)  # shared draws, identical to fold_check
    m = B//GROUP
    for start in range(0,draws,256):
        size = min(draws-start,256)
        w = rng.multinomial(m,np.full(m,1/m),size=(size,S)).astype("f4")
        batch = slice(start,start+size)
        for model,(blocks,_) in data.items():
            samples[model][batch],chosen[model][batch] = measure(blocks,w)
    return baseline, samples, chosen


def result_rows(data, draws=DRAWS, pairs=PAIRS):
    base, boot, chosen = estimate(data,draws)
    rows = []
    for left,right in [*((m,"") for m in data),*pairs]:
        value = base[left] - (base[right] if right else 0.)
        delta = boot[left] - (boot[right] if right else 0.)
        lo,hi = np.quantile(delta, [.025,.975],axis=0)
        for k,seed in enumerate(("all",*ip.ENTROPY)):
            sub = slice(None) if not k else slice(k-1,k)
            def layers(model):
                return "+".join(str(int(layer)+1) for layer in data[model][1][sub]) if model else ""
            def retained(model):
                return np.mean(np.all(chosen[model][:,sub] == data[model][1][sub],axis=1)) if model else ""
            for f,label in enumerate(FAMILIES):
                row = dict(model=left,minus=right,heldout=seed,family=label,programs=S*B if not k else B,
                           blocks=layers(left),minus_blocks=layers(right),selection_repeat=retained(left),
                           minus_selection_repeat=retained(right),draws=draws)
                for j,name in enumerate(FIELDS):
                    row[name],row[name+"_lo"],row[name+"_hi"] = value[k,f,j],lo[k,f,j],hi[k,f,j]
                rows.append(row)
    return rows


def markdown(rows):
    lines = ["# 交叉选层下的房间读出与同答案移植", "",
        "本分析在观察到分离后追加，沿用原分片。三种模型使用相同测试程序。"
        "对每个模型分别留出一批 256 张原表，仅在另两批上选取 rewrite 减 other 首词元命中率最高的非末层。"
        "平分取较早层。选层使用三类房间符号的等权均值，同一轮的分符号结果沿用同一层。", "",
        "探针保存了逐题预测。这里从原表的八问中抽取移植所问的同一个 x，测外部线性探针对 P[x] 的识别率及其打乱训练标签对照。"
        "原表和改写供体的完整提示均应答 a。移植只替换提示末位状态，考察首词元是否为裸数字 b，即供体房间按受体出口表查出的结果。"
        "转移量为同层等价改写命中 b 的比例减去改动无关行后命中 b 的比例。全程不按答对与否筛选。", "",
        "## 三折留出结果", "",
        "层号按 931271、931283、931291 留出顺序排列。每份程序只贡献一次留出预测。单模型列为百分比，差值为百分点。", "",
        "| 模型 | 留出批 | 选层 | 房间读出 | 打乱 | 原题 | 供体 | 改写 | 无关 | 转移量 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def pct(r,key):
        return f"{100*r[key]:.2f}"
    def ci(r,key):
        return f"{100*r[key]:+.2f} [{100*r[key+'_lo']:+.2f}, {100*r[key+'_hi']:+.2f}]"
    def line(parts):
        lines.append("| "+" | ".join(map(str,parts))+" |")
    for r in rows:
        if not r["minus"] and r["family"]=="pooled":
            line([r["model"],r["heldout"],r["blocks"],*[pct(r,k) for k in
                  ("room","shuffle","clean","clean_donor","rewrite","other","transfer")]])
    lines += ["","## 合并三折，按房间符号拆分","",
        "| 模型 | 符号 | 房间读出 | 打乱 | 原题 | 改写 | 无关 | 转移量 [95%] |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if not r["minus"] and r["heldout"]=="all":
            line([r["model"],r["family"],*[pct(r,k) for k in ("room","shuffle","clean","rewrite","other")],ci(r,"transfer")])
    lines += ["","## 同题配对的模型差值","",
        "每列都按左侧模型减右侧模型，单位为百分点。净读出为各自的房间读出减打乱。转移量比较两个模型各自的改写减无关差。","",
        "| 模型差 | 符号 | 房间读出 [95%] | 净读出 [95%] | 原题 [95%] | 转移量 [95%] |",
        "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["minus"] and r["heldout"]=="all":
            line([r["model"]+" − "+r["minus"],r["family"],*[ci(r,k) for k in ("room","room_gain","clean","transfer")]])
    lines += ["","## 区间与限制","",
        f"每批内按连续八张原表为一块重抽 {rows[0]['draws']:,} 次。每次在各模型、符号、探针和移植条件之间共用相同的块计数，"
        "对三轮选层和留出测量全部重算，再对每次的同题配对差取第 2.5 与 97.5 百分位数。三个留出折共用选层数据。"
        "区间以现有预训练权重和已拟合的探针为条件，不涵盖重新训练或模型总体变化，未校正多重比较。","",
        "探针正确率和移植响应测量不同性质，量级不可直接相减。高读出不保证单点移植能改变答案。"
        "区间跨零不能证明等效，模型差也不能单独归因于规模。原题或供体首选低于半数的组需谨慎解释。","",
        "cross_model.csv 使用比例。minus 为空时给出单模型估计，否则为配对差。pooled 为三符号等权，num、cn、gr 分别为数字、中文与希腊字母。"
        "selection_repeat 表示重抽时该行所有折均复现原选层的比例。null 为同层空回放命中 b。",""]
    return "\n".join(lines)


def self_test(reference):
    data = {m:load(reference,m) for m in ("q4","l8")}
    rows = result_rows(data,512,(("q4","l8"),("q4","q4")))
    for m in data:
        vals = fc.load(reference,m,DEPTH[m])
        _, pooled = fc.compute(vals,512,m)
        for old in pooled:
            new = next(r for r in rows if r["model"]==m and not r["minus"] and
                       r["family"]==old["family"] and r["heldout"]=="all")
            assert old["blocks"]==new["blocks"]
            assert np.allclose([new["transfer"+s] for s in ("","_lo","_hi")],
                               [old["difference"],old["reselect_lo"],old["reselect_hi"]])
            assert old["same_blocks"]==new["selection_repeat"]
    for r in rows:
        if r["minus"]==r["model"]:
            assert all(r[field+s]==0 for field in FIELDS for s in ("","_lo","_hi"))
    assert "同题配对" in markdown(rows)
    print("cross_model phase-1 tests passed, no output files written")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",nargs="?",type=Path,default=ROOT/"results")
    p.add_argument("reference",nargs="?",type=Path,default=ROOT.parent/"phase1"/"results")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(args.reference)
    else:
        data={m:load(args.folder if m=="q27" else args.reference,m) for m in DEPTH}
        rows=result_rows(data)
        fc.csv_write(args.folder/"cross_model.csv",list(rows[0]),rows)
        (args.folder/"cross_model.md").write_text(markdown(rows),encoding="utf-8")
        print("Wrote",args.folder/"cross_model.md",len(rows),"rows")
