"""Offline, paired descriptive scoring of the pre-S commitment test."""
import csv
import json
import os
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import inputs_phase as ip
from downstream import MODELS, SEEDS, READS, require, sha, make_tables

DRAWS = 10_000


def decode(ids, book):
    hits = ids[..., None] == book
    return np.where(hits.any(-1), hits.argmax(-1), -1)


def strict(L):
    high = L.max(axis=-1, keepdims=True)
    return np.where((high == L).sum(-1) == 1, L.argmax(-1), -1)


def expected(depths):
    senders = ["A", "M", "C", "T1", "R1", "T2", "R2"]
    arms = ["blank", "zero", "plain", "plain_b", "gold", "gold_b", "gold_peer",
            "gold_edit", "plain_edit", "gold_sham", "plain_sham"]
    for arm in senders:
        for method in READS:
            key = arm + "_" + method
            arms.extend([key, key + "_peer"])
            if arm not in ("A", "M"):
                arms.extend([key + "_edit", key + "_sham"])
    for layer in depths:
        prefix = f"L{layer}_"
        arms.extend([prefix + k for k in ("gold", "A", "A_peer", "C", "C_peer")])
    return senders, arms


def verified(path, model, seed):
    with np.load(path, allow_pickle=False) as data:
        z = dict(data)
    require(str(z["model"]) == model and int(z["seed"]) == seed, path.name)
    require(np.array_equal(z["ix"], np.arange(128, 384)), "Wrong held-out indices")
    require(np.array_equal(z["fam"], ip.FAM), "Room order changed")
    require(np.array_equal(z["book"], np.arange(15, 23)), "Qwen digit-token IDs changed")
    require(str(z["test_hash"]) == ip.fingerprint(ip.data(seed, 8, "test")), "Wrong test tables")
    require(int(z["D"]) == 64 and int(z["cut"]) == 16, "Bad model depth")
    require(np.array_equal(z["depths"], np.arange(8, 65, 8)), "Missing depth controls")
    require(z["selected"].shape == (2, 2), "Bad calibration")
    senders, arms = expected(z["depths"])
    require(len(arms) == 123 and z["src"].tolist() == senders and z["arms"].tolist() == arms,
            "Missing or reordered conditions")
    require(np.array_equal(z["dir_layers"], np.unique(z["selected"][:, 0])), "Wrong steering layers")
    require(z["dir_hash"].shape == z["dir_layers"].shape, "Missing direction signatures")
    require(int(z["batch"]) == int(z["requested_batch"]), "Wrong batch")
    require((z["token"] >= 0).all() and (z["src_token"] >= 0).all(), "Negative vocabulary ID")
    for f in ("token", "logits"):
        v = z[f]
        for arm in ("A", "C"):
            key = "L64_" + arm
            require(np.array_equal(v[arms.index(key)], v[arms.index(key + "_peer")]),
                    "Final block affected downstream positions")
    null = np.array([(z["token"][arms.index("L64_" + k)] != z["token"][arms.index("blank")]).sum()
                     for k in ("gold", "A", "C")])
    require(np.array_equal(null, z["null_mismatch"]), "Null test counts")
    for k, v in make_tables(ip.data(seed, 8, z["ix"])).items():
        require(np.array_equal(z[k], v), "Input mismatch " + k)
    for prefix, tag in [("", "arms"), ("src_", "src")]:
        keys = z[tag].tolist()
        require(len(keys) == len(set(keys)), "Duplicate arms")
        y, L = z[prefix + "token"], z[prefix + "logits"]
        require(y.shape == (len(keys), 3, 256) and L.shape == (*y.shape, 8), "Bad shape")
        require(np.isfinite(L).all(), "Non-finite logits")
        p = decode(y, z["book"])
        require(((p < 0) | (p == L.argmax(-1))).all(), "Greedy prediction disagrees")
    require(np.array_equal(z["src_hard"], strict(z["src_logits"])), "Hard packet disagreement")
    return z


def score(z):
    n = len(z["a"])
    r = np.arange(n)
    a, b, c = (z[key] for key in "abc")
    peer = z["peer"]
    S = z["S"]
    A, B, C = (S[r, key] for key in (a, b, c))
    source = dict(zip(z["src"].tolist(), decode(z["src_token"], z["book"])))
    top = dict(zip(z["src"].tolist(), z["src_hard"]))
    pred = dict(zip(z["arms"].tolist(), decode(z["token"], z["book"])))
    raw = dict(zip(z["arms"].tolist(), z["token"]))
    rank = dict(zip(z["arms"].tolist(), strict(z["logits"])))
    metrics, contrasts = {}, {}
    for tag, p in source.items():
        key = "sender_" + tag
        metrics[key] = dict(a=p == a, b=p == b, invalid=p < 0, strict_a=top[tag] == a,
                            strict_b=top[tag] == b, ties=top[tag] < 0)
    for key, y in pred.items():
        v = metrics[key] = dict(Sa=y == A, Sb=y == B, Sc=y == C, invalid=y < 0,
                                strict_Sa=rank[key] == A, strict_Sb=rank[key] == B,
                                copy_a=y == a, copy_b=y == b)
        if key.endswith(("_edit", "_sham")):
            # Tables for scores above always refer to the unmodified S.
            continue
        src = key.split("_")[0]
        if src in top:
            code = top[src]
            if key.endswith("_peer"):
                code = code[:, peer]
            v["strict_key_route"] = (code >= 0) & (y == S[r, code])
            v["strict_key_available"] = code >= 0
        if key + "_peer" in pred:
            shuffled = pred[key + "_peer"]
            v["peer_key_a_in_peer_condition"] = shuffled == S[r, a[peer]]
            for ctrl in ("blank", "zero", key + "_peer"):
                contrasts[(key, ctrl, "Sa")] = (y == A).astype(float) - (pred[ctrl] == A)
                contrasts[(key, ctrl, "Sb")] = (y == B).astype(float) - (pred[ctrl] == B)
            if src.startswith("T"):
                ctrl = "R" + key[1:]
                contrasts[(key, ctrl, "Sa")] = (y == A).astype(float) - (pred[ctrl] == A)
                contrasts[(key, ctrl, "Sb")] = (y == B).astype(float) - (pred[ctrl] == B)
        if key + "_edit" in pred:
            target, off = pred[key + "_edit"], pred[key + "_sham"]
            v["target_Sc"] = target == C
            v["off_Sc"] = off == C
            v["joint_edit"] = (y == A) & (target == C) & (off == A)
            v["off_unchanged"] = raw[key + "_sham"] == raw[key]
            contrasts[(key + "_edit", key + "_sham", "Sc")] = (target == C).astype(float) - (off == C)
        if key in ("plain", "gold"):
            v["changed_key_joint"] = (y == A) & (pred[key + "_b"] == B)
    return metrics, contrasts


def paired(slices):
    """Equal weight per seed, within each seed resample 8-program blocks jointly."""
    keys = list(slices[0])
    require(all(set(t) == set(keys) for t in slices), "Inconsistent contrasts across seeds")
    rng = np.random.default_rng(841903)
    draws = np.zeros((DRAWS, len(keys)))
    base = np.zeros(len(keys))
    for contrasts in slices:
        z = np.stack([contrasts[k].mean(0) for k in keys], axis=-1)
        k = len(z) // 8
        require(k >= 1 and len(z) == 8 * k, "Bad anchor block")
        unit = z.reshape(k, 8, -1).mean(1)
        weights = rng.multinomial(k, np.full(k, 1 / k), size=DRAWS) / k
        draws += weights @ unit
        base += z.mean(0)
    lo, hi = np.percentile(draws / len(slices), [2.5, 97.5], axis=0)
    return {key: [float(x), float(l), float(h)]
            for key, x, l, h in zip(keys, base / len(slices), lo, hi)}


def pool(by_seed):
    arms = list(by_seed[0])
    require(all(set(s) == set(arms) for s in by_seed), "Inconsistent arms")
    summary = {}
    for name in arms:
        values = {}
        for k in by_seed[0][name]:
            z = np.concatenate([t[name][k] for t in by_seed], axis=1)
            values[k] = {"all": float(z.mean()), **dict(zip(ip.FAM, map(float, z.mean(1))))}
        summary[name] = values
    return summary


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=keys)
        out.writeheader()
        out.writerows(rows)


def pct(x):
    return f"{100*x:.2f}"


def interval(value):
    return f"{100*value[0]:+.2f} [{100*value[1]:+.2f}, {100*value[2]:+.2f}]"


def section(model, seeds, meta, stats, diffs, depths):
    def p(name, k):
        return pct(stats[name][k]["all"])
    def delta(name, ctrl, k="Sa"):
        return interval(diffs[name, ctrl, k])
    lines = [f"## {model}", ""]
    for i in seeds:
        points = "，".join(f"T{j+1} 为第 {int(l)} 层 × {g:g}" for j, (l, g) in enumerate(meta[i]["selected"]))
        lines.append(f"- 种子 {i}，{points}，接收层 {meta[i]['cut']}。末块零效应检查差异 {meta[i]['null']}。")
    lines += ["", "| 真值与空对照 | S[a] | S[b] | 表外 | 改键前后双中 | 单格严格跟随 | 目标减旁格，百分点 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("blank", "zero", "plain", "gold", "gold_peer"):
        extra = [p(k, "changed_key_joint"), p(k, "joint_edit"), delta(k+"_edit", k+"_sham", "Sc")] if k in ("plain", "gold") else ["—"] * 3
        lines.append("| " + " | ".join([k, p(k, "Sa"), p(k, "Sb"), p(k, "invalid"), *extra]) + " |")
    if min(stats[k]["Sa"]["all"] for k in ("gold", "plain")) < 0.5:
        lines += ["", "**接收基线偏低。** 真值明文或真值原型在本模型不足半数命中。无法将传递失败单独归因于发送端。"]
    tags = [k[7:] for k in stats if k.startswith("sender_")]
    lines += ["", "| 发送状态 | 实际 a | 实际 b | 表外 | 严格表内 a | 严格表内 b | 并列 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for tag in tags:
        fields = ["a", "b", "invalid", "strict_a", "strict_b", "ties"]
        lines.append("| " + " | ".join([tag, *[p("sender_"+tag, k) for k in fields]]) + " |")
    lines += ["", "| 接收方式 | S[a] | S[b] | 表外 | S[a] 减跨题 | S[a] 减空写 | S[a] 减匹配随机 | 单格严格跟随 | 目标减旁格 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in READS:
        for tag in tags:
            k = tag + "_" + method
            other = delta(k, "R" + k[1:]) if tag.startswith("T") else "—"
            edit = [p(k, "joint_edit"), delta(k + "_edit", k + "_sham", "Sc")] if k + "_edit" in stats else ["—", "—"]
            lines.append("| " + " | ".join([k, p(k, "Sa"), p(k, "Sb"), p(k, "invalid"),
                         delta(k, k + "_peer"), delta(k, "blank"), other, *edit]) + " |")
    lines += ["", "同层移植将发送端的回答末位直接写到接收端同层的键槽。两侧输入长度不同。末块后已无跨词元计算。", "",
              "| 层 | 真值原型 S[a] | A 的 S[a] | A 减跨题 | C 的 S[b] | C 减跨题（S[b]） |",
              "|---|---:|---:|---:|---:|---:|"]
    for l in depths:
        k = f"L{l}_"
        lines.append("| " + " | ".join([str(l), p(k+"gold", "Sa"), p(k+"A", "Sa"),
                    delta(k+"A", k+"A_peer"), p(k+"C", "Sb"), delta(k+"C", k+"C_peer", "Sb")]) + " |")
    return lines + [""]


def report(folder):
    folder = Path(folder)
    output, arm_rows, delta_rows = {}, [], []
    lines = ["# Qwen3.8-27B 的第三跳接收", "",
             "每个种子 256 张留出表，各有三种发送端符号。只查 x。a 为原表真值及复制表的全表缺失，b 为复制表明文。"
             "答缺失与明文冲突。S 是新置换，接收端看不到 P、Q、问题与历史缓存。", "",
             "raw 为原始残差直接移植。soft 和 hard 使用八候选外部读出。T 为校准后入选的方向，R 为匹配随机。"
             "blank 保留问号，zero 将槽清零，plain 显示真值，gold 注入真值原型。低于半数命中仅为读者提示。", "",
             "单格严格跟随要求原答 S[a]，改目标格后答 S[c]，改旁格后仍答 S[a]。目标减旁格只比较选中 S[c] 的比例。"
             "该诊断用真值寻址。两种改法都会产生重复值。", "",
             "率为百分比，差为百分点。每个数据种子内部按连续八题整块重抽，保留供受体和全部符号，"
             "10,000 次逐项 95% 百分位区间。仅描述给定模型及方向的程序变异，未做多重校正。", ""]
    for model in MODELS:
        files = {seed: folder / f"down_{model}_{seed}.npz" for seed in SEEDS}
        present = [seed for seed, f in files.items() if f.is_file()]
        if not present:
            lines.extend([f"## {model} 尚无结果", ""])
            continue
        if len(present) < len(SEEDS):
            lines.extend([f"**{model} 仅收到种子 {present}，下列为不完整结果。**", ""])
        vals, differences, meta = [], [], {}
        for s in present:
            z = verified(files[s], model, s)
            m, d = score(z)
            vals.append(m)
            differences.append(d)
            meta[s] = dict(selected=z["selected"].tolist(), cut=int(z["cut"]), null=z["null_mismatch"].tolist(),
                           D=int(z["D"]), file=sha(files[s]), source=str(z["source"]),
                           inputs=str(z["inputs"]), calibration=str(z["calibration"]), book=z["book"].tolist(),
                           config=str(z["config"]), tokenizer=str(z["tokenizer"]), weights_index=str(z["model_hash"]),
                           test_hash=str(z["test_hash"]), transformers=str(z["transformers_version"]),
                           torch=str(z["torch_version"]), gpu=str(z["gpu"]), batch=int(z["batch"]),
                           sender_lengths=z["src_len"].tolist(), tail=int(z["tail"]), slot=int(z["slot"]),
                           receiver_length=int(z["receiver_len"]), dirs=z["dir_hash"].tolist())
        require(len(set((o["source"],o["inputs"],o["D"],o["config"],o["tokenizer"],o["weights_index"])
                        for o in meta.values())) == 1, "Mismatched versions")
        pooled = pool(vals)
        diff = paired(differences)
        for group, summary, contrasts in [("pooled", pooled, diff), *[
                (str(seed), pool([v]), paired([d])) for seed, v, d in zip(present, vals, differences)]]:
            for k, row in summary.items():
                for f in ("all", *ip.FAM):
                    arm_rows.append(dict(model=model, seed=group, arm=k, family=f, **{c: v[f] for c,v in row.items()}))
            for (tag, ctrl, measure), (change, lo, hi) in contrasts.items():
                delta_rows.append(dict(model=model, seed=group, arm=tag, control=ctrl, metric=measure,
                                       change=change, lo95=lo, hi95=hi))
        output[model] = dict(metadata=meta, rates=pooled,
                             contrasts={" ".join(k): v for k,v in diff.items()})
        lines += section(model, present, meta, pooled, diff, z["depths"])
    require(output, "No worker results")
    lines += ["逐种子、逐符号概率见 down_arms.csv，配对差见 down_contrasts.csv。CSV 和 JSON 单位为比例。"
              "单格条件中的 Sa、Sb、Sc 一律对应原始 S 的编码。", ""]
    write_csv(folder/"down_arms.csv", arm_rows)
    write_csv(folder/"down_contrasts.csv", delta_rows)
    (folder/"down_summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf8")
    (folder/"down_summary.md").write_text("\n".join(lines), encoding="utf8")
    print("Summary written for", list(output), "in", folder)
    return output


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
