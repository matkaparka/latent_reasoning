"""Post hoc alternative layer selectors on the three paired models.

python -B alt_layer.py results ../phase1/results
Only the causal and probe_run shards used by cross_model.py are needed.
"""
from pathlib import Path
import argparse
import cross_model as cm
import fold_check as fc
import inputs_phase as ip
import numpy as np

RULES = {
    "swap_half": "swap 首达 50% 前一层",
    "swap_jump": "swap 最大上升前一层",
    "room_peak": "房间读出最高层",
}
MODELS = {"q27": "Qwen3.8-27B", "q4": "Qwen3-4B", "l8": "Llama-3.1-8B-Instruct"}


def select(swap, room):
    """[training seed, symbol, nonterminal block, program] -> zero-based block."""
    fc.check(swap.shape == room.shape and swap.ndim == 4, "Train array shape")
    axes = (0, 1, 3)
    n = swap.shape[0] * swap.shape[1] * swap.shape[3]
    pos = swap.sum(axes, dtype=np.int64)
    hits = np.flatnonzero(2 * pos >= n)
    fc.check(len(hits) > 0 and hits[0] > 0, "Missing block before 50% crossing")
    diff = np.diff(pos)
    fc.check(diff.max() > 0, "No positive swap jump")
    return {
        "swap_half": int(hits[0]) - 1,
        "swap_jump": int(diff.argmax()),
        "room_peak": int(room.sum(axes, dtype=np.int64).argmax()),
    }


def compute(root, model):
    patch = fc.load(root, model, cm.DEPTH[model])
    null, swap, rewrite, _, other = np.moveaxis(patch, 3, 0)
    room, shuffle, clean, donor = map(np.stack, zip(*(
        cm.on_query(root, model, seed) for seed in ip.SEEDS)))
    fc.check(swap.shape == room.shape == shuffle.shape, "Mismatched probe and patch")
    folds = np.arange(len(ip.SEEDS))
    choices = [select(swap[folds != s], room[folds != s]) for s in folds]
    out = []
    for rule in RULES:
        center = np.array([c[rule] for c in choices], dtype=np.int64)
        for offset in (-1, 0, 1):
            layer = center + offset
            fc.check(((layer >= 0) & (layer < room.shape[2])).all(),
                     f"No nonterminal neighbor for {model} {rule} {offset}")
            def held(z):
                return z[folds, :, layer, :]
            metrics = dict(clean=clean, donor=donor, room=held(room), shuffle=held(shuffle),
                           null=held(null), swap=held(swap), rewrite=held(rewrite),
                           other=held(other), transfer=held(rewrite).astype('i1') - held(other))
            for s, label in enumerate(("all", *ip.ENTROPY)):
                ix = slice(None) if not s else slice(s-1, s)
                for f, fam in enumerate(("pooled", *ip.FAM)):
                    fi = slice(None) if not f else slice(f-1, f)
                    def blocks(a):
                        return "+".join(str(x + 1) for x in a[ix])
                    out.append(dict(model=model, rule=rule, offset=offset, heldout=label,
                                    family=fam, centers=blocks(center), blocks=blocks(layer),
                                    programs=len(folds[ix]) * room.shape[-1],
                                    **{key: float(v[ix, fi].mean()) for key, v in metrics.items()}))
    return out


def markdown(rows):
    subset = {(r["model"], r["rule"], r["offset"]): r for r in rows
              if r["family"] == "pooled" and r["heldout"] == "all"}
    lines = [
        "# 事后诊断 · 换一种选层方式，结论还成立吗？", "",
        "本分析在看到主结果后追加，复用同一批预测。仅作描述，不构成独立复现。"
        "每轮以两批共 512 张表选层，在余下 256 张表评分。所有批次各留出一次。"
        "三种房间符号等权，出口固定为 0–7，合计 768 张不同的表。全部题都计入分母。", "",
        "三个规则在选层时均不使用同答案改写的结果。只考虑非末层，层号从 1 开始，并列取较早层。", "",
        "- swap 首达 50% 前一层取正对照首次达到 50% 命中率的前一个块。",
        "- swap 最大上升前一层取相邻两块中正对照命中率上升最多的一对，选较早的块。",
        "- 房间读出最高层取 Ax_room 真标签线性探针准确率最高的块。此处直接比较读出率，不减乱标签对照。", "",
        "三种移植都只换提示末位的状态，报告全词表首选为裸数字 b 的比例。b 是用接收方 Q 查供体改写后房间得到的出口。"
        "swap 只交换 P，供体的正确答案改为 b。rewrite 同时交换 P 和 Q 中的对应映射，供体的正确答案仍为 a。"
        "other 只改无关行。转移量为 rewrite 减 other，单位为百分点。"
        "读出与乱标签列均在原题同一个 x 上预测房间 P[x]，与首词元命中率分开解读。", "",
        "## 锁定各折层位后的合并结果", "",
        "层号依次对应留出批次 " + "、".join(map(str, ip.ENTROPY)) + "。每个模型独立选层。", "",
        "| 模型 | 选层规则 | 三折层号 | 读出 % | 乱标签 % | swap % | rewrite % | other % | 转移 pp |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    def row(items):
        lines.append("| " + " | ".join(items) + " |")
    for m, name in MODELS.items():
        for rule, label in RULES.items():
            r = subset[m, rule, 0]
            row([name, label, r["blocks"].replace("+", "/"),
                 *[f"{100*r[k]:.2f}" for k in ("room","shuffle","swap","rewrite","other","transfer")]])
    lines.extend([
        "", "## 锁定层及相邻层", "",
        "每格从左到右依次为前一层、选中层、后一层。相邻层在各折选中层上直接偏移一块，不重新搜索。", "",
        "| 模型 | 规则 | 房间读出 % | swap % | 转移 pp |",
        "|---|---|---:|---:|---:|",
    ])
    for m, name in MODELS.items():
        for rule, label in RULES.items():
            row([name, label, *[" → ".join(f"{100*subset[m,rule,i][key]:.2f}" for i in (-1,0,1))
                                for key in ("room","swap","transfer")]])
    lines.extend([
        "", "移植的敏感层可能偏离读出峰层。即使同一位置仍能读出房间，"
        "整向量替换的效果也可能随层位改变。由此不能确定原模型是否必需这一位置的信息，或识别唯一内部算法。", "",
        "alt_layer.csv 保留逐折、逐符号和合并结果。所有比例及其差值均使用小数，"
        "centers 为原选层，blocks 为实际评分层，offset 为相对偏移。clean 与 donor 分别表示原题和完整改写题首选 a 的比例，"
        "null 为同层空移植命中 b 的比例。", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    rows = [r for model in MODELS for r in compute(args.folder if model == "q27" else args.reference, model)]
    fc.csv_write(args.folder/"alt_layer.csv", list(rows[0]), rows)
    (args.folder/"alt_layer.md").write_text(markdown(rows), encoding="utf-8")
    print("alt_layer", len(rows), "rows")


if __name__ == "__main__":
    main()
