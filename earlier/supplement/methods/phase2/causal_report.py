"""Offline last-token transplant and probe diagnostics. Partial shards supported."""
import json
from pathlib import Path
import base_report as base
from base_report import (ALL, B, DEPTH, MODELS, NAMES, ROOT, RULES, DEFAULT_DRAWS, bootstrap,
                         cli, decode, fmt, interval, labels, require, save_csv)
import inputs_phase as ip
import probe_phase as pp
import numpy as np

EXPECTED_PROBE = len(MODELS)*len(ip.SEEDS)
EXPECTED_CAUSAL = EXPECTED_PROBE*len(ip.FAM)
CONTRAST = ('swap', 'rewrite', 'edit', 'other', 'CU_a', 'CU_c')
READS = ('A_room', 'A_exit', 'Ax_room', 'Ax_exit', 'CU_room', 'CU_exit')
MATCH = {'swap': 'Ax_exit', 'rewrite': 'Ax_room', 'edit': 'Ax_exit', 'CU_a': 'CU_exit'}
FIELDS = ('null_target', 'patched_target', 'gain', 'other_target', 'vs_other',
          'null_literal', 'patched_literal', 'clean_recipient', 'clean_donor', 'clean_both',
          'null_literal_and_patch_target', 'token_change', 'null_token_drift', 'null_score_mae',
          'token_matches_donor', 'clean_target', 'donor_target')
PROBE_FIELDS = ('read', 'shuffle', 'gain', 'joint_read', 'joint_shuffle')


def causal_shard(path, seed):
    """[rule, contrast, layer, metric, program]. Source keys verified by name."""
    a = ip.data(seed, 8, 'test')
    x, j, u, new = labels(a)
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    require(str(z['dataset']) == ip.fingerprint(a), path)
    require(z['bare'].shape == z['space'].shape == (8,), path)
    expected = dict(A=['A', 'swap', 'rewrite', 'edit', 'other'], C=['C', 'U'])
    items, depth = [], z['A_patch_token'].shape[0]
    require(depth == DEPTH, f'{path}: expected {DEPTH} blocks')
    for recipient, keys in expected.items():
        names = z[recipient+'_keys'].tolist()
        require(set(names) == set(keys) and len(names) == len(keys), path)
        order = [names.index(k) for k in keys]
        t = z[recipient+'_patch_token'][:, order]
        s = z[recipient+'_patch_score'][:, order]
        bt = z[recipient+'_base_token'][order]
        bs = z[recipient+'_base_score'][order]
        require(t.shape == (depth, len(keys), B) and bt.shape == t.shape[1:], path)
        y = decode(t, s, z['bare'], z['space'])      # rule, layer, condition, B
        orig = decode(bt, bs, z['bare'], z['space'])
        literal = x if recipient == 'A' else u
        null = y[:, :, 0]
        null_token = t[:, 0] != bt[0]
        null_mae = np.abs(s[:, 0, :, :8] - bs[0, :, :8]).mean(axis=-1)
        clean_recipient = orig[:, None, 0] == literal
        specs = ([('swap', j, j), ('rewrite', j, x), ('edit', new, new), ('other', j, x)]
                 if recipient == 'A' else [('U', x, x), ('U', u, x)])
        for name, goal, donor_literal in specs:
            i = keys.index(name)
            patch = y[:, :, i]
            n, p = null == goal, patch == goal
            other = y[:, :, keys.index('other')] == goal if recipient == 'A' else n
            clean_donor = orig[:, None, i] == donor_literal
            vals = [n, p, p.astype('i1')-n, other, p.astype('i1')-other, null == literal,
                    patch == literal, clean_recipient, clean_donor, clean_recipient & clean_donor,
                    (null == literal) & p, t[:, i] != t[:, 0], null_token, null_mae,
                    t[:, i] == bt[i], orig[:, None, 0] == goal, orig[:, None, i] == goal]
            require(len(vals) == len(FIELDS), path)
            items.append(np.stack(np.broadcast_arrays(*vals), axis=2).astype('f4'))
    return np.stack(items, axis=1)


def probe_shard(path, seed, model):
    """Return [probe, layer, metric, program], averaged within programs."""
    a = ip.data(seed, 8)
    y = pp.targets(a)
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    meta = json.loads(str(z['meta']))
    require(meta['model'] == model and meta['seed'] == seed and meta['data'] == ip.fingerprint(a), path)
    require(np.array_equal(z['family'], ip.FAM) and np.array_equal(z['shuffled'], pp.shuffled(seed)), path)
    require(z['kind'].tolist() == ['true', 'shuffle'] and z['target'].tolist() == ['room', 'exit'], path)
    depth = len(z['blocks'])
    require(depth == DEPTH, f'{path}: expected {DEPTH} blocks')
    require(np.array_equal(z['blocks'], np.arange(1, depth+1)), path)
    outcomes = []
    for task, k in [('A', 8), ('CU', 2)]:
        truth = y[task][:, pp.FIT:]
        require(np.array_equal(z[task+'_truth'], truth), path)
        pred = z[task+'_pred']
        require(pred.shape == (depth, 2, 2, len(ip.FAM), B, k), path)
        good = pred == truth[None, None, :, None]
        require(np.array_equal(good.mean((3, 4, 5)), z[task+'_acc']), path)
        sets = [good]
        if task == 'A':
            idx = a['x'][pp.FIT:, None]
            sets.append(np.take_along_axis(good, idx[None, None, None, None], -1))
        for sub in sets:
            avg = sub.mean((3, 5), dtype='f4')  # layer, training labels, target, B
            joint = sub.all(-1).mean(3, dtype='f4')
            for i in range(2):
                v, c = avg[:, 0, i], avg[:, 1, i]
                outcomes.append(np.stack([v, c, v-c, joint[:, 0, i], joint[:, 1, i]], axis=1))
    return np.stack(outcomes)


def strata(records):
    """Pool only identical symbol sets. Prefer complete triplets when possible."""
    if not records:
        return
    for seed in sorted(records):
        fam, values = records[seed]
        yield seed, [seed], fam, values[None]
    best = max((fam for fam, _ in records.values()),
               key=lambda f: (len(f), sum(g == f for g, _ in records.values())))
    seeds = sorted(s for s, (fam, _) in records.items() if fam == best)
    yield ALL, seeds, best, np.stack([records[s][1] for s in seeds])


def common(model, seed, seeds, families, depth):
    return dict(model=model, seed=seed, seeds='+'.join(map(str, seeds)), programs=len(seeds)*B,
                families='+'.join(families), depth=depth)


def causal_rows(model, records, draws):
    rows = []
    for seed, seeds, fam, a in strata(records):
        depth = a.shape[3]
        meta = common(model, seed, seeds, fam, depth)
        avg = a.mean(axis=(0, -1), dtype='f8')
        _, low, high = bootstrap(a[..., [2, 4], :], seeds, draws)
        for i, rule in enumerate(RULES):
            for j, tag in enumerate(CONTRAST):
                ctrl = tag in ('swap', 'rewrite', 'edit')
                bare_clean = [avg[0, j, 0, k] for k in (7, 8)]
                for l in range(depth):
                    values = dict(zip(FIELDS, avg[i, j, l]))
                    if not ctrl:
                        values.update(other_target=None, vs_other=None)
                    rows.append(dict(**meta, rule=rule, arm=tag, layer=l+1, relative=(l+1)/depth,
                                     final=int(l+1 == depth), clean_bare_ok=int(min(bare_clean) >= .5),
                                     **values, lo=low[i, j, l, 0], hi=high[i, j, l, 0],
                                     ctrl_lo=low[i, j, l, 1] if ctrl else None,
                                     ctrl_hi=high[i, j, l, 1] if ctrl else None))
    return rows


def probe_rows(model, records, draws):
    rows = []
    for seed, seeds, fam, a in strata(records):
        depth = a.shape[2]
        meta = common(model, seed, seeds, fam, depth)
        avg = a.mean(axis=(0, -1), dtype='f8')
        _, low, high = bootstrap(a[..., 2, :], seeds, draws)
        for j, read in enumerate(READS):
            for l in range(depth):
                rows.append(dict(**meta, readout=read, layer=l+1, final=int(l+1 == depth),
                                 relative=(l+1)/depth, **dict(zip(PROBE_FIELDS, avg[j, l])),
                                 lo=low[j, l], hi=high[j, l]))
    return rows


def onset(items, control=False):
    """Descriptive diagnostic: two consecutive nonterminal blocks."""
    prior = None
    for d in items:
        ok = not d['final'] and d['gain'] >= .05 and d['lo'] > 0
        if control:
            ok = ok and d.get('vs_other') is not None and d['vs_other'] >= .05 and d['ctrl_lo'] > 0
        if prior is not None and ok and prior + 1 == d['layer']:
            return prior
        prior = d['layer'] if ok else None
    return None


def group(rows, keys):
    result = {}
    for d in rows:
        result.setdefault(tuple(d[k] for k in keys), []).append(d)
    return result


def diagnostics(rows, probe):
    read = group(probe, ('model', 'seed', 'readout'))
    summary = []
    for (m, s, rule, arm), items in group(rows, ('model', 'seed', 'rule', 'arm')).items():
        if arm not in MATCH:
            continue
        d = items[0]
        p = read.get((m, s, MATCH[arm]), [])
        matched = bool(p and all(p[0][k] == d[k] for k in ('seeds', 'depth', 'families')))
        first_read = onset(p) if matched else None
        transfer = onset(items)
        controlled = onset(items, True) if arm != 'CU_a' else None
        ok = d['clean_bare_ok'] and rule == 'bare'
        gap = transfer-first_read if ok and matched and None not in (transfer, first_read) else None
        summary.append(dict(model=m, seed=s, seeds=d['seeds'], families=d['families'], rule=rule,
                            depth=d['depth'], arm=arm, clean_bare_ok=d['clean_bare_ok'],
                            readout=MATCH[arm], same_coverage=int(matched), readable=first_read,
                            transfer=transfer, transfer_vs_other=controlled, layer_gap=gap))
    return summary


def layer(x):
    return '—' if x is None else str(x)


def render(rows, probe, diag, missing, no_probe, draws):
    p = ['# 末位状态移植与线性读出', '',
         f'已读 {EXPECTED_CAUSAL-len(missing)}/{EXPECTED_CAUSAL} 个移植分片和 {EXPECTED_PROBE-len(no_probe)}/{EXPECTED_PROBE} 个探针分片。'
         '所有比较使用 8 格、出口 0–7。每批留出 256 张原表。层号从 1 起。', '',
         '## 如何识别候选', '',
         '原始表 x、j、u 三个包裹的出口分别记作 a、b、c。先独立计算供体和受体，'
         '仅替换某块输出中提示末位的向量，再由受体继续计算。空操作 null 重放同一层、'
         '同一受体且不替换向量。下文增量均为移植命中率减同层 null 命中率。', '',
         '| 条件 | 受体与供体 | 衡量的目标 |', '|---|---|---|',
         '| swap | A 收到交换 x、j 两个房间后的末位 | b，供体明文出口 |',
         '| rewrite | 交换 P 中 x、j，并交换 Q 中两个相应映射，完整供体仍答 a | '
         'b，按受体 Q 查供体所问房间 |',
         '| edit | 只改 Q 中 x 对应房间的出口 | (a+1) mod 8，新的明文出口 |',
         '| other | 只把无关行 u 的房间改为 j 的房间，仍问 x | 观察是否也偏向 b |',
         '| CU_a | C 收到 U 末位，两边同问 u | a，U 的明文也是 C 的缺失出口 |',
         '| CU_c | 同一次 U → C 移植 | c，C 的明文也是 U 的缺失出口 |', '',
         'C、U 两种解释对同一候选有重叠。向 a 转移不能单独识别寻找缺失的机制。'
         'rewrite 的 b 不同于完整供体或受体的正确答案，较能区分房间信息与最终答案。'
         '对 swap、rewrite、edit 还比较同一目标下移植 other 的结果。', '',
         '## 原始行为与末层之前的最大转移', '',
         '每一行的峰值在留出集上描述性选出。报告同一层 null、移植后的首选、'
         '两者差值和相对 other 的差值。首选指全词表首个裸数字。完整受体、'
         '完整供体按各自的明文计分，均未经移植。', '',
         '| 模型 | 批次 | 符号 | 臂 | 受体 | 供体 | 峰层 | null | 移植 | 增量 pp [95% 区间] | 较 other pp |',
         '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    groups = group([d for d in rows if d['seed'] == ALL and d['rule'] == 'bare'],
                   ('model', 'arm'))
    for (m, arm), series in groups.items():
        choices = [d for d in series if not d['final']]
        if not choices:
            continue
        d = max(choices, key=lambda d: d['gain'])
        label = NAMES[m] + ('（弱）' if not d['clean_bare_ok'] else '')
        ctrl = '—' if d['vs_other'] is None else f"{100*d['vs_other']:.1f}"
        p.append('| '+' | '.join([label, d['seeds'], d['families'], arm, fmt(d['clean_recipient']),
                                   fmt(d['clean_donor']), str(d['layer']), fmt(d['null_target']),
                                   fmt(d['patched_target']), interval(d['gain'], d['lo'], d['hi']),
                                   ctrl])+' |')
    p.extend(['', '## 最早稳定读出与转移的描述性对照', '',
              '两项均要求连续两层达到阈值，取第一层，去掉末层。读出要求真标签探针比按程序打乱'
              '标签的探针高至少 5 个百分点，转移要求比同层 null 高至少 5 个百分点，'
              '且对应差值的点态 95% 区间下界大于零。对照列进一步要求相同两层相对 other'
              ' 也达到这一标准。这些是探索性描述规则。', '',
              'A 探针用前 128 个程序的全部八问拟合。Ax 表示在留出程序中只取与移植'
              '同一个 x。CU 探针拟合及测试均取同问 u 的 C、U，预测缺失房间或缺失出口。'
              '此处 CU 的层差仅并列观测两种指标，不能解释为缺失信息被调用的时延。', '',
              '受体或供体任一明文首选低于 50% 标为弱基线，不解释为可用层。'
              '仅当探针和移植的符号、种子、深度一致时计算层差。破折号表示无连续命中、'
              '数据不全、弱基线或没有对应对照。', '',
              '| 模型 | 批次 | 臂 | 探针 | 读出层 | 转移层 | 加 other 对照 | 转移−读出 | 基线 |',
              '|---|---|---|---|---:|---:|---:|---:|---|'])
    for z in diag:
        if z['seed'] == ALL and z['rule'] == 'bare':
            p.append('| '+' | '.join([NAMES[z['model']], z['seeds'], z['arm'], z['readout'],
                                      layer(z['readable']), layer(z['transfer']),
                                      layer(z['transfer_vs_other']), layer(z['layer_gap']),
                                      '达标' if z['clean_bare_ok'] else '弱'])+' |')
    p.extend(['', '## 逐层线性探针', '',
              '每个任务以完整程序为单位在三种符号中取均值。下表峰值不含末层，'
              '按真标签相对乱标签的增量选择。探针用外部监督拟合，能线性读出并不保证原模型会使用。', '',
              '| 模型 | 批次 | 探针 | 最早层 | 峰层 | 真标签 | 乱标签 | 增量 pp [95% 区间] |',
              '|---|---|---|---:|---:|---:|---:|---:|'])
    for (m, read), series in group([d for d in probe if d['seed'] == ALL], ('model', 'readout')).items():
        choices = [d for d in series if not d['final']]
        if not choices:
            continue
        d = max(choices, key=lambda z: z['gain'])
        p.append('| '+' | '.join([NAMES[m], d['seeds'], read, layer(onset(series)), str(d['layer']),
                                  fmt(d['read']), fmt(d['shuffle']), interval(d['gain'], d['lo'],
                                                                            d['hi'])])+' |')
    p.extend(['', '## 交叉选层与选择偏差', '',
              '另用 fold_check.py 复核 rewrite 减 other 的首词元差。每次独立留出一整个种子，'
              '仅用另两种子选非末层。详见 fold_check.md。', '',
              '## 末层强制移植与重放检查', '',
              '最后一块后只剩归一化和输出头，替换末位会直接移交供体的读出。'
              '这里另列原始首词元与供体一致率作为实现检查。空重放漂移比较各层 null 与'
              '未经重放的同一受体。这里按臂给出逐层最大平均漂移。', '',
              '| 模型 | 臂 | 末层 | 供体词元一致 | 末层目标 | 最大空重放词元变化 | 最大裸 logit MAE |',
              '|---|---|---:|---:|---:|---:|---:|'])
    for (m, arm), series in groups.items():
        if arm == 'CU_c':
            continue
        d = series[-1]
        p.append('| '+' | '.join([NAMES[m], arm, str(d['layer']), fmt(d['token_matches_donor']),
                                  fmt(d['patched_target']), fmt(max(v['null_token_drift'] for v in series)),
                                  f"{max(v['null_score_mae'] for v in series):.4f}"])+' |')
    p.extend(['', '## 统计与覆盖', '',
              f'各种子内部重抽整张原始程序 {draws:,} 次，同一程序下符号、目标、'
              '干预及其对照保持配对，给出百分位区间。区间条件于现有种子与冻结权重，'
              '没有做多层搜索或多个比较的校正。峰值选择及读出、转移起点均不能据此宣称显著。'
              '读不出也可能受限于拟合数据、线性模型或特定位置。', '',
              '分批结果保留已到达符号。跨批时优先合并三种符号齐全的批次。'
              '没有齐全批次时仅合并具有相同最多符号组合的批次。'
              'causal_report.csv 含每一层、每种评分规则及各批结果，'
              'probe_report.csv 含探针与乱标签结果，causal_onsets.csv 记录起点及覆盖情况。'
              'bare 与 space 为全词表首选的裸字符与兼容写法，rank 与 rank_space 为'
              '候选严格第一与合并拼写后的严格第一，两种排名均不代表实际首选。', ''])
    if missing:
        p.extend(['未到达的移植分片为 '+ '、'.join(missing)+'。', ''])
    if no_probe:
        p.extend(['未到达的探针分片为 '+ '、'.join(no_probe)+'。', ''])
    return '\n'.join(p)


def report(folder=ROOT/'results', out=ROOT, draws=DEFAULT_DRAWS):
    folder, out = Path(folder), Path(out)
    if folder.name == 'causal':
        folder = folder.parent
    rows, probe, missing, no_probe = [], [], [], []
    for m in MODELS:
        causal, probes = {}, {}
        for s in ip.SEEDS:
            fam, total = [], None
            for f in ip.FAM:
                path = folder/'causal'/f'{m}_{s}_{f}.npz'
                if not path.is_file():
                    missing.append(path.stem)
                    continue
                values = causal_shard(path, s)
                if total is None:
                    total = values
                else:
                    require(total.shape == values.shape, path)
                    total += values
                fam.append(f)
            if fam:
                causal[s] = tuple(fam), total/len(fam)
            probe_name = f'probe_{m}_{s}.npz'
            candidates = [d/probe_name for d in (folder/'probe_run', folder/'probe', folder)
                          if (d/probe_name).is_file()]
            if not candidates:
                no_probe.append(probe_name)
            else:
                require(len({pp.sha(p) for p in candidates}) == 1, 'conflicting '+probe_name)
                probes[s] = ip.FAM, probe_shard(candidates[0], s, m)
        rows.extend(causal_rows(m, causal, draws))
        probe.extend(probe_rows(m, probes, draws))
    diag = diagnostics(rows, probe)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out/'causal_report.csv', rows)
    save_csv(out/'probe_report.csv', probe)
    save_csv(out/'causal_onsets.csv', diag)
    text = render(rows, probe, diag, missing, no_probe, draws)
    (out/'causal_report.md').write_text(text, encoding='utf-8')
    print('causal', EXPECTED_CAUSAL-len(missing), f'of {EXPECTED_CAUSAL} shards, probes', EXPECTED_PROBE-len(no_probe), f'of {EXPECTED_PROBE}')
    return rows, probe, diag


if __name__ == '__main__':
    args = cli()
    report(args.folder, args.out, args.draws)
