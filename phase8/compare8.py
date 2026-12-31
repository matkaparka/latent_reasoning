"""Compare independent cohorts for the original x-query design.

Read-only access to the older phase7/results archive when available. The compact
reference7.csv contains one value per endpoint, model and group of eight, plus
hashes of the corresponding logical and exit-recoded P,Q pairs. Include it in
standalone releases. The file contains no outcomes from the rotation module.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = {'q27': 'Qwen3.8-27B L51', 'q4': 'Qwen3-4B L24', 'l8': 'Llama-3.1-8B-Instruct L16'}
FAMILIES = ('num', 'cn', 'gr')
SIX = ('ttw', 'twt', 'wtt', 'tww', 'wtw', 'wwt')
LAYOUTS = ('PQ', 'QP', 'sPQ', 'sQP', 'FPQ', 'PQF', 'FQP', 'QPF')
CONTRASTS = ('sQP-QP', 'sPQ-PQ', 'FQP-PQF', 'QPF-FQP', 'PQF-FPQ')
ENDPOINTS = tuple((model, test) for model in MODELS for test in (LAYOUTS[:2]+CONTRASTS))
SEEDS = {7: (2750207, 2750239, 2750281), 8: (38164019, 38164061, 38164103)}
BOOT = {7: 20270107, 8: 2026123108}
NDRAWS = 10000


def read(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def key_pairs(f):
    """Hash P,Q before and after exit recoding, independent of order and query."""
    recoded = np.take_along_axis(f['book'], f['Q'], axis=1)
    def digest(q):
        a = np.c_[f['P'], q].astype('u1')
        assert a.shape == (48, 16)
        return tuple(hashlib.sha256(row.tobytes()).hexdigest() for row in a)
    return digest(f['Q']), digest(recoded)


def raw(f):
    """Recompute the six-donor and shared-rule endpoints per logical program."""
    y = f['Y_token']
    labels = f['bare'][np.stack((f['d1'], f['d2']))]
    assert y.shape == (20, 10, 19, 48) and labels.shape == (2, 48)
    cells, donors, recs = [f[k].tolist() for k in ('cells', 'donors', 'recipients')]
    def vote(layout, donor):
        a = y[cells.index(layout), :, donors.index(donor)]
        def rate(row):
            pred = a[[recs.index(d+'_'+row) for d in ('d1', 'd2')]]
            assert (pred >= 0).all()
            return (pred == labels).sum(0)
        return (rate('t') - rate('w')) * 50
    # A signed contrast of six vertices, independent of edge enumeration.
    c = {k: np.array([1,1,-2,2,-1,-1]) @
            np.stack([vote(k, d) for d in SIX]) / 8 for k in LAYOUTS[:2]}
    tie = {k: (vote(k, 'tiePlus') - vote(k, 'tieMinus')) / 2 for k in LAYOUTS}
    for test in CONTRASTS:
        a, b = test.split('-')
        c[test] = tie[a] - tie[b]
    return c


def from_archive(root, phase):
    audit = json.loads((root/'audit7.json').read_text(encoding='utf8'))
    assert audit['complete'] and audit['B'] == 48 and audit['files'] == 27
    assert audit['matched_main_fields']['primary7.csv'] == 105
    settings, = read(root/'bootstrap7.csv')
    assert tuple(map(int, settings['source_seeds'].split())) == SEEDS[phase]
    assert int(settings['seed']) == BOOT[phase] and int(settings['draws']) == NDRAWS
    assert int(settings['group']) == 8 and int(settings['programs']) == 144
    keys = {}
    rows = []
    for seed, entropy in enumerate(SEEDS[phase]):
        for model in MODELS:
            rendering = []
            for fam in FAMILIES:
                path = root/'work'/f'{model}_{seed}_{fam}_0.npz'
                assert hashlib.sha256(path.read_bytes()).hexdigest() == audit['sha256'][path.name]
                with np.load(path, allow_pickle=False) as f:
                    pair = key_pairs(f)
                    assert pair == keys.setdefault(seed, pair)
                    rendering.append(raw(f))
            for test in LAYOUTS[:2]+CONTRASTS:
                groups = np.stack([d[test] for d in rendering]).reshape(3, 6, 8).mean((0,2))
                for i, value in enumerate(groups):
                    subset = slice(i*8, (i+1)*8)
                    rows.append(dict(model=model, contrast=test, seed=entropy, group=i,
                                     mean_pp=float(value), logical=' '.join(pair[0][subset]),
                                     recoded=' '.join(pair[1][subset])))
    return rows


def summarize(rows, phase, root=None):
    data = np.full((len(ENDPOINTS), 3, 6), np.nan)
    ids = {}
    for row in rows:
        i = ENDPOINTS.index((row['model'], row['contrast']))
        s, g = SEEDS[phase].index(int(row['seed'])), int(row['group'])
        assert 0 <= g < 6 and np.isnan(data[i,s,g])
        data[i,s,g] = float(row['mean_pp'])
        for field in ('logical','recoded'):
            names = row[field].split()
            assert len(names) == 8 and names == ids.setdefault((s,g,field), names)
    assert np.isfinite(data).all()
    seen = {field: {v for (_,_,kind), names in ids.items() if kind == field for v in names}
            for field in ('logical','recoded')}
    assert all(len(items) == 144 for items in seen.values())
    # Reuse each cohort's own bootstrap seed. Group labels are arbitrary across
    # cohorts. No seed or program from phase 7 is paired with a phase 8 input.
    generator = np.random.Generator(np.random.PCG64(BOOT[phase]))
    draws = np.hstack([generator.multinomial(6, np.full(6,1/6), size=NDRAWS)
                       for _ in range(3)])
    values = data.reshape(len(ENDPOINTS), 18)
    sims = values @ draws.T / 18
    if root is not None:
        expected = read(root/'primary7.csv')
        assert len(expected) == len(ENDPOINTS)
        for item in expected:
            key = item['model'], item['contrast']
            i = ENDPOINTS.index(key)
            k = 6 if key[1] in LAYOUTS[:2] else 15
            lo,hi = np.quantile(sims[i], [.025/k, 1-.025/k])
            checks = np.array([float(item[t]) for t in ('mean','lo_bonf','hi_bonf')])
            assert np.allclose(checks, [values[i].mean(), lo, hi], rtol=0, atol=1e-8), key
    return seen, values.mean(1), sims


def comparisons(old, new):
    rows = []
    for field in ('logical','recoded'):
        assert old[0][field].isdisjoint(new[0][field]), 'cross-cohort P,Q overlap'
    for i, (model, contrast) in enumerate(ENDPOINTS):
        six = contrast in LAYOUTS[:2]
        k = 6 if six else 15
        a, b = old[1][i], new[1][i]
        left, right = old[2][i], new[2][i]
        lo1, hi1 = np.quantile(left, [.025/k, 1-.025/k])
        lo2, hi2 = np.quantile(right, [.025/k, 1-.025/k])
        lo, hi = np.quantile(right-left, [.025,.975])
        rows.append(dict(model=model, measure='C_pp' if six else 'X_pp',
                         contrast=contrast, comparisons=k, programs_per_cohort=144,
                         old_pp=a, old_lo_bonf=lo1, old_hi_bonf=hi1,
                         new_pp=b, new_lo_bonf=lo2, new_hi_bonf=hi2,
                         delta_pp=b-a, delta_lo_pointwise=lo, delta_hi_pointwise=hi))
    return rows


def format_ci(r, field):
    adj = 'pointwise' if field == 'delta' else 'bonf'
    v = [r[field+'_pp'], r[field+'_lo_'+adj], r[field+'_hi_'+adj]]
    return '{:.2f} [{:.2f}, {:.2f}]'.format(*v)


def report(root, rows, out):
    six = {(r['model'],r['cell'],r['family'],r['edit']): r for r in read(root/'six7.csv')
           if r['sample']=='all'}
    c = [r for r in rows if r['measure']=='C_pp']
    npos = sum(r['new_lo_bonf'] > 0 for r in c)
    nq = sum(float(six[m,'QP','pooled','novel']['C_pp']) >
             float(six[m,'PQ','pooled','novel']['C_pp']) for m in MODELS)
    lines = ['# 固定查询 x 的独立复现', '',
             f'三模型、两种表序共六项比较中，新样本有 {npos} 项的 C 校正区间完全高于零。'
             f'有 {nq} 个模型在出口表先给时的 C 点估计大于包裹表先给时。'
             '这里考察固定查询 x 时的选择性，查询轮换另作分析。', '',
             '两轮各有 144 个逻辑程序，均用数字、中文数字和希腊字母各呈现一次。'
             '两轮的逻辑表对和出口重编码后的表对分别去重，均无跨轮重复。'
             '干预层沿用原设置。主分析纳入全部程序，每个模型每轮都有 432 个题面。', '',
             'P 将包裹映射到房间，Q 将房间映射到出口。QP 代表先给出口表。'
             '选取 Q 表中未出现的两个数字，逐个用于改写接收端 Q，在与供体指定房间相符和相反的行上比较新数字的输出率。'
             '单独改变 x、m、z 各得到两条边，对每对边取平均得到 D。'
             'C = Dx − (Dm + Dz) / 2。下表均为百分点，正值表示干预后对 x 的选择性更强，不能直接解释为答题准确率。', '',
             '## 六供体主结果', '',
             '| 模型与层 | 表序 | 前轮 C | 本轮 C | 本轮减前轮 |',
             '|:--|:--|--:|--:|--:|']
    def line(row):
        return '| '+' | '.join([MODELS[row['model']], row['contrast'],
                                 *(format_ci(row,k) for k in ('old','new','delta'))])+' |'
    lines.extend(map(line,c))
    lines += ['', '各轮分别按种子分层，重抽每个种子下 6 个连续的八题组。'
              '同一组中的符号、供体、模型和各项编辑保持配对。两轮使用独立的随机数流各抽 10,000 次。'
              '单轮区间分别按六项 C 和十五项表序对照作 Bonferroni 校正，族置信水平为 95%。'
              '跨轮差值区间为探索性的逐项 95% 区间，包含零不能证实两轮等效。'
              '每轮仅有 18 个抽样组，校正后的尾部分位数存在抽样误差。', '',
              '## 本轮分解与敏感性分析', '',
              '下表的 Dx、Dm、Dz 和三种符号的 C 均使用未出现的替换数字。最后一列使用 Q 中已有的另一数字，合并三种符号。',
              '', '| 模型与层 | 表序 | Dx | Dm | Dz | 数字 C | 中文 C | 希腊字母 C | 重复数字 C |',
              '|:--|:--|--:|--:|--:|--:|--:|--:|--:|']
    for r in c:
        model,cell = r['model'],r['contrast']
        main = six[model,cell,'pooled','novel']
        assert np.isclose(float(main['C_pp']),r['new_pp'])
        vals = [main[k+'_pp'] for k in ('Dx','Dm','Dz')]
        vals += [six[model,cell,k,'novel']['C_pp'] for k in FAMILIES]
        vals += [six[model,cell,'pooled','duplicate']['C_pp']]
        lines.append('| '+' | '.join([MODELS[model],cell,*(f'{float(v):.2f}' for v in vals)])+' |')
    lines += ['', '## 共享规则供体的表序对照', '',
              '沿用上一轮的双供体，X 表示匹配行与相反行的新数字输出率之差。'
              's 表示仅重排接收端 Q 的行序。F 为与 P 等长的填充段。'
              'FQP 与 PQF 匹配了 Q 和问题的位置，P 的位置及可见上下文仍然同时改变。', '',
              '| 模型与层 | 布局差 | 前轮 X 差 | 本轮 X 差 | 本轮减前轮 |', '|:--|:--|--:|--:|--:|']
    lines.extend(line(r) for r in rows if r['measure']=='X_pp')
    lines += ['', '[跨轮比较](replication.csv) · [新样本全部主比较](primary7.csv) · '
              '[逐供体与编辑](cells7.csv) · [六供体分解](six7.csv) · [分组抽样设置](bootstrap7.csv) · '
              '[独立计数与校验](audit7.json)', '']
    (out/'replication.md').write_text('\n'.join(lines), encoding='utf8', newline='\n')


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE/'results')
    p.add_argument('--prior', type=Path, default=HERE.parent/'phase7'/'results')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    out = (args.out or root).resolve()
    prior = args.prior.resolve()
    assert out != prior and root != prior
    out.mkdir(parents=True, exist_ok=True)
    data = from_archive(root, 8)
    current = summarize(data, 8, root)
    if (prior/'work').is_dir():
        refs = from_archive(prior, 7)
        old = summarize(refs, 7, prior)
    else:
        refs = read(root/'reference7.csv')
        old = summarize(refs, 7)
    rows = comparisons(old, current)
    write(out/'reference7.csv',refs)
    write(out/'replication.csv',rows)
    report(root, rows, out)
    print('Verified 144 + 144 disjoint logical and recoded P,Q pairs. Compared 21 endpoints.')
    for r in rows:
        if r['measure']=='C_pp':
            print(r['model'], r['contrast'], format_ci(r,'new'), 'change', format_ci(r,'delta'))


if __name__ == '__main__':
    main()
