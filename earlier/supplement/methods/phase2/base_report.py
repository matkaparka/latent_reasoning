"""Offline scoring of phase 2 Qwen3.8-27B baseline shards. No model imports."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
import inputs_phase as ip

MODELS = ('q27',)
DEPTH = 64
EXPECTED = len(MODELS)*len(ip.NS)*len(ip.SEEDS)
NAMES = dict(q27='Qwen3.8-27B')
RULES = ('bare', 'rank', 'space', 'rank_space')
DEFAULT_DRAWS = 4000
B = 256
ROOT = Path(__file__).resolve().parent
ALL = 'all'


def require(value, msg):
    if not value:
        raise ValueError(str(msg))


def save_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument('folder', nargs='?', type=Path, default=ROOT/'results')
    p.add_argument('--out', type=Path, default=ROOT)
    p.add_argument('--draws', type=int, default=DEFAULT_DRAWS)
    p.add_argument('--partial', action='store_true', help='Score available shards (also the default)')
    return p.parse_args()


@lru_cache(maxsize=6)
def weights(seed, draws):
    require(draws > 0, draws)
    g = np.random.default_rng([1874611, int(seed)])
    return g.multinomial(B, np.full(B, 1/B), size=draws).astype('f4') / B


def bootstrap(x, seeds, draws=DEFAULT_DRAWS):
    """Input [seed, ..., program]. Resample entire programs within each seed."""
    x = np.asarray(x)
    require((x.shape[0], x.shape[-1]) == (len(seeds), B), x.shape)
    v = np.ascontiguousarray(x.reshape(len(seeds), -1, B), dtype='f4')
    tails = []
    for i in range(0, v.shape[1], 384):
        means = sum(weights(s, draws) @ v[j, i:i+384].T
                    for j, s in enumerate(seeds)) / len(seeds)
        tails.append(np.quantile(means, [.025, .975], axis=0))
    ci = np.concatenate(tails, axis=1).reshape(2, *x.shape[1:-1])
    return x.mean(axis=(0, -1), dtype='f8'), ci[0], ci[1]


def fmt(x):
    return '—' if x is None else f'{100*x:.1f}%'


def interval(x, lo, hi):
    return f'{100*x:.1f} [{100*lo:.1f}, {100*hi:.1f}]'


def labels(a):
    f = np.take_along_axis(a['Q'], a['P'], 1)
    x, j, u = (f[np.arange(len(f)), a[k]] for k in ('x', 'j', 'u'))
    return x, j, u, (x+1) % f.shape[1]


def decode(tok, score, bare, space):
    """Return four separate predictions. Ties and illegal first tokens are -1."""
    n = len(bare)
    require(space.shape == bare.shape and score.shape == tok.shape + (2*n,), 'shape')
    require(np.all(tok >= 0) and np.all(bare >= 0), 'token ID')
    vocab = np.r_[bare, space[space >= 0]]
    require(len(set(vocab.tolist())) == len(vocab), 'duplicate token ID')
    raw = score[..., :n].astype('f4', copy=False)
    sp = score[..., n:].astype('f4', copy=False)
    require(np.isfinite(raw).all() and np.isfinite(sp[..., space >= 0]).all(), 'non-finite score')
    require(np.isneginf(sp[..., space < 0]).all(), 'missing space token mask')

    def unique(h):
        return np.where(h.sum(-1) == 1, h.argmax(-1), -1)

    def strict(v):
        return unique(v == v.max(axis=-1, keepdims=True))

    hit = tok[..., None] == bare
    return np.stack([unique(hit), strict(raw), unique(hit | (tok[..., None] == space)),
                     strict(np.logaddexp(raw, sp))]).astype('i1')


def metrics(y, a):
    x, j, u, new = labels(a)
    z = dict(A=y['A'] == x, C_literal=y['C'] == j, C_absent=y['C'] == x,
             M=y['M'] == x, one=y['one'] == x, missing=y['missing'] == x,
             missingU=y['missingU'] == u, swap=y['swap'] == j, other=y['other'] == x,
             edit=y['edit'] == new, N=y['N'] == j, W=y['W'] == j,
             U_literal=y['U'] == x, U_absent=y['U'] == u, A_legal=y['A'] >= 0)
    z.update(missing_both=z['missing'] & z['missingU'], A_swap=z['A'] & z['swap'],
             A_edit=z['A'] & z['edit'], M_N_W=z['M'] & z['N'] & z['W'],
             A_minus_one=z['A'].astype('i1')-z['one'],
             C_minus_A=z['C_literal'].astype('i1')-z['A'])
    return z


def read_shard(path, seed, n):
    a = ip.data(seed, n, 'test')
    books = []
    with np.load(path, allow_pickle=False) as z:
        require(str(z['dataset']) == ip.fingerprint(a), f'{path}: input hash')
        require(set(z['arms'].tolist()) == set(ip.ARMS), f'{path}: arms')
        for b in range(3):
            bare, space = z[f'{b}_bare'], z[f'{b}_space']
            require(bare.shape == (n,), path)
            families = []
            for fam in ip.FAM:
                y = {}
                for arm in ip.ARMS:
                    key = f'{b}_{fam}_{arm}'
                    y[arm] = decode(z[key+'_token'], z[key+'_score'], bare, space)
                    require(y[arm].shape == (4, B), (path, key))
                fields = metrics(y, a)
                families.append(np.stack(list(fields.values()), axis=1))
            books.append(np.stack(families))
    return list(fields), np.asarray(books, dtype='f4')   # book, family, rule, metric, B


def aggregate(x):
    # x [seed, book, family, rule, metric, program]
    x = np.concatenate((x, x.mean(1, keepdims=True)), axis=1)
    return np.concatenate((x, x.mean(2, keepdims=True)), axis=2)


def summarize(model, n, data, fields, draws):
    rows, cis = [], []
    seeds = sorted(data)
    a = aggregate(np.stack([data[s] for s in seeds]))
    for seed in [*seeds, ALL]:
        cut = seeds if seed == ALL else [seed]
        sub = a if seed == ALL else a[[seeds.index(seed)]]
        avg = sub.mean(axis=(0, -1), dtype='f8')
        # All family strata are provided as means. Bootstrap pooled families
        # after averaging the triplet within program, never as separate units.
        val, lo, hi = bootstrap(sub[:, :, -1], cut, draws)
        for b, book in enumerate((0, 1, 2, ALL)):
            for r, rule in enumerate(RULES):
                meta = dict(model=model, n=n, seed=seed, seeds='+'.join(map(str, cut)),
                            programs=B*len(cut), book=book, rule=rule)
                for i, fam in enumerate((*ip.FAM, ALL)):
                    rows.append(dict(**meta, fam=fam, **dict(zip(fields, avg[b, i, r]))))
                for i, field in enumerate(fields):
                    cis.append(dict(**meta, fam=ALL, metric=field, rate=val[b, r, i],
                                    lo=lo[b, r, i], hi=hi[b, r, i]))
    return rows, cis


def render(rows, cis, missing, draws):
    out = ['# 冻结模型的查表基线', '',
           f'已读 {EXPECTED-len(missing)}/{EXPECTED} 个分片。每个分片有 256 份留出程序。'
           '汇总只覆盖已到达的种子，批次数不足时不能视为三批结果。', '',
           '## 主码本和规模', '',
           '三种房间符号等权。A 为两步查表，one 直接给出正确房间。C 问 x，'
           '明文与全表缺失相冲突。M 遮住所问行。显式双中要求在 C、U 上分别'
           '按指令找到没有包裹的房间并选对出口。每题只取一个首词元。'
           '表中“弱”统一按同一规模 A 的裸首选低于 50% 标注，属于描述性标记。', '']
    ci_map = {(d['model'], d['n'], d['metric'], d['rule']): d for d in cis
              if d['seed'] == ALL and d['book'] == 0}
    for rule, label in [('bare', '全词表首选，裸字符'), ('rank', '合法候选严格第一，裸字符'),
                        ('space', '全词表首选，允许一个前导空格')]:
        out.extend([f'### {label}', '',
                    '| 模型 | n | 批次 | A % [95% 区间] | one | C 明文 | C 缺失 | M | 显式双中 | 交换双中 | 编辑双中 |',
                    '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for d in rows:
            if (d['seed'], d['book'], d['fam'], d['rule']) != (ALL, 0, ALL, rule):
                continue
            ci = ci_map[d['model'], d['n'], 'A', rule]
            weak = ci_map[d['model'], d['n'], 'A', 'bare']['rate'] < .5
            out.append('| '+' | '.join([NAMES[d['model']] + ('（弱）' if weak else ''), str(d['n']), d['seeds'],
                                        interval(d['A'], ci['lo'], ci['hi'])] +
                                       [fmt(d[k]) for k in ('one', 'C_literal', 'C_absent', 'M',
                                                            'missing_both', 'A_swap', 'A_edit')])+' |')
        out.append('')
    out.extend(['## 八格的符号与码本', '',
                '这里按房间符号和出口编码分别列出 A。每列采用同一组程序，不增加样本量。', '',
                '| 模型 | 种子 | 出口 | 房间 | 裸首选 | 兼容首选 | 裸排名 | 合并排名 | 裸首选在表内 |',
                '|---|---|---|---|---:|---:|---:|---:|---:|'])
    grid = {}
    for d in rows:
        if d['n'] == 8 and d['seed'] == ALL and d['book'] != ALL:
            key = (d['model'], d['seeds'], d['book'], d['fam'])
            grid.setdefault(key, {})[d['rule']] = d
    for (m, s, b, f), rules in grid.items():
        out.append('| '+' | '.join([NAMES[m], s, ip.BOOKS[b][:8], str(f)] +
                                   [fmt(rules[r]['A']) for r in ('bare', 'space', 'rank', 'rank_space')] +
                                   [fmt(rules['bare']['A_legal'])])+' |')
    out.extend(['', '## 解读范围', '',
                '交换双中要求 A 与 swap 均正确，编辑双中要求 A 与 edit 均正确。'
                '这里的 C 默认问 x，U 问 u，两者不能组成同问 u 的转移检验。'
                '同问 u 的因果比较另见 causal_report.md。候选排序平分计错，'
                '全词表首选落在集合外也计错。候选排序不等于实际首选。', '',
                '主码本在 n≤8 使用从 0 开始的数字。n=12、16 使用数字和字母混合编码。'
                '小规模会重复逻辑函数。模型、分词、提示长度和规模均可能影响结果。', '',
                f'区间为 {draws:,} 次种子内整程序重抽的百分位区间，固定已有种子，'
                '不反映预训练权重和种子总体的不确定性。'
                'base_report.csv 含每批、每种房间符号、各出口和合并结果。'
                'base_intervals.csv 含三种符号等权后的逐指标区间，含配对差值。', ''])
    if missing:
        out.extend(['未到达的分片为 '+ '、'.join(missing)+'。', ''])
    return '\n'.join(out)


def report(folder=ROOT/'results', out=ROOT, draws=DEFAULT_DRAWS):
    folder, out = Path(folder), Path(out)
    source = folder if folder.name == 'base' else folder/'base'
    rows, cis, missing = [], [], []
    for model in MODELS:
        for n in ip.NS:
            data = {}
            for s in ip.SEEDS:
                file = source/f'{model}_{s}_{n}.npz'
                if not file.exists():
                    missing.append(file.stem)
                    continue
                names, data[s] = read_shard(file, s, n)
            if data:
                items, limits = summarize(model, n, data, names, draws)
                rows.extend(items)
                cis.extend(limits)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out/'base_report.csv', rows)
    save_csv(out/'base_intervals.csv', cis)
    (out/'base_report.md').write_text(render(rows, cis, missing, draws), encoding='utf-8')
    print('base', EXPECTED-len(missing), f'of {EXPECTED} shards, CSV rows', len(rows))
    return rows, cis


if __name__ == '__main__':
    args = cli()
    report(args.folder, args.out, args.draws)
