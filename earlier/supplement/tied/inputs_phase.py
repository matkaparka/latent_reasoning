"""Phase 5. Phase-1 logical tables and segmented prompts, no model dependency.

Read input_notes.md for the contrast definitions. The standalone checks
only use NumPy and local tokenizer files. They do not load model weights.
"""
from functools import lru_cache
import hashlib
import numpy as np

NS = (3, 4, 6, 8, 12, 16)
FAM = ('num', 'cn', 'gr')
SEEDS = (0, 1, 2)
ENTROPY = (2750207, 2750239, 2750281)
SPLITS = {'dir': slice(0, 64), 'cal': slice(64, 128), 'test': slice(128, 384)}
ROOM = dict(num='0123456789UVWXYZ', cn='零一二三四五六七八九十百千万亿兆',
            gr='αβγδεζηθικλμνξοπ')
BOOKS = ('0123456789UVWXYZ', '23456789UVWXYZ01', 'JKLMNPRTABCDEFGH')
PACKAGES = 'ABCDEFGHIJKLMNOP'
ARMS = ('A', 'C', 'M', 'U', 'N', 'W', 'swap', 'other', 'edit',
        'one', 'missing', 'missingU')


def _rng(seed, n, label):
    text = f'phase1-v1/{ENTROPY[seed]}/{n}/{label}'
    key = int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], 'little')
    return np.random.Generator(np.random.PCG64(key))


def _anchors(g, n, size):
    # One ordered triple per program. Each role occurs once per n-row block.
    rows = []
    for start in range(0, size, n):
        names, index = g.permutation(n), g.permutation(n)
        shifts = np.r_[0, g.permutation(np.arange(1, n))[:2]]
        rows.append(names[(index[:, None] + shifts) % n])
    return np.concatenate(rows)[:size].T


@lru_cache(maxsize=len(NS))
def _batches(n):
    if n not in NS:
        raise ValueError(n)
    occupied = set()
    result = []
    for seed in SEEDS:
        a = {k: np.empty((384, n), np.int64) for k in ('P', 'Q', 'po', 'qo', 'S', 'so')}
        a.update({k: np.empty(384, np.int64) for k in ('x', 'j', 'u')})
        for part, ix in SPLITS.items():
            m = ix.stop - ix.start
            a['x'][ix], a['j'][ix], a['u'][ix] = _anchors(_rng(seed, n, part+'/xju'), n, m)
            draw = _rng(seed, n, part+'/tables')
            read = _rng(seed, n, part+'/S')
            for i in range(ix.start, ix.stop):
                # Reject identical *displayed* clean two-table inputs, not
                # repeated answers or functions. 3!**4 = 1296 > 3*384.
                while True:
                    four = np.stack([draw.permutation(n) for _ in range(4)])
                    key = four.astype('u1').tobytes()
                    if key not in occupied:
                        occupied.add(key)
                        break
                a['P'][i], a['Q'][i], a['po'][i], a['qo'][i] = four
                a['S'][i], a['so'][i] = read.permutation(n), read.permutation(n)
        result.append(a)
    return result


def data(seed, n, ix=None):
    """Ordered 64 direction, 64 calibration, 256 test rows. Return fresh arrays."""
    if seed not in SEEDS:
        raise ValueError(f'seed is an index in {SEEDS}')
    if ix is None:
        ix = slice(None)
    elif isinstance(ix, str):
        ix = SPLITS[ix]
    elif np.isscalar(ix):
        ix = [ix]
    return {k: v[ix].copy() for k, v in _batches(int(n))[int(seed)].items()}


def fingerprint(a):
    h = hashlib.sha256()
    for k in sorted(a):
        value = np.ascontiguousarray(a[k], dtype='<i8')
        h.update(f'{k}/{value.shape}/'.encode())
        h.update(value.tobytes())
    return h.hexdigest()


def _indices(a, ask):
    if isinstance(ask, str):
        ask = a[ask]
    ix = np.broadcast_to(np.asarray(ask, dtype=np.int64), (len(a['x']),))
    if (ix < 0).any() or (ix >= a['P'].shape[1]).any():
        raise ValueError('out-of-range package')
    return ix


def tables(a, arm, ask=None):
    """Return logical P, Q, query. A mask is -1. No edits modify the caller."""
    if arm not in ARMS:
        raise ValueError(arm)
    if ask is None:
        ask = 'u' if arm in ('U', 'missing', 'missingU') else 'x'
    ask = _indices(a, ask)
    p, q = a['P'].copy(), a['Q'].copy()
    x, j, u = a['x'], a['j'], a['u']
    r = np.arange(len(x))
    rx, rj = p[r, x], p[r, j]
    if arm in ('C', 'U', 'missing', 'missingU'):
        p[r, x] = rj
        if arm in ('U', 'missingU'):
            p[r, u] = rx
    elif arm in ('swap', 'N'):
        p[r, x], p[r, j] = rj, rx
    elif arm == 'other':
        p[r, u] = rj
    elif arm == 'edit':
        q[r, rx] = (q[r, rx] + 1) % q.shape[1]
    elif arm == 'W':
        q[r, rx], q[r, rj] = q[r, rj], q[r, rx]
    if arm in ('M', 'N', 'W'):
        p[r, ask] = -1
    return p, q, ask


class Prompt:
    """Build a fixed token skeleton per tokenizer, size, room family and exit book."""
    def __init__(self, tok, n, fam, book=0, model='q27', cue='space'):
        if n not in NS or fam not in FAM or book not in (0, 1, 2):
            raise ValueError((n, fam, book))
        self.tok, self.n, self.fam, self.book, self.model = tok, n, fam, book, model
        self.exits, self.rooms, self.packages = BOOKS[book][:n], ROOM[fam][:n], PACKAGES[:n]
        if model in ('q27', 'q', 'm', 'q4', 'mm'):
            pre = '<|im_start|>user\n'
            post = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            specials = ('<|im_start|>', '<|im_end|>')
        elif model in ('l', 'l8'):
            pre = '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'
            post = '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
            specials = ('<|begin_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>')
        else:
            raise ValueError(model)
        if any(len(self.e(s)) != 1 for s in specials):
            raise ValueError(f'{model}: invalid chat delimiter')
        self.pre, self.post = self.e(pre), self.e(post)
        self.cue = self.e({'space': 'The answer is ', 'colon': 'The answer is:',
                           'none': ''}[cue])
        self.bare = self._single('0123456789')
        self.space = np.array([ids[0] if len(ids) == 1 else -1
                               for ids in (self.e(' '+c) for c in '0123456789')], np.int64)
        candidates = np.r_[self.bare, self.space[self.space >= 0]]
        if len(np.unique(candidates)) != len(candidates):
            raise ValueError('exit spellings overlap')
        self.keys = self._single(self.packages)
        glyphs = [self.e(c) for c in self.rooms + '?']
        self.width = max(map(len, glyphs))
        self.lengths = [len(row) for row in glyphs[:-1]]
        if len(self.e(' ')) != 1 or min(map(len, glyphs)) < 1:
            raise ValueError('unsupported space or empty symbol')
        self._rooms = np.array([self.e(' ')*(self.width-len(row))+row for row in glyphs],
                               np.int64)
        if len(np.unique(self._rooms, axis=0)) != n+1:
            raise ValueError('room spelling collision')
        self.symbols = self._rooms[:n]
        kind = 'letter' if book == 2 else ('digit' if n <= 8 else 'code')
        self._end = self._instructions(kind) + self.post + self.cue
        self._start = self.e('Which exit is assigned to package ')
        self.tail = len(self._start) + 1 + len(self._end)
        self._formats = {name: self._layout(name) for name in ('base', 'one', 'missing')}
        self.length = len(self._formats['base'][0])

    def e(self, text):
        out = self.tok.encode(text, add_special_tokens=False)
        return list(out.ids if hasattr(out, 'ids') else out)

    def _single(self, labels):
        words = [self.e(c) for c in labels]
        if not all(len(w) == 1 for w in words) or len(set(w[0] for w in words)) != len(words):
            raise ValueError(f'expected distinct one-token labels for {labels!r}')
        return np.asarray(words, np.int64)[:, 0]

    def _instructions(self, kind):
        # MiniMind encodes " digit" as two tokens but " letter" as one.
        # Force an internal lexical boundary only where it is needed.
        texts = {k: '? Return only the exit ' + k + '.' for k in ('digit', 'letter', 'code')}
        size = max(len(self.e(t)) for t in texts.values())
        text = texts[kind]
        start = len('? Return only the exit')
        for i in [0, *range(start+1, len(text))]:
            seq = self.e(text[:i]) + self.e(text[i:])
            if len(seq) == size:
                return seq
        raise ValueError(f'no matched length for {text!r}')

    def _layout(self, name):
        t = self.pre.copy()
        cols = {k: [] for k in ('pk', 'pv', 'qk', 'qv', 'ask')}

        def add(s):
            t.extend(self.e(s))

        def slot(k, size=1):
            cols[k].append(list(range(len(t), len(t)+size)))
            t.extend([-1]*size)

        if name != 'one':
            add('Every package is in a room. Each room uses an exit.\n')
            for _ in range(self.n):
                add('Package ')
                slot('pk')
                add(' is in room ')
                slot('pv', self.width)
                add('.\n')
        for _ in range(self.n):
            add('Room ')
            slot('qk', self.width)
            add(' uses exit ')
            slot('qv')
            add('.\n')
        if name == 'missing':
            add('Which exit is assigned to the one room with no package')
        elif name == 'one':
            add('Which exit is assigned to room ')
            slot('ask', self.width)
        else:
            t.extend(self._start)
            slot('ask')
        t.extend(self._end)
        return np.asarray(t, np.int64), {k: np.asarray(v, np.int64) for k, v in cols.items()}

    def positions(self, a):
        """Columns of last room token and exit, indexed by logical keys [B,N]."""
        c = self._formats['base'][1]
        return dict(P=c['pv'][:, -1][np.argsort(a['po'], axis=1)],
                    Q=c['qv'][:, -1][np.argsort(a['qo'], axis=1)])

    def payload(self, a, ask='x'):
        return self.positions(a)['P'][np.arange(len(a['P'])), _indices(a, ask)]

    def ids(self, a, arm, ask=None):
        p, q, query = tables(a, arm, ask)
        b, n = p.shape
        if n != self.n:
            raise ValueError((n, self.n))
        name = 'one' if arm == 'one' else ('missing' if arm in ('missing', 'missingU') else 'base')
        template, c = self._formats[name]
        z = np.broadcast_to(template, (b, len(template))).copy()
        po, qo = a['po'], a['qo']
        if name != 'one':
            z[:, c['pk'][:, 0]] = self.keys[po]
            z[:, c['pv']] = self._rooms[np.take_along_axis(p, po, 1)]
        z[:, c['qk']] = self.symbols[qo]
        z[:, c['qv'][:, 0]] = self.bare[np.take_along_axis(q, qo, 1)]
        if name == 'base':
            z[:, c['ask'][0, 0]] = self.keys[query]
        elif name == 'one':
            z[:, c['ask'][0]] = self.symbols[p[np.arange(b), query]]
        return z
