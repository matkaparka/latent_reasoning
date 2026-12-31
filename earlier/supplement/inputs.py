"""Reconstruct segmented Qwen token IDs and the position-wise steering matrices without a model."""
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent
with np.load(root / 'data' / 'bq_poll.npz', allow_pickle=False) as archive:
    P, Q, po, qo, x, j, u = (archive[key] for key in ('P','Q','po','qo','x','j','u'))

rooms = {
    'num': list(range(15, 23)),                                      # 01234567
    'cn': [97136, 95744, 96053, 95986, 96301, 96311, 96752, 96822],  # 零一二三四五六七
    'gr': [18374, 49531, 57369, 82435, 29159, 149047, 40053, 85491] # αβγδεζηθ
}
exits = {'01234567': list(range(15, 23)), '23456789': list(range(17, 25)),
         'JKLMNPRT': [41, 42, 43, 44, 45, 47, 49, 51]}

def prompt(i, table='C', query=None, family='num', code='01234567', colon=False):
    """Index i is absolute. 0:64 discovery, 64:320 evaluation. Queries are logical package IDs 0..7."""
    assert 0 <= i < 320 and table in ('A', 'M', 'C', 'U')
    if query is None:
        query = u[i] if table == 'U' else x[i]
    assert 0 <= query < 8
    if table == 'U':
        assert query == u[i]
    if colon:
        assert code == 'JKLMNPRT'
    r = rooms[family]
    e = exits[code]
    p = P[i].copy()
    if table in ('C','U'):
        p[x[i]] = P[i,j[i]]
    if table == 'U':
        p[u[i]] = P[i,x[i]]
    ids = [248045,846,198,11179,6129,369,303,264,2956,13,8618,2956,5533,449,4713,13,198]
    for k in po[i]:
        val = 30 if (table == 'M' and k == query) else r[p[k]]
        ids.extend([12722,220,32+k,369,303,2956,220,val,13,198])
    for k in qo[i]:
        ids.extend([13601,220,r[k],5533,4713,220,e[Q[i,k]],13,198])
    ids.extend([22365,4713,369,12244,310,6129,220,32+query,30,3301,1132,279,4713,
                6321 if code == 'JKLMNPRT' else 15262,13,248046,198,248045,74455,198,
                248068,271,248069,271,760,4087,369,25 if colon else 220])
    assert len(ids) == 197
    return np.asarray(ids, dtype=np.int64)

def shifts(sham=False):
    """Return scaled additions keyed by 1-based block, to be used separately at positions 169:197."""
    rng = np.random.default_rng(603947181)
    delta = np.load(root/'contrast.npy', allow_pickle=False)
    assert delta.shape == (2, 28, 5120)
    if sham:
        for block in range(2):
            mat = delta[block]
            delta[block] = mat[:,rng.permutation(5120)] * rng.choice([-1,1],5120).astype('f4')
    return {40: 2*delta[0], 48: delta[1]}

if __name__ == '__main__':
    for f in rooms:
        for e in exits:
            for i in range(64,320):
                left = prompt(i,'C',u[i],f,e)
                right = prompt(i,'U',u[i],f,e)
                assert np.flatnonzero(left != right).tolist() == [24+10*int(np.argmax(po[i]==u[i]))]
    for block,mat in shifts().items():
        perm = shifts(True)[block].astype(float)
        mat = mat.astype(float)
        np.testing.assert_allclose(mat @ mat.T, perm @ perm.T, atol=1e-8, rtol=1e-8)
    print("Checked 2,304 one-token pairs and both position Gram matrices.")
