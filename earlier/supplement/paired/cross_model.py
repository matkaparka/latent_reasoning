"""Same-answer transplantation. Paired bootstrap with three-fold block selection."""
from pathlib import Path
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
DEPTH = {"q4": 36, "l8": 32, "q27": 64}
PAIRS = (("q27","q4"), ("q27","l8"), ("q4","l8"))
FAMILIES = ("pooled","num","cn","gr")
FIELDS = ("room","shuffle","room_gain","clean","clean_donor","null","rewrite","other","transfer")
S, F, B, GROUP, DRAWS = 3, 3, 256, 8, 10000
SEEDS = range(S)


def table_lookup(table, column):
    return np.take_along_axis(table, column[..., None], axis=-1)[..., 0]


def load_npz(name):
    with np.load(ROOT / (name+".npz"), allow_pickle=False) as file:
        return dict(file)


program = load_npz("programs")
entropy = program["seeds"].tolist()
for column in ("P","Q","S","so"):
    assert (np.sort(program[column]) == np.arange(8)).all()
room_x = table_lookup(program["P"], program["x"])
a, b, c = (table_lookup(program["Q"],table_lookup(program["P"],program[k]))
           for k in ("x", "j", "u"))
assert ((a != b) & (a != c) & (b != c)).all()


def load(model):
    z = load_npz(model)
    token = z["patch"][:, :, :-1]  # nonterminal blocks only
    assert token.shape == (S, F, DEPTH[model]-1, 5, B)
    # The eight bare digit IDs are 15 through 22 in every checkpoint.
    clean, donor = np.moveaxis(z["clean"] == (15+a[:, None, None]), 2, 0)
    assert (token[:,:,:,0] == z["clean"][:,:,0,None]).all()
    null, swap, rewrite, edit, other = np.moveaxis(token == (15+b[:,None,None,None]), 3, 0)
    probe = z["probe"][:, :-1] == room_x[:, None, None, None]
    room, shuffle = probe.transpose(2,0,3,1,4)
    fields = (room, shuffle, room.astype("i1")-shuffle, clean[:,:,None], donor[:,:,None],
              null, rewrite, other, rewrite.astype("i1")-other)
    x = np.stack(np.broadcast_arrays(*fields), axis=-1)
    # Block counts are small integers, including after reweighting.
    blocks = x.reshape(S,F,-1,B//GROUP,GROUP,len(FIELDS)).sum(4).transpose(0,3,2,1,4)
    net = fields[-1].sum((1,3))
    layers = (net.sum(0) - net).argmax(1)
    return np.ascontiguousarray(blocks, dtype="f4"), layers


def raw_counts(model, layers):
    z = load_npz(model)
    token = z["patch"]
    assert len(set(layers)) == 1  # true for all three published comparisons
    for index in (layers[0], layers[0]+1):
        replay, swap, rewrite, edit, other = np.moveaxis(token[:,:,index], 2, 0)
        target = 15 + b[:,None]
        room = (z["probe"][:,index,0] == room_x[:,None]).mean()
        hits = np.array([(arm == target).sum() for arm in (replay,rewrite,other,swap)])
        null, R, O, V = map(int,hits)
        yield dict(model=model, block=index+1, trials=replay.size, room=room,
                   changed=(rewrite!=replay).sum(), rewrite=R, swap=V,
                   q_edit=(edit==15+(a[:,None]+1)%8).sum(), replay=null, other=O,
                   G=(R-O)/replay.size, H=(V-O)/replay.size)


def measure(blocks, weights):
    """Re-select nonterminal layer independently in each model and every draw."""
    n = len(weights)
    by_seed = np.stack([weights[:,s] @ blocks[s].reshape(B//GROUP,-1) for s in SEEDS], axis=1)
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
        assert np.array_equal(choice[0], layers), model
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
        for k,seed in enumerate(("all",*entropy)):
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


