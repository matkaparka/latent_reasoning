"""Phase 2. Read out Qwen3.8-27B final-position block residuals with ridge.

python -B probe_phase.py --model q27 --seed 0 --out probe_run --batch 32
python -B probe_phase.py --report probe_run
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import inputs_phase as ip

N, FIT, ROWS = 8, 128, 384
TASKS = ('A', 'CU')
ALPHA = 1.0
STD_FLOOR = 1e-6
MODELS = ('q27',)
DEPTH, WIDTH = 64, 5120


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def targets(a):
    p, q, x, u = (a[k] for k in ('P', 'Q', 'x', 'u'))
    r = np.arange(len(x))
    f = np.take_along_axis(q, p, 1)
    # On C, x got overwritten so old P[x] is absent. On U, u got
    # overwritten so old P[u] is absent. Both prompts ask for package u.
    y = np.stack([p, f], axis=0)
    return {'A': y, 'CU': np.stack([y[:, r, x], y[:, r, u]], axis=-1)}


def shuffled(seed):
    # Reassign whole programs, keeping the eight questions, three families
    # and the two counterfactuals together. Identical across layers/models.
    g = np.random.Generator(np.random.PCG64([10763191, ip.ENTROPY[seed]]))
    while True:
        perm = g.permutation(FIT)
        if (perm != np.arange(FIT)).all():
            return perm


def prompts(pr, a):
    z = [pr.ids(a, 'A', k) for k in range(N)]
    z.extend(pr.ids(a, arm, 'u') for arm in ('C', 'U'))
    out = np.stack(z, 1)
    assert (out[:, :N, :-pr.tail] == out[:, :1, :-pr.tail]).all()
    assert (out[:, N, -pr.tail:] == out[:, N+1, -pr.tail:]).all()
    return out


def extract(model, tok, a, model_name, batch):
    """Copy just one position per layer per example to CPU. No LM logits."""
    import torch
    lm = model.model.language_model
    blocks = lm.layers
    layers, d = len(blocks), lm.config.hidden_size
    if (layers, d) != (DEPTH, WIDTH):
        raise ValueError(f'unexpected Qwen text backbone: {layers} blocks, {d} channels')
    device = lm.embed_tokens.weight.device
    dtype = lm.embed_tokens.weight.dtype
    assert device.type == 'cuda' and dtype == torch.bfloat16
    shape = (layers, len(ip.FAM), ROWS, N+2, d)
    states = torch.empty(shape, device='cpu', dtype=dtype)
    buf = torch.empty((layers, batch, d), device=device, dtype=dtype)
    print('CPU features GiB', states.nbytes / 2**30, 'GPU buffer MiB',
          buf.nbytes / 2**20, flush=True)
    seen = [0] * layers

    def hook(i):
        def take(_module, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            assert h.ndim == 3 and h.shape[-1] == d and h.dtype == dtype
            buf[i, :len(h)].copy_(h[:, -1, :])
            seen[i] += 1
        return take

    handles = [block.register_forward_hook(hook(i)) for i, block in enumerate(blocks)]
    digests, lengths = [], []
    count = 0
    start = time.monotonic()
    try:
        with torch.inference_mode():
            for i, family in enumerate(ip.FAM):
                pr = ip.Prompt(tok, N, family, book=0, model=model_name)
                ids = prompts(pr, a).reshape(ROWS*(N+2), -1)
                if ids.shape[1] != 197 or pr.tail != 28:
                    raise ValueError('Qwen 27B prompt format differs from the 197/28 layout')
                digests.append(hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
                lengths.append(ids.shape[1])
                # The selected family's program/question axes are contiguous.
                dst = states[:, i].view(layers, len(ids), d)
                for first in range(0, len(ids), batch):
                    x = torch.as_tensor(ids[first:first+batch], device=device)
                    # Leave causal and recurrent mask creation to Qwen's text
                    # backbone. Do not allocate logits, history or multimodal inputs.
                    out = lm(input_ids=x, use_cache=False, output_hidden_states=False,
                             output_attentions=False, return_dict=True)
                    count += 1
                    assert all(v == count for v in seen)
                    if first == 0:
                        if not torch.equal(lm.norm(buf[-1, :len(x)]), out.last_hidden_state[:, -1]):
                            raise RuntimeError('last-block state does not match the final norm input')
                    del out
                    # One contiguous transfer, then strided scatter on CPU.
                    dst[:, first:first+len(x)].copy_(buf[:, :len(x)].contiguous().cpu())
                    if count % 40 == 0 or count == 1:
                        print('batch', count, family, first+len(x), 'of', len(ids),
                              'peak GiB', round(torch.cuda.max_memory_allocated()/2**30, 2),
                              'seconds', round(time.monotonic()-start, 1), flush=True)
                print('features', model_name, family, ids.shape, 'seconds',
                      round(time.monotonic()-start, 2), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return states, digests, lengths


def label_matrix(y_train, permutation, device):
    import torch
    assert y_train.shape[:2] == (2, FIT)
    labels = np.stack([y_train, y_train[:, permutation]])   # real/shuffled, room/exit, P, task
    z = torch.as_tensor(labels, dtype=torch.long, device=device)
    one = torch.nn.functional.one_hot(z, N).permute(2, 3, 0, 1, 4).float()
    return one.reshape(-1, 4*N).repeat(len(ip.FAM), 1)


def fit_layer(h, labels):
    """Fit all four probes in a single primal or dual Cholesky solve.

    h is [family,program,query,feature]. We fit on programs 0..127 only.
    Each output column is a one-hot class regression with an intercept.
    """
    import torch
    nf, rows, k, d = h.shape
    assert nf == len(ip.FAM) and rows == ROWS
    train = h[:, :FIT].reshape(-1, d).float()
    test = h[:, FIT:].reshape(-1, d).float()
    assert train.shape[0] == labels.shape[0]
    # Unit train SD per channel (population convention), then 1/sqrt(d).
    # In particular the ridge constant does not scale with residual norms.
    std, mu = torch.std_mean(train, dim=0, unbiased=False)
    denom = std.clamp_min(STD_FLOOR) * (d**0.5)
    x = (train - mu) / denom
    t = (test - mu) / denom
    bias = labels.mean(dim=0)
    y = labels - bias
    dual = d > len(x)
    gram = x @ x.T if dual else x.T @ x
    gram.diagonal().add_(ALPHA)
    chol = torch.linalg.cholesky(gram)
    coef = torch.cholesky_solve(y if dual else x.T @ y, chol)
    if dual:
        coef = x.T @ coef
    scores = (t @ coef + bias).view(nf, rows-FIT, k, 2, 2, N).permute(3, 4, 0, 1, 2, 5)
    if not torch.isfinite(scores).all():
        raise FloatingPointError('non-finite test scores')
    # Explicitly mark ties as failures. Never break ties with the label.
    top = scores.max(dim=-1)
    unique = (scores == top.values.unsqueeze(-1)).sum(dim=-1) == 1
    return top.indices.masked_fill(~unique, -1).to(torch.int8).cpu().numpy()


def evaluate(states, a, seed, device):
    import torch
    labels = targets(a)
    perm = shuffled(seed)
    meta = dict(shuffled=perm, blocks=np.arange(1, len(states)+1),
                family=np.array(ip.FAM), kind=np.array(['true', 'shuffle']),
                target=np.array(['room', 'exit']))
    for task, select in [('A', slice(0, N)), ('CU', slice(N, N+2))]:
        fit = label_matrix(labels[task][:, :FIT], perm, device)
        with torch.inference_mode():
            pred = np.stack([fit_layer(block[:, :, select].to(device), fit) for block in states])
        truth = labels[task][:, FIT:].astype('i1')
        # Pred [block, true/shuffled, room/exit, family, test program, question].
        good = pred == truth[None, None, :, None]
        meta[task+'_pred'] = pred
        meta[task+'_truth'] = truth
        meta[task+'_acc'] = good.mean(axis=(3, 4, 5))
        meta[task+'_joint'] = good.all(axis=-1).mean(axis=(3, 4))
        meta[task+'_ties'] = (pred < 0).sum(axis=(3, 4, 5))
        print('last block', task, meta[task+'_acc'][-1].tolist(), flush=True)
    return meta


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    if args.model not in MODELS or args.seed not in ip.SEEDS:
        raise ValueError('--model and --seed are both required')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    root = Path('model_'+args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f'probe_{args.model}_{args.seed}.npz'
    a = ip.data(args.seed, N)
    batch = 32 if args.batch is None else args.batch
    if batch < 1:
        raise ValueError(batch)
    spec = dict(model=args.model, seed=args.seed, entropy=ip.ENTROPY[args.seed],
                data=ip.fingerprint(a), config=sha(root/'config.json'),
                tokenizer=sha(root/'tokenizer.json'), inputs=sha(ip.__file__), code=sha(__file__),
                fit=FIT, rows=ROWS, alpha=ALPHA, std_floor=STD_FLOOR, batch=batch,
                transformers=transformers.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, precision='BF16 features / FP32 ridge')
    if fname.is_file():
        with np.load(fname, allow_pickle=False) as z:
            assert all(json.loads(str(z['meta']))[k] == v for k, v in spec.items())
            assert all(z[k+'_pred'].shape[4] == ROWS-FIT for k in TASKS)
        print('verified existing', fname, sha(fname), flush=True)
        return
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(root), dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True, device_map={'': 'cuda:0'}).eval().requires_grad_(False)
    states, digests, lengths = extract(model, tok, a, args.model, batch)
    spec.update(prompt_hashes=digests, lengths=lengths, shape=list(states.shape),
                gpu=torch.cuda.get_device_name(0))
    del model
    torch.cuda.empty_cache()
    results = evaluate(states, a, args.seed, 'cuda:0')
    tmp = fname.with_suffix('.part')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh, **results, meta=np.array(json.dumps(spec, sort_keys=True)))
    tmp.replace(fname)
    print('saved', fname, sha(fname), 'peak GB', round(torch.cuda.max_memory_allocated()/1e9, 2),
          flush=True)


def report(folder):
    """Print a complete CSV, one row per seed, model, block, target and task."""
    print('model,seed,block,task,target,accuracy,shuffle,joint,shuffle_joint,ties,shuffle_ties')
    for file in sorted(Path(folder).glob('probe_q27_*.npz')):
        with np.load(file, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            model, seed = meta['model'], meta['seed']
            assert model in MODELS and seed in ip.SEEDS
            assert np.array_equal(z['blocks'], np.arange(1, DEPTH+1))
            data = ip.data(seed, N)
            assert ip.fingerprint(data) == meta['data']
            assert np.array_equal(shuffled(seed), z['shuffled'])
            truth = targets(data)
            for task in TASKS:
                y = truth[task][:, FIT:]
                assert np.array_equal(y, z[task+'_truth'])
                pred = z[task+'_pred']
                good = pred == y[None, None, :, None]
                acc = good.mean((3, 4, 5))
                joint = good.all(-1).mean((3, 4))
                ties = (pred < 0).sum((3, 4, 5))
                assert np.array_equal(acc, z[task+'_acc'])
                assert np.array_equal(joint, z[task+'_joint'])
                assert np.array_equal(ties, z[task+'_ties'])
                for i, block in enumerate(z['blocks']):
                    for j, target in enumerate(z['target']):
                        print(model, seed, block, task, target, *acc[i, :, j],
                              *joint[i, :, j], *ties[i, :, j], sep=',')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--seed', type=int, choices=ip.SEEDS)
    parser.add_argument('--out', default='probe_run')
    parser.add_argument('--batch', type=int)
    parser.add_argument('--report', metavar='FOLDER')
    args = parser.parse_args()
    if args.report:
        report(args.report)
    else:
        run(args)
