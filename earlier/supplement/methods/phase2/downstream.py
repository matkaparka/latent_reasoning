"""Third-hop reuse after an isolated, pre-S state commitment.

GPU: python -u downstream.py --model q27 --seed 0 --out down_run --batch 32
CPU: python -B downstream.py --report down_run
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

MODELS = ("q27",)
SEEDS = (0, 1, 2)
READS = ("raw", "soft", "hard")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def log(*args):
    print(time.strftime("%FT%TZ", time.gmtime()), *args, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def run_model(net, x):
    """Full hybrid text model. No cached KV, Gated DeltaNet state or multimodal input."""
    result = net.model.language_model(input_ids=x, use_cache=False, return_dict=True)
    require(getattr(result, "past_key_values", None) is None, "Unexpected cache")
    return net.lm_head(result.last_hidden_state[:, -1, :]).float()


def tensor_hash(x):
    data = x.detach().contiguous()
    return digest(cpu(data.view(torch.uint8)))


def part_name(root, name, fingerprint):
    if root is None:
        return None
    return root / (name + "_" + fingerprint + ".npz")


def restore(path):
    if path is None or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        result = dict(z)  # NPZ verifies the CRC of each entry
    log("resumed", path.name[:32])
    return result


def commit(path, **arr):
    if path is None:
        return
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez(f, **arr)
    temp.replace(path)


def hidden(out):
    return out[0] if isinstance(out, tuple) else out


def replace(out, x):
    return (x, *out[1:]) if isinstance(out, tuple) else x


def steer(delta):
    def fn(module, args, out):
        h = hidden(out).clone()
        k = len(delta)
        h[:, -k:] = (h[:, -k:].float() + delta).to(h.dtype)
        return replace(out, h)
    return fn


def write_slot(index, values):
    def fn(module, args, out):
        h = hidden(out).clone()
        h[:, index] = values.to(h.dtype)
        return replace(out, h)
    return fn


def forward(net, ids, batch, tap=(), position=-1, tail=0, shift=None, insert=None,
            vocab=None, return_ids=False):
    """Layer numbers refer to block outputs, before any final RMSNorm."""
    require(not (shift and insert), "Cannot steer while receiving")
    layers = net.model.language_model.layers
    kept = {l: [] for l in tap}
    tokens, scores = [], []
    def recorder(l):
        def fn(module, args, out):
            h = hidden(out)
            value = h[:, -tail:] if tail else h[:, position]
            kept[l].append(value.clone())
        return fn
    for lo in range(0, len(ids), batch):
        sl = slice(lo, lo + batch)
        handles = []
        try:
            if shift:
                l, delta = shift
                handles.append(layers[l - 1].register_forward_hook(steer(delta)))
            if insert:
                l, slot, values = insert
                handles.append(layers[l - 1].register_forward_hook(write_slot(slot, values[sl])))
            for l in tap:
                handles.append(layers[l - 1].register_forward_hook(recorder(l)))
            y = run_model(net, ids[sl])
            if return_ids:
                tokens.append(y.argmax(-1))
            if vocab is not None:
                scores.append(y.index_select(1, vocab))
        finally:
            for hook in handles:
                hook.remove()
    return ({l: torch.cat(vals, dim=0) for l, vals in kept.items()},
            torch.cat(tokens) if tokens else None, torch.cat(scores) if scores else None)


def source_ids(ip, tok, args, n, data):
    """Only first- and second-hop fields are reachable by the sender."""
    allowed = {k: data[k] for k in ("P", "Q", "po", "qo", "x", "j", "u")}
    prompts = [ip.Prompt(tok, n, f, book=0, model=args.model, cue="space") for f in ip.FAM]
    for pr in prompts:
        require(pr.tail == prompts[0].tail and np.array_equal(pr.bare, prompts[0].bare), "Source format")
    per_arm = {tag: [pr.ids(allowed, tag) for pr in prompts] for tag in ("A", "C", "M")}
    # Allow different source lengths by symbol; only the aligned tail is transferred.
    for pr, ids in zip(prompts, zip(*per_arm.values())):
        end = pr.payload(allowed)[:, None]
        cols = np.arange(ids[0].shape[1])[None]
        payload = (cols <= end) & (cols > end - pr.width)
        for other in ids[1:]:
            diff = ids[0] != other
            require(diff.any(1).all() and not (diff & ~payload).any(), "Change outside one room")
    return prompts[0], per_arm


def calibrate(net, source, batch, tail, layers, seed):
    """Mean M minus A, no labels, S, or held-out questions. Random signs match main study."""
    total = {}
    count = 0
    for ids_A, ids_M in zip(source["A"], source["M"]):
        for lo in range(0, len(ids_A), batch):
            sl = slice(lo, lo + batch)
            am = [forward(net, device_ids(net, ids[sl]), batch, layers, tail=tail)[0]
                  for ids in (ids_A, ids_M)]
            for l in layers:
                diff = (am[1][l].float() - am[0][l].float()).sum(dim=0)
                total[l] = total.get(l, 0) + diff
            count += len(ids_A[sl])
    result = {}
    for layer in layers:
        d = total[layer] / count
        rng = np.random.default_rng(815900 + 1000 * seed + layer)
        perm = device_ids(net, rng.permutation(d.size(1)))
        sign = torch.as_tensor(rng.choice([-1., 1.], d.size(1)).astype("f4"), device=d.device)
        random = d.index_select(1, perm) * sign
        require(torch.allclose(random.norm(dim=-1), d.norm(dim=-1), rtol=1e-5, atol=1e-5), "Sham norms")
        result[layer] = (d, random)
    return result


def device_ids(net, ids):
    return torch.as_tensor(ids, dtype=torch.long, device=next(net.parameters()).device)


def cpu(x):
    return x.detach().cpu().numpy()


def send(net, source, dirs, selections, depths, vocab, batch, resume=None):
    """Freeze all packets before constructing any held-out S prompts."""
    D = len(net.model.language_model.layers)
    jobs = [(k, k, None) for k in ("A", "M", "C")]
    for idx, (layer, gain) in enumerate(selections, 1):
        for arm, vector in zip(("T", "R"), dirs[layer]):
            jobs.append((arm + str(idx), "C", (layer, gain * vector)))
    result = {}
    for name, tag, shift in jobs:
        # Raw depth controls align A and the unsteered C with the receiving block.
        taps = sorted(set([D, *(depths if tag in ("A", "C") and not shift else [])]))
        signature = "".join(digest(ids) for ids in source[tag]) + str(taps) + tensor_hash(vocab)
        if shift is not None:
            signature += str(shift[0]) + tensor_hash(shift[1])
        path = part_name(resume, "source_" + name, hashlib.sha256(signature.encode()).hexdigest())
        saved = restore(path)
        if saved is None:
            parts = [forward(net, device_ids(net, ids), batch, taps, shift=shift,
                             vocab=vocab, return_ids=True) for ids in source[tag]]
            hidden_states = {l: torch.cat([v[0][l] for v in parts]) for l in taps}
            tokens = torch.cat([v[1] for v in parts])
            logits = torch.cat([v[2] for v in parts])
            require(all(v.dtype == torch.bfloat16 and torch.isfinite(v).all().item()
                        for v in hidden_states.values()), "Bad BF16 residuals")
            commit(path, token=cpu(tokens), logits=cpu(logits),
                   **{f"h_{k}": cpu(v.contiguous().view(torch.int16)) for k, v in hidden_states.items()})
            del parts
        else:
            hidden_states = {l: torch.from_numpy(saved[f"h_{l}"]).view(torch.bfloat16).to(vocab.device)
                             for l in taps}
            tokens = torch.from_numpy(saved["token"]).to(vocab.device)
            logits = torch.from_numpy(saved["logits"]).to(vocab.device)
            require(all(v.shape == (len(tokens), 5120) and torch.isfinite(v).all().item()
                        for v in hidden_states.values()), "Bad saved residuals")
            del saved
        n = sum(len(z) for z in source[tag])
        require(tokens.shape == (n,) and logits.shape == (n, 8), "Stale sender state")
        require(torch.isfinite(logits).all().item(), "Nonfinite sender")
        high, top = logits.max(-1)
        ties = (logits == high[:, None]).sum(-1) != 1
        result[name] = dict(raw=hidden_states[D], layers=hidden_states, token=tokens,
                            logits=logits, hard=top.masked_fill(ties, -1), soft=logits.softmax(-1))
        log("sealed", name, len(tokens))
    return result


class Receiver:
    """Build a separate, causal, one-slot prompt. There are no sender tokens in it."""
    def __init__(self, net, pr, batch, depths):
        self.net, self.batch = net, batch
        self.D = len(net.model.language_model.layers)
        self.cut = max(1, self.D // 4)
        self.digits = np.asarray(pr.bare, dtype=np.int64).reshape(8)
        self.vocab = device_ids(net, self.digits)
        self.prefix = list(pr.pre) + list(pr.e("Your key is "))
        self.suffix = list(pr.e(".\n"))
        self.key = list(pr.e("Key "))
        self.sep = list(pr.e(" gives value "))
        self.end = list(pr.e(".\n"))
        self.question = (list(pr.e("What value does your key give? Return only the value digit."))
                         + list(pr.post) + list(pr.cue))
        self.slot = len(self.prefix)
        hole = list(pr.e("?"))
        require(len(hole) == 1 and hole[0] not in self.digits, "Need one blank token")
        self.hole = hole[0]
        # The prototype prefix contains no S. Last row is '?' for strict-tie abstention.
        calibration = [self.prefix + [int(code)] for code in [*self.digits, self.hole]]
        self.tables = forward(net, device_ids(net, calibration), batch,
                              tap=sorted(set([self.cut, *depths])))[0]
        self.proto = self.tables[self.cut]
        for l in self.tables:
            require(len(self.tables[l]) == 9 and torch.isfinite(self.tables[l]).all().item(), "Invalid prototypes")

    def prompt(self, S, order, key=None):
        n = len(S)
        seq = []
        def add(part):
            a = np.asarray(part, dtype=np.int64)
            seq.append(np.broadcast_to(a, (n, a.size)) if a.ndim == 1 else a)
        add(self.prefix)
        add(np.full((n, 1), self.hole) if key is None else self.digits[key, None])
        add(self.suffix)
        for i in range(8):
            k = order[:, i]
            add(self.key)
            add(self.digits[k, None])
            add(self.sep)
            add(self.digits[S[np.arange(n), k], None])
            add(self.end)
        add(self.question)
        return device_ids(self.net, np.concatenate(seq, axis=1))

    def encode(self, packet, method):
        if method == "raw":
            return packet["raw"]
        if method == "soft":
            return (packet["soft"] @ self.proto[:8].float()).to(self.proto.dtype)
        # -1 selects the ninth (blank) prototype for a tie.
        return self.proto[packet["hard"]]

    def query(self, ids, state=None, layer=None):
        insertion = None if state is None else (layer or self.cut, self.slot, state)
        _, tokens, scores = forward(self.net, ids, self.batch, vocab=self.vocab, return_ids=True, insert=insertion)
        return cpu(tokens).astype("i4"), cpu(scores)


def make_tables(data):
    """Used only after sealing. The extra edits are explicitly oracle-addressed diagnostics."""
    p, q, x, j, u, s, so = [data[k] for k in ("P", "Q", "x", "j", "u", "S", "so")]
    n = len(p)
    r = np.arange(n)
    for v in (p, q, s, so):
        require(v.shape == (n, 8) and (np.sort(v) == np.arange(8)).all(), "Invalid input table")
    a, b, c = (q[r, p[r, k]] for k in (x, j, u))
    require(((a != b) & (a != c) & (b != c)).all(), "Need three distinct keys")
    # d is a fourth key drawn independently of S, never the direct or missing exit.
    d = (a + 1) % 8
    for _ in range(2):
        d = np.where((d == b) | (d == c), (d + 1) % 8, d)
    require(((d != b) & (d != c) & (d != a)).all(), "Bad off-target")
    edit, sham = s.copy(), s.copy()
    edit[r, a] = s[r, c]
    sham[r, d] = s[r, c]
    require(((s != edit).sum(-1) == 1).all() and ((s != sham).sum(-1) == 1).all(), "S edit")
    return dict(a=a, b=b, c=c, d=d, S=s, so=so, edit=edit, sham=sham, peer=r ^ 1)


def receive(reader, packets, tables, depths, nf, resume=None):
    """Run shared controls once per table and each packet once per alphabet."""
    a, b, s, so, peer = [tables[k] for k in ("a", "b", "S", "so", "peer")]
    n = len(a)
    stack = {}
    batch_ids = {k: reader.prompt(tables[k], so) for k in ("S", "edit", "sham")}
    ids = batch_ids["S"]
    for k in ("edit", "sham"):
        require(((ids != batch_ids[k]).sum(-1) == 1).all().item(), "One token S edit required")
    plain = reader.prompt(s, so, a)
    require(((plain != ids).sum(-1) == 1).all().item(), "Plain key leaked into another position")
    require((ids[:, reader.slot] == reader.hole).all().item(), "Slot not hidden")
    log("receiver", n, "tokens", ids.shape[1], "slot", reader.slot, "layer", reader.cut)
    def record(name, tokens, state=None, l=None):
        signature = tensor_hash(tokens) + str(tuple(tokens.shape))
        if state is not None:
            signature += str(l or reader.cut) + str(reader.slot) + tensor_hash(state)
        path = part_name(resume, "receiver_" + name, hashlib.sha256(signature.encode()).hexdigest())
        saved = restore(path)
        if saved is None:
            y, logits = reader.query(tokens, state, l)
            require(np.isfinite(logits).all(), "Nonfinite score for " + name)
            commit(path, token=y, logits=logits)
        else:
            y, logits = saved["token"], saved["logits"]
        require(y.shape == (len(tokens),) and logits.shape == (len(tokens), 8), "Stale receiver result")
        if len(y) == n:
            y = np.tile(y, nf)
            logits = np.tile(logits, (nf, 1))
        require(name not in stack and np.isfinite(logits).all(), "Bad recipient " + name)
        stack[name] = (y.reshape(nf, n), logits.reshape(nf, n, 8))
    P = reader.proto
    ia, ib = device_ids(reader.net, a), device_ids(reader.net, b)
    donor = device_ids(reader.net, peer)
    record("blank", ids)
    record("zero", ids, torch.zeros_like(P[ia]))
    record("plain", plain)
    record("plain_b", reader.prompt(s, so, b))
    record("gold", ids, P[ia])
    record("gold_b", ids, P[ib])
    record("gold_peer", ids, P[ia[donor]])
    for k in ("edit", "sham"):
        record("gold_" + k, batch_ids[k], P[ia])
        record("plain_" + k, reader.prompt(tables[k], so, a))
    repeated = {k: v.repeat(nf, 1) for k, v in batch_ids.items()}
    idx = device_ids(reader.net, np.concatenate([peer + f * n for f in range(nf)]))
    for arm, packet in packets.items():
        for method in READS:
            state = reader.encode(packet, method)
            name = arm + "_" + method
            record(name, repeated["S"], state)
            record(name + "_peer", repeated["S"], state[idx])
            if arm not in ("A", "M"):
                record(name + "_edit", repeated["edit"], state)
                record(name + "_sham", repeated["sham"], state)
        log("read", arm, len(stack), "arms")
    for l in depths:
        # Layer-matched transfer, including a last-block negative control.
        record(f"L{l}_gold", ids, reader.tables[l][ia], l)
        for tag in ("A", "C"):
            state = packets[tag]["layers"][l]
            record(f"L{l}_{tag}", repeated["S"], state, l)
            record(f"L{l}_{tag}_peer", repeated["S"], state[idx], l)
        log("depth", l, len(stack), "arms")
    blank = stack["blank"][0]
    mismatches = [int((stack[f"L{reader.D}_{tag}"][0] != blank).sum()) for tag in ("gold", "A", "C")]
    # The last block cannot carry new slot information to any other token.
    # Check equal-batch counterfactuals exactly. Compare distinct batch sizes separately.
    for tag in ("A", "C"):
        key = f"L{reader.D}_{tag}"
        require(np.array_equal(stack[key][0], stack[key + "_peer"][0]), "Last block leak")
        require(np.array_equal(stack[key][1], stack[key + "_peer"][1]), "Last block score leak")
    return dict(arms=np.array(list(stack)), token=np.stack([v[0] for v in stack.values()]),
                logits=np.stack([v[1] for v in stack.values()]), receiver_len=ids.shape[1],
                slot=reader.slot, cut=reader.cut, null_mismatch=np.array(mismatches),
                ids_hash=digest(cpu(ids)), proto_hash=digest(cpu(reader.proto.float())))


def execute(net, tok, ip, args, selected, ntest=256, nfit=64, resume=None):
    D = len(net.model.language_model.layers)
    layers = sorted(set(l for l, _ in selected))
    require(all(1 <= l <= D for l in layers), "Invalid steering layer")
    require(all(np.isfinite(g) for l, g in selected), "Invalid gain")
    depths = sorted({max(1, int(round(D * i / 8))) for i in range(1, 9)})
    fit = ip.data(args.seed, 8, np.arange(nfit))
    pr, discovery = source_ids(ip, tok, args, 8, fit)
    dirs = calibrate(net, discovery, args.batch, pr.tail, layers, args.seed)
    ix = np.arange(128, 128 + ntest)
    test = ip.data(args.seed, 8, ix)
    _, held = source_ids(ip, tok, args, 8, test)
    require(len(pr.bare) == 8 and pr.tail > 0, "Bad sender vocabulary or tail")
    vocab = device_ids(net, np.asarray(pr.bare).reshape(8))
    log("sender", len(ip.FAM), "tail", pr.tail, "lengths", [a.shape[-1] for a in held["A"]])
    packets = send(net, held, dirs, selected, depths, vocab, args.batch, resume)
    # All sender states and the two candidate-derived packets now exist; no S was passed.
    tables = make_tables(test)
    receiver = Receiver(net, pr, args.batch, depths)
    result = receive(receiver, packets, tables, depths, len(ip.FAM), resume)
    require(len(packets) == 7 and len(result["arms"]) == 123, "Incomplete protocol")
    for field in ("token", "logits", "hard"):
        arrays = [cpu(v[field]) for v in packets.values()]
        result["src_" + field] = np.stack(arrays).reshape(len(arrays), len(ip.FAM), ntest,
                                                        *arrays[0].shape[1:])
    result.update(tables)
    result.update(model=args.model, seed=args.seed, ix=ix, book=cpu(vocab), fam=np.array(ip.FAM),
                  selected=np.asarray(selected), depths=np.array(depths), D=D, tail=pr.tail,
                  src=np.array(list(packets)), src_len=np.array([a.shape[-1] for a in held["A"]]),
                  dir_hash=np.array([digest(cpu(dirs[l][0])) for l in layers]),
                  dir_layers=np.array(layers), batch=args.batch)
    log("null", result["null_mismatch"].tolist())
    return result


def worker(args):
    global torch
    import torch
    import transformers
    import inputs_phase as ip
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(4000 + args.seed)
    folder = Path(args.models) / ("model_" + args.model)
    config = Path(args.calib) / f"{args.model}_{args.seed}.json"
    lock = json.loads(config.read_text(encoding="utf-8-sig"))
    require(lock["model"] == args.model and int(lock["seed"]) == args.seed, "Wrong calibration file")
    require(int(lock["depth"]) == 64, "Expected 64 selected-model blocks")
    for split in ("dir", "cal"):
        require(lock[split + "_hash"] == ip.fingerprint(ip.data(args.seed, 8, split)),
                f"Mismatched {split} data")
    sel = lock["selected"]
    selected = [(int(z["layer"]), float(z["gain"])) for z in sel]
    require(len(selected) == 2 and [z["goal"] for z in sel] == ["joint", "missing"],
            "Expected both locked operating points in (joint, missing) order")
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / f"down_{args.model}_{args.seed}.npz"
    metadata = dict(source=sha(__file__), inputs=sha(ip.__file__), calibration=sha(config),
                    config=sha(folder / "config.json"), torch_version=str(torch.__version__),
                    transformers_version=str(transformers.__version__),
                    tokenizer=sha(folder/"tokenizer.json"), test_hash=ip.fingerprint(ip.data(args.seed, 8, "test")),
                    model_hash=sha(folder/"model.safetensors.index.json"), requested_batch=int(args.batch),
                    gpu=torch.cuda.get_device_name())
    if file.is_file():
        with np.load(file, allow_pickle=False) as z:
            require(all(k in z and str(z[k]) == str(v) for k, v in metadata.items()), "Stale result " + file.name)
        log("reusing", file.name)
        return
    log("loading", args.model, args.seed, selected)
    tok = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True)
    net = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}).eval().requires_grad_(False)
    lm = net.model.language_model
    require(len(lm.layers) == 64 and lm.config.hidden_size == 5120, "Unexpected Qwen3.8 architecture")
    log("runtime", str(transformers.__version__), torch.__version__, metadata["gpu"])
    ident = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    resume = dest / ("_parts_" + file.stem + "_" + ident[:16])
    resume.mkdir(parents=True, exist_ok=True)
    log("checkpoint directory", resume)
    require(next(net.parameters()).is_cuda, "GPU-only worker")
    with torch.inference_mode():
        result = execute(net, tok, ip, args, selected, resume=resume)
    temp = file.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **result, **metadata)
    temp.replace(file)
    log("saved", file.name, sha(file), "GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--models", default=".")
    p.add_argument("--calib", default="calib")
    p.add_argument("--out", default="down_run")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        from down_report import report
        return report(args.report)
    if args.model is None or args.seed is None or args.batch <= 0:
        p.error("Choose --model and --seed with a positive --batch")
    worker(args)


if __name__ == "__main__":
    main()
