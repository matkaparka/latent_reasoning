"""Offline main-study audit. From phase2 run python -B audit.py [--partial].

expected() is also used by the parcel collector and provenance writer. Importing
this module does not access the GPU, the network, or the Linux job scheduler.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math
import re

import numpy as np
import inputs_phase as ip

root = Path("results")
SCRIPTS = ("engine.py", "sweep.py", "farm.py", "inputs_phase.py", "probe_phase.py", "downstream.py")
MODEL_META = ("config.json", "tokenizer.json", "model.safetensors.index.json")
COUNTS = dict(calib=6, base=18, causal=9, verify=36, probe_run=3, down_run=3)
GAINS = (.25, .5, 1., 1.5, 2.)
FORMAT = "phase2-q27-main-v1"


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(2**22), b""):
            h.update(b)
    return h.hexdigest()


def digest(path):
    return dict(sha256=sha(path), bytes=Path(path).stat().st_size)


def expected():
    for i in ip.SEEDS:
        tag = f"q27_{i}"
        for ext in ("json", "npz"):
            yield f"calib/{tag}.{ext}"
        for f in ip.FAM:
            yield f"causal/{tag}_{f}.npz"
            for b in range(3):
                yield f"verify/{tag}_{b}_{f}.npz"
            yield f"verify/{tag}_2_{f}_colon.npz"
        for n in ip.NS:
            yield f"base/{tag}_{n}.npz"
        yield f"probe_run/probe_{tag}.npz"
        yield f"down_run/down_{tag}.npz"


def job_names():
    # Independent reconstruction for Windows. farm.py imports Linux fcntl.
    names = set()
    for i in ip.SEEDS:
        names.update((f"q27_down_{i}", f"q27_probe_{i}"))
        names.update(f"q27_base_{i}_{n}" for n in ip.NS)
        for f in ip.FAM:
            names.add(f"q27_causal_{i}_{f}")
            names.update(f"q27_verify_{i}_{b}{f}" for b in range(4))
            names.update(f"q27_calib_{i}_{f}{a}" for a in "AC")
    require(len(names) == 87, "Job definition changed")
    return names


def manifest(data, index):
    require(data["format"] == FORMAT and data["model"] == "q27", "Wrong manifest")
    require(set(data["jobs"]) == job_names(), "Unexpected job tags")
    for tag, sec in data["jobs"].items():
        require(type(sec) in (int, float) and math.isfinite(sec) and sec >= 0, tag)
    require(set(index) == set(expected()) and len(index) == 75, "Wrong output set")
    for key, k in (("score_files", "sha256"), ("file_sizes", "size")):
        table = {p: v[k] for p, v in index.items()}
        if data[key] != table:
            bad = [p for p in table if table[p] != data[key].get(p)]
            raise ValueError(f"{key} mismatch {bad[:5]} or extra entries")
    for name in SCRIPTS:
        require(data["scripts"][name] == digest(name), f"Changed source {name}")
    for name in MODEL_META:
        entry = data["model_files"][name]
        require(re.fullmatch("[a-f0-9]{64}", entry["sha256"]) and entry["bytes"] > 0, name)
    for key in ("python", "cuda", "torch", "transformers", "numpy", "gpu"):
        require(data[key], f"Missing environment field {key}")
    require(data["transformers"] == "5.20.2", "Transformers version")
    for key in ("torch", "numpy", "transformers", "accelerate", "safetensors", "tokenizers"):
        require(data["dependencies"].get(key), f"Missing dependency {key}")


def lock_info(lock, seed):
    require((lock["model"], lock["seed"], lock["depth"]) == ("q27", seed, 64), "Bad lock")
    for split in ("cal", "dir"):
        require(lock[split + "_hash"] == ip.fingerprint(ip.data(seed, 8, split)), split)
    require(lock["null_rate"] == 0 and lock["null_logit_mae"] == 0, "Calibration null")
    sel = lock["selected"]
    require([s["goal"] for s in sel] == ["joint", "missing"], "Calibration goals")
    for s in sel:
        require(1 <= s["layer"] <= 64 and s["gain"] in GAINS and math.isfinite(s["score"]),
                "Calibration selection")
    return [(s["layer"], s["gain"]) for s in sel]


def pred(z, prefix, shape, book=""):
    bare, space = z[book + "bare"], z[book + "space"]
    n = len(bare)
    y, s = z[prefix + "token"], z[prefix + "score"]
    require(y.shape == shape and y.dtype.kind in "iu" and (y >= 0).all(), prefix+"token")
    require(s.shape == (*shape, 2*n) and space.shape == (n,), prefix+"score")
    require(np.isfinite(s[..., :n]).all(), prefix+"bare logits")
    # No space-prefixed single token exists for some symbols. Only those
    # slots must have -inf; all other candidate logits must be finite.
    alt = s[..., n:]
    require(np.where(space < 0, np.isneginf(alt), np.isfinite(alt)).all(), prefix+"space logits")


def check_calibration(z, seed, lock):
    pred(z, "", (3, 2, 64, 42, 64))
    require(np.array_equal(z["G"], GAINS), "Gains")
    require(z["delta"].shape == (64, 28, 5120) and np.isfinite(z["delta"]).all(), "Directions")
    for key in ("score", "token"):
        require(np.array_equal(z[key][:,:,:,0], z[key][:,:,:,1]), key+" calibration null")
    for k, name in (("relative", "relative"), ("factors", "normalized_gains")):
        require(z[k].shape == (64,) and (z[k] > 0).all() and np.isfinite(z[k]).all(), k)
        if lock:
            require(np.array_equal(z[k], lock[name]), k)
    if not lock:
        return
    # Recompute selection using strict bare-token wins on the calibration set.
    r = ip.data(seed, 8, "cal")
    rows = np.arange(64)
    a = r["Q"][rows, r["P"][rows, r["x"]]]
    s = z["score"][..., :8]
    good = (s >= s[..., rows, a][..., None]).sum(-1) == 1
    hit = good.mean((0, -1))
    joint = (good[:, 0] & good[:, 1]).mean((0, -1))
    for chosen, target in zip(lock["selected"], (joint, hit[1])):
        best = max((round(float(target[l, 2+j] - target[l, 12+j]), 8),
                    round(float(hit[0, l, 2+j]), 8), -g, -l-1)
                   for l in range(64) for j, g in enumerate(GAINS))
        require((chosen["score"], chosen["layer"], chosen["gain"]) == (best[0], -best[3], -best[2]),
                "Locked selection differs from calibration")


def check_sweep(z, p, seed, lock):
    kind = p.parent.name
    n = int(p.stem.split("_")[2]) if kind == "base" else 8
    require(str(z["dataset"]) == ip.fingerprint(ip.data(seed, n, "test")), "Test fingerprint")
    if kind == "base":
        require(len(z["arms"]) == 12 and set(z["arms"].tolist()) == set(ip.ARMS), "Base arms")
        for b in range(3):
            require(len(z[f"{b}_bare"]) == n, "Base vocabulary")
            for f in ip.FAM:
                for a in ip.ARMS:
                    pred(z, f"{b}_{f}_{a}_", (256,), f"{b}_")
        return
    require(len(z["bare"]) == 8, "Vocabulary")
    if kind == "causal":
        for a, arms in (("A", ["A","swap","rewrite","edit","other"]), ("C", ["C","U"])):
            require(z[a+"_keys"].tolist() == arms, a+" donors")
            pred(z, a+"_patch_", (64, len(arms), 256))
            pred(z, a+"_base_", (len(arms), 256))
        return
    cue = "colon" if p.stem.endswith("_colon") else "space"
    require(str(z["cue"]) == cue, "Verification cue")
    keys = z["keys"].tolist()
    if lock:
        want = {"base"} | {f"null_{s['layer']}" for s in lock["selected"]}
        want.update(f"{i}_{op}" for i in range(2) for op in ("pos","rev","sham"))
        # Legacy runs extract the main bank in canonical intervention order,
        # while main-only runs save it sorted. All consumers index by name.
        require(len(keys) == len(want) and set(keys) == want, "Verification arms")
    for a in ("A", "C", "M", "U", "N", "W", "swap", "edit", "other"):
        pred(z, a+"_", (len(keys) if a in ("A","C","M","U") else 1, 2048 if a in ("A","C") else 256))


def check_probe(z, seed):
    import probe_phase as pp
    m = json.loads(str(z["meta"]))
    a = ip.data(seed, 8)
    spec = dict(model="q27", seed=seed, entropy=ip.ENTROPY[seed], fit=128, rows=384,
                inputs=sha("inputs_phase.py"), code=sha("probe_phase.py"),
                data=ip.fingerprint(a), alpha=pp.ALPHA, std_floor=pp.STD_FLOOR,
                shape=[64,3,384,10,5120], lengths=[197]*3)
    for k, v in spec.items():
        require(m[k] == v, "Probe "+k)
    require(len(m["prompt_hashes"]) == 3 and all(re.fullmatch("[0-9a-f]{64}", h)
            for h in m["prompt_hashes"]), "Probe prompts")
    for k, v in (("blocks", np.arange(1,65)), ("family", ip.FAM), ("kind", ["true","shuffle"]),
                 ("target", ["room","exit"]), ("shuffled", pp.shuffled(seed))):
        require(np.array_equal(z[k], v), k)
    for task, y in pp.targets(a).items():
        truth = y[:, 128:]
        require(np.array_equal(z[task+"_truth"], truth), task+" truth")
        yhat = z[task+"_pred"]
        require(yhat.shape == (64,2,2,3,256,truth.shape[-1]) and yhat.min() >= -1 and yhat.max() < 8,
                task+" probe shape or classes")
        ok = yhat == truth[None,None,:,None]
        for key, v in (("acc", ok.mean((3,4,5))), ("joint", ok.all(-1).mean((3,4))),
                       ("ties", (yhat < 0).sum((3,4,5)))):
            require(np.array_equal(z[task+"_"+key], v), task+" "+key)
    return m


def check_down(p, seed, lock, lock_path):
    import down_report
    z = down_report.verified(p, "q27", seed)
    require(str(z["source"]) == sha("downstream.py") and str(z["inputs"]) == sha("inputs_phase.py"),
            "Downstream source")
    require(int(z["tail"]) == 28 and np.array_equal(z["src_len"], [197]*3), "Sender prompt")
    if lock:
        require(str(z["calibration"]) == sha(lock_path), "Downstream lock hash")
        require(np.array_equal(z["selected"], lock_info(lock, seed)), "Downstream selection")
    return dict(config=str(z["config"]), tokenizer=str(z["tokenizer"]), model_hash=str(z["model_hash"]),
                torch=str(z["torch_version"]), transformers=str(z["transformers_version"]))


def check_file(p, locks):
    kind = p.parent.name
    seed = int(p.stem.split("_")[2 if kind in ("down_run","probe_run") else 1])
    lock_path = root/"calib"/f"q27_{seed}.json"
    if p.suffix == ".json":
        locks[seed] = json.loads(p.read_text("utf-8"))
        lock_info(locks[seed], seed)
        return
    lock = locks.get(seed)
    if kind == "down_run":
        return check_down(p, seed, lock, lock_path)
    with np.load(p, allow_pickle=False) as src:
        z = dict(src)
    if kind == "probe_run":
        return check_probe(z, seed)
    if kind == "calib":
        require(len(z["bare"]) == 8, "Calibration vocabulary")
        check_calibration(z, seed, lock)
    else:
        check_sweep(z, p, seed, lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Check available files only")
    partial = parser.parse_args().partial
    files = list(expected())
    require(len(set(files)) == len(files) == 75, "Output definition changed")
    idx, missing, locks, metas = {}, [], {}, {}
    for file in files:
        p = root/file
        if not p.is_file():
            missing.append(file)
            continue
        try:
            idx[file] = dict(size=p.stat().st_size, sha256=sha(p))
            meta = check_file(p, locks)
            if meta:
                metas[file] = meta
        except Exception as exc:
            raise ValueError("Audit failed in "+file) from exc
    counts = dict(Counter(k.split("/")[0] for k in idx))
    print("completed", len(idx), "pending", len(missing), counts, "bytes", sum(x["size"] for x in idx.values()))
    if partial:
        return
    require(not missing and counts == COUNTS, f"Missing or miscounted results {missing[:5]}")
    completion = root/"completion.json"
    remote = json.loads(completion.read_text("utf-8"))
    manifest(remote, idx)
    for file, meta in metas.items():
        for k, name in zip(("config","tokenizer","model_hash"), MODEL_META):
            if k in meta:
                require(meta[k] == remote["model_files"][name]["sha256"], file+" "+name)
        for k in ("torch", "transformers", "cuda"):
            if k in meta:
                require(meta[k] == remote[k], file+" "+k)
    inventory = dict(files=idx, counts=counts, jobs=len(remote["jobs"]), completion_sha256=sha(completion))
    temp = root/"inventory.json.part"
    temp.write_text(json.dumps(inventory, indent=1)+"\n", "utf-8")
    temp.replace(root/"inventory.json")
    print("verified 87 jobs, 75 files, six source hashes, model metadata and probe/downstream lineage")


if __name__ == "__main__":
    main()
