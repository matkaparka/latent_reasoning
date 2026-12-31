"""Run one local model in both phases, using one visible GPU on Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from verify import ROOT, check, load, portable, scripts, sha, validate


def snapshot(folder, model):
    spec = "weights.json" if model == "q27" else model + "_manifest.json"
    files = load(ROOT / "phase6" / spec)
    if model != "q27":
        files = files["files"]
    for row in files:
        name = row["rfilename"]
        check(Path(name).name == name and name not in (".",".."), name)
        p = folder / name
        size = int(row["size"])
        check(p.is_file() and p.stat().st_size == size, "missing or incorrect size: " + name)
        if row.get("lfs"):
            h = hashlib.sha256()
            ref = row["lfs"]["sha256"]
        else:
            h = hashlib.sha1(f"blob {size}\0".encode())
            ref = row["blobId"]
        with p.open("rb") as src:
            for chunk in iter(lambda: src.read(8*1024*1024), b""):
                h.update(chunk)
        check(h.hexdigest() == ref, "incorrect snapshot digest: " + name)
    print("Snapshot verified for", model, flush=True)


def stage(root, phase, model):
    folder = root / phase
    check(not folder.is_symlink(), phase)
    for subdir in ("work", "meta", "results/patch"):
        (folder / subdir).mkdir(parents=True, exist_ok=True)
    files = portable(phase)
    plan = {"hashes": {name: sha(src) for name,src in files.items()}}
    for name, source in {**files, **scripts(phase)}.items():
        target = folder / name
        if not target.exists():
            shutil.copyfile(source, target)
        check(sha(target) == sha(source), "different file in scratch: " + name)
    p = folder / "plan.json"
    if not p.exists():
        p.write_text(json.dumps(plan, indent=2), encoding="utf8")
    check(load(p) == plan, "different scratch plan")
    for name, source in [("model_" + model, root / ("model_" + model)), ("patch", folder / "results/patch")]:
        link = folder / name
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        check(link.resolve() == source.resolve(), "wrong link for " + name)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("model", choices=("q4", "l8", "q27"))
    parser.add_argument("--preflight", action="store_true", help="Verify snapshot and inputs only")
    args = parser.parse_args()
    validate()
    root = args.scratch.resolve()
    check(root != ROOT and ROOT not in root.parents and root not in ROOT.parents, "Separate scratch directory required")
    model = args.model
    snapshot(root / ("model_" + model), model)
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TRITON_DEFAULT_FP_FUSION="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
    for n in (5, 6):
        folder = stage(root, f"phase{n}", model)
        def run(*cmd):
            subprocess.run([sys.executable, "-B", "-u", *cmd], cwd=folder, env=env, check=True)
        run("precheck.py", model)
        if args.preflight:
            continue
        (folder / f"model_{model}.ready").touch()
        run(f"run{n}.py", model, "0")
        run("combine.py", "--once")
        check(len(list((folder / "patch").glob(model + "_*.npz"))) == 9, "Incomplete " + model)
        if len(list((folder / "patch").glob("*.npz"))) == 27:
            shutil.copyfile(folder / "complete.json", folder / "results/complete.json")


if __name__ == "__main__":
    main()
