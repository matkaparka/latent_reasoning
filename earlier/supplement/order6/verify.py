"""Verify the archive and recount saved predictions with Python and NumPy."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TABLES = ("cells6.csv", "effects6.csv", "compatible6.csv")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate():
    check(__debug__ and not os.getenv("PYTHONOPTIMIZE"), "Keep assertions enabled")
    manifest = load(ROOT / "manifest.json")
    for name, digest in manifest.items():
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and sha(path) == digest, "SHA-256 mismatch for " + name)
    for phase in ("phase5", "phase6"):
        run = load(ROOT / phase / "results/complete.json")
        check(len(run["shards"]) == 27, phase + " incomplete")
        for name, digest in run["shards"].items():
            check(manifest[phase + "/results/" + name] == digest, "record differs for " + name)
    print("Verified", len(manifest), "archived files, including 54 prediction shards.", flush=True)


def portable(phase):
    folder = ROOT / phase
    wanted = load(folder / "plan.json")["hashes"]
    manifest = load(ROOT / "manifest.json")
    released = {k: folder / k for k in wanted if phase + "/" + k in manifest}
    released["precheck.py"] = folder / "portable/precheck.py"
    return released


def scripts(phase):
    names = ("audit5.py",) if phase == "phase5" else ("analysis6.py", "audit6.py", "compatible6.py")
    return {k: ROOT / phase / k for k in names}


def compare(reference, actual):
    def read(path):
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            return list(csv.reader(f))
    left, right = read(reference), read(actual)
    check(len(left) == len(right) and len(left) > 1 and left[0] == right[0], actual.name)
    for i, (r, s) in enumerate(zip(left[1:], right[1:]), 2):
        check(len(r) == len(s) == len(left[0]), (actual.name, i))
        for col, x, y in zip(left[0], r, s):
            if x == y:
                continue
            try:
                ok = math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-8)
            except ValueError:
                ok = False
            check(ok, (actual.name, i, col, x, y))
    print("Checked", actual.name, len(left) - 1, "rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes-only", action="store_true")
    parser.add_argument("--fresh", type=Path, help="Recount a separate local run of both phases")
    args = parser.parse_args()
    validate()
    if args.hashes_only:
        return
    root = ROOT
    if args.fresh:
        root = args.fresh.resolve()
        check(root != ROOT and ROOT not in root.parents and root not in ROOT.parents, "Separate scratch directory required")
        for phase in ("phase5", "phase6"):
            src = root / phase
            plan = {k: sha(v) for k,v in portable(phase).items()}
            check(load(src / "plan.json") == {"hashes": plan}, "Wrong local plan for " + phase)
            for name, p in {**portable(phase), **scripts(phase)}.items():
                check(sha(src / name) == sha(p), "Wrong local source for " + name)
            check((src / "results/complete.json").is_file(), "Incomplete local " + phase)
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
    for cmd in (["analysis6.py"], ["compatible6.py"], ["audit6.py", "--compare"]):
        print("Running", *cmd, flush=True)
        subprocess.run([sys.executable, "-B", *cmd], cwd=root / "phase6", env=env, check=True)
    if not args.fresh:
        for name in TABLES:
            compare(ROOT / "expected" / name, root / "phase6/results" / name)
    print("All checks passed.")


if __name__ == "__main__":
    main()
