"""Offline CPU checks for the archives published with release v1.0.0."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
JOBS = {"earlier": "replication.zip", "phase7": "phase7-replication.zip",
        "phase8": "phase8-replication.zip"}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(folder, *args, capture=False):
    print(f"[{folder.name}] {' '.join(map(str, args))}", flush=True)
    proc = subprocess.run([sys.executable, "-X", "utf8", "-B", *map(str, args)],
                          cwd=folder, check=True, encoding="utf-8",
                          stdout=subprocess.PIPE if capture else None)
    return proc.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "main", "all"], nargs="?", default="main")
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--work", type=Path, default=HERE / "work",
                        help="New directory for extracted files and outputs")
    args = parser.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise SystemExit("Run with Python assertions enabled.")
    assets = args.assets.resolve()
    out = args.work.resolve()
    expected = {n: h for h, n in (s.split() for s in
                (HERE / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines())}
    for name, filename in JOBS.items():
        if name == "earlier" and args.mode == "main":
            continue
        archive = assets / filename
        if not archive.is_file() or digest(archive) != expected[filename]:
            raise SystemExit(f"Missing or mismatched release file: {archive}")
        with ZipFile(archive) as z:
            for f in (HERE / name).rglob("*"):
                if f.suffix in {".py", ".sh", ".md"}:
                    key = f.relative_to(HERE / name).as_posix()
                    if f.read_bytes() != z.read(key):
                        raise SystemExit(f"Source differs from pinned snapshot: {f}")
        print(f"Verified {filename} and tracked source files.", flush=True)
    if args.mode == "check":
        return
    if out.exists():
        raise SystemExit("Choose a fresh directory with --work to preserve previous results.")
    out.mkdir(parents=True)
    if args.mode == "all":
        for name, commands in [("earlier", ["restore.py", "verify.py", "check_layouts.py"]),
                               ("phase7", ["verify7.py"])]:
            with ZipFile(assets / JOBS[name]) as z:
                z.extractall(out / name)
            for command in commands:
                run(out / name, command)
    analysis = out / "analysis"
    shutil.copytree(HERE / "analysis", analysis, ignore=shutil.ignore_patterns(
        "__pycache__", "figures", "phase8", "*.zip"))
    phase8 = analysis / "phase8"
    with ZipFile(assets / JOBS["phase8"]) as z:
        z.extractall(phase8)
    run(phase8, "verify8.py")
    run(phase8, "combine8.py")
    run(analysis, "gen_rotation_supp.py", "--old", assets / JOBS["phase7"],
        "--new", assets / JOBS["phase8"], "--check")
    for script in ["margin_check.py", "nn4_stats.py"]:
        run(analysis, script, "--root", "phase8/results", "--check")
    tables = run(analysis, "tables4.py", "phase8/results", capture=True)
    if tables != (analysis / "main-tables.tex").read_text(encoding="utf-8"):
        raise SystemExit("Rebuilt tables differ from the saved tables.")
    (analysis / "recomputed-tables.tex").write_text(tables, encoding="utf-8")
    run(analysis, "figures4.py", "phase8/results")
    print(f"PASS. See {analysis} for tables, figures and supplementary calculations.")


if __name__ == "__main__":
    main()
