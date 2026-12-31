"""CPU recount of archived evidence. No network, model inference or GPU."""
import os
import subprocess
import sys
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if not __debug__ or env.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run without optimization so all assertions are checked.")
    for program in ("singleentry.py", "tied/reproduce.py", "order5.py", "paired_bounds.py", "position5.py", "tied_tables.py", "prepare_order6.py", "order6/verify.py", "order6_tables.py", "fixed/reproduce.py", "crossed.py", "ungated.py", "fresh_tables.py", "paired/reproduce.py", "cycles/reproduce.py", "bounds.py", "inputs.py", "recount.py", "checks.py", "check_tables.py"):
        script = root/"supplement"/program
        print("\nRunning", program, flush=True)
        subprocess.run([sys.executable, "-B", str(script)], check=True,
                       env=env, cwd=script.parent)
    print("\nAll checks passed.")

if __name__ == "__main__":
    main()
