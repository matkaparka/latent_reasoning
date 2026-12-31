"""Independent count of the four shared-rule layouts, using archived winner IDs.

After restore.py, run python -B check_layouts.py in the extraction directory.
Code here does not import any of the study analyses. The original CSVs serve
only as comparisons after counting. No model is loaded.
"""
from collections import defaultdict
import csv
from pathlib import Path
import math

import numpy as np


ROOT = Path(__file__).resolve().parent / "supplement"
ORDER = ROOT / "order6"
BLOCKS = {"q27": 51, "q4": 24, "l8": 16}
# File source, index, order name. The two same-order conditions come from
# one inference run. The other run provides only the two crossed conditions.
CELLS = (
    (ROOT / "tied" / "data" / "patch", 0, "00"),
    (ORDER / "phase6" / "results" / "patch", 0, "01"),
    (ORDER / "phase6" / "results" / "patch", 1, "10"),
    (ROOT / "tied" / "data" / "patch", 2, "11"),
)


def check(value, diagnostic):
    if not value:
        raise ValueError(diagnostic)


def tally(model, folder, order_index, cell):
    match = opposite = clean = transfers = units = 0
    coherent_per_program = defaultdict(int)
    for batch in range(3):
        for family in ("num", "cn", "gr"):
            filename = folder / f"{model}_{batch}_{family}.npz"
            with np.load(filename, allow_pickle=False) as f:
                check(int(f["layers"][order_index]) == BLOCKS[model], filename)
                if cell in ("01", "10"):
                    check(tuple(f["cross_order"]) == ("PQ_to_QP", "QP_to_PQ"), filename)
                donor = list(f["donors"])
                rec = list(f["recipients"])
                bare = f["bare"]
                answer, plus, minus, one, two = [
                    bare[f[key]] for key in ("a", "b", "c", "d1", "d2")
                ]
                winner = f["Y_token"][order_index]
            check(winner.shape == (len(rec), len(donor), 256), filename)
            for i in range(256):
                units += 1
                clean += int(winner[rec.index("A"), donor.index("A"), i] == answer[i])
                checks = []
                for d, matched, other, old in (
                    ("tiePlus", "t", "w", plus[i]),
                    ("tieMinus", "w", "t", minus[i]),
                ):
                    response = dict(zip(rec, winner[:, donor.index(d), i]))
                    checks.append(response["A"] == old)
                    for tag, replacement in (("d1", one[i]), ("d2", two[i])):
                        transfers += 1
                        hit = response[f"{tag}_{matched}"] == replacement
                        counter = response[f"{tag}_{other}"]
                        match += int(hit)
                        opposite += int(counter == replacement)
                        checks.extend((hit, counter == old, response[f"{tag}_o"] == old))
                check(len(checks) == 14, filename)
                coherent_per_program[batch, i] += int(all(checks))
    check((transfers, units, len(coherent_per_program)) == (9216, 2304, 768), cell)
    return dict(
        n=transfers, units=units, n42=len(coherent_per_program),
        target=match, opposite=opposite, X_pp=100 * (match - opposite) / transfers,
        coherent14=sum(coherent_per_program.values()),
        coherent42=sum(count == 3 for count in coherent_per_program.values()),
        same_task_pct=100 * clean / units,
    )


def read_reference(name):
    with (ORDER / "expected" / name).open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def primary(r):
    return (r["donor"], r["family"], r["sample"], r["edit"]) == (
        "tie", "pooled", "all", "novel"
    )


def compare(name, actual, expected):
    check(math.isclose(actual, float(expected), abs_tol=1e-10, rel_tol=0.0),
          f"{name} differs: {actual} vs {expected}")


def main():
    counts = {(model, cell): tally(model, folder, i, cell)
              for model in BLOCKS for folder, i, cell in CELLS}
    published = {(r["model"], r["cell"]): r
                 for r in read_reference("cells6.csv") if primary(r)}
    preservation = {(r["model"], r["cell"]): r["percent"]
                    for r in read_reference("compatible6.csv")
                    if r["sample"] == "all" and r["measure"] == "original_correct"}
    effects = {(r["model"], r["contrast"]): r["mean"]
               for r in read_reference("effects6.csv") if primary(r)
               and r["measure"] == "X_pp"
               and r["contrast"] in ("donor", "recipient", "interaction")}
    check(counts.keys() == published.keys() == preservation.keys(), "cell coverage")
    check(len(counts) == 12 and len(effects) == 9, "contrast coverage")
    print("model order    X_pp   match  opposite   14/2304  42/768  same_task_pct")
    for key, row in counts.items():
        for name, value in row.items():
            ref = preservation[key] if name == "same_task_pct" else published[key][name]
            compare((key, name), value, ref)
        print(f"{key[0]:5} {key[1]:>4} {row['X_pp']:8.3f} {row['target']:7} "
              f"{row['opposite']:9} {row['coherent14']:9} {row['coherent42']:7} "
              f"{row['same_task_pct']:14.3f}")
    for model in BLOCKS:
        a, b, c, d = (counts[model, k]["X_pp"] for k in ("00", "01", "10", "11"))
        for term, value in (("donor", ((c-a)+(d-b))/2),
                            ("recipient", ((b-a)+(d-c))/2),
                            ("interaction", (d-c)-(b-a))):
            compare((model, term), value, effects[model, term])
    print("Matched 12 cells and nine paired point contrasts from the raw winners.")


if __name__ == "__main__":
    main()
