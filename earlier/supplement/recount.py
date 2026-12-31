"""Offline recount of archived next-token predictions. Run with python recount.py."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXITS = ("01234567", "23456789", "JKLMNPRT")
ROOMS = ("num", "cn", "gr")
# One row per exit code, with token IDs in logical order 0..7.
BOOKS = np.array([range(15, 23), range(17, 25), [41, 42, 43, 44, 45, 47, 49, 51]])
LETTERS = np.array([BOOKS[2], [604, 710, 436, 380, 443, 387, 423, 345]])
END, ONE = 248046, 16
ARMS = ("", "_40_big", "_40_sham", "_48_pos", "_48_sham")
MATCHES = (("_40_big", "_40_sham"), ("_48_pos", "_48_sham"))
R = np.arange(256)
W = np.arange(8)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def verify_archives():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    names = {"data/bq_poll.npz"} | {f"data/bq_px_{i}.npz" for i in range(8)}
    names |= {f"data/bq_lt_{cue}_{room}_{i}.npz"
              for cue in range(2) for room in ROOMS for i in range(8)}
    for line in manifest:
        expected, name = line.split()
        check(name in names and digest(ROOT / name) == expected, f"Archive mismatch for {name}")
        names.remove(name)
    check(not names, "Incomplete archive manifest")


class Targets:
    """Reconstruct the compositional answers from P and Q before inspecting predictions."""
    def __init__(self):
        with np.load(DATA / "bq_poll.npz", allow_pickle=False) as src:
            # Exclude the first 64 discovery programs from every statistic.
            p, q, x, j, u, po, qo = (src[name][64:] for name in ("P", "Q", "x", "j", "u", "po", "qo"))
        for table in (p, q, po, qo):
            check(table.shape == (256, 8) and (np.sort(table) == W).all(), "Invalid permutation")
        check(((x != j) & (x != u) & (j != u)).all(), "Overlapping keys")
        self.x, self.j, self.u = x, j, u
        self.A = q[R[:, None], p]
        self.a, self.b, self.c = (self.A[R, key] for key in (x, j, u))
        pc = p.copy()
        pc[R, x] = p[R, j]
        pu = pc.copy()
        pu[R, u] = p[R, x]
        self.C, self.U = q[R[:, None], pc], q[R[:, None], pu]
        self.six = (W != x[:, None]) & (W != j[:, None])
        check(np.array_equal(self.C != self.U, W == u[:, None]), "C/U changed outside u")
        for table, absent in ((self.C, self.a), (self.U, self.c)):
            counts = (table[..., None] == W).sum(axis=1)
            check(np.array_equal(counts == 0, W == absent[:, None]), "Incorrect missing exit")
            check(np.array_equal(counts == 2, W == self.b[:, None]), "Incorrect repeated exit")


def read_part(name, index):
    with np.load(DATA / name, allow_pickle=False) as src:
        part = dict(src)
    check(np.array_equal(part["ix"], 64 + 32 * index + np.arange(32)), "Unexpected program order")
    check(str(part["data"]) == digest(DATA / "bq_poll.npz"), "Wrong program hash")
    return part


def decode(ids, book):
    # book is [number of accepted spellings, 8]. Out-of-set outputs stay in denominators.
    same = (ids[..., None, None] == book).any(axis=-2)
    return np.where(same.any(axis=-1), same.argmax(axis=-1), -1)


def load_main(t):
    parts = [read_part(f"bq_px_{w}.npz", w) for w in range(8)]
    grids = []
    for prefix, count in (("", 15), ("alt", 44)):
        # Prefix "alt" stores the single-query batch (including U).
        fields = ("token", "pred", "L")
        keys = parts[0][prefix + "keys"].tolist()
        check(len(set(keys)) == len(keys) == count, "Unexpected conditions")
        for z in parts:
            check(z[prefix + "keys"].tolist() == keys, "Inconsistent condition order")
            check(np.array_equal(z["book"], BOOKS), "Unexpected codebook")
        token, pred, logits = (np.concatenate([z[prefix + k] for z in parts], axis=3) for k in fields)
        shape = (3, 3, count, 256) + (() if prefix else (8,))
        check(token.shape == pred.shape == shape, "Unexpected token axes")
        check(logits.shape == shape + (8,) and np.isfinite(logits).all(), "Invalid scores")
        decoded = np.stack([decode(ids, row[None]) for ids, row in zip(token, BOOKS)])
        check(np.array_equal(decoded, pred), "Archived prediction disagrees with raw token")
        check(((pred < 0) | (pred == logits.argmax(-1))).all(), "Incorrect candidate scores")
        grids.append({k: (decoded[:, :, i], token[:, :, i], logits[:, :, i].astype(float))
                      for i, k in enumerate(keys)})
    grid, single = grids
    for key, triplet in grid.items():
        # L48 matched shams for A/C are labelled rand1 in the single-query batch.
        ref = single[key.replace("48_sham", "48_rand1")]
        for x, y in zip(triplet, ref):
            check(np.array_equal(x[:, :, R, t.x], y), f"Duplicate anchor mismatch in {key}")
    return grid, single


def count_rows(rows, labels, events):
    for outcome, hits in events.items():
        n = hits.size
        count = int(hits.sum())
        rows.append(dict(**labels, outcome=outcome, hits=count, n=n,
                         percent=round(100 * count / n, 6) if n else ""))


def strict(scores, goal):
    """Require a unique maximum, keeping ties in the denominator."""
    target = np.broadcast_to(goal, scores.shape[:-1])
    top = np.take_along_axis(scores, target[..., None], axis=-1)
    return (scores >= top).sum(axis=-1) == 1


def per_program(values):
    # All axes before the final program axis are equally weighted repeated measurements.
    return values.reshape(-1, 256).mean(axis=0)


def bootstrap_weights(family):
    # Preserve the original random number generators and their distinct sampling procedures.
    if family == "anchor":
        picks = np.random.default_rng(380296).integers(128, size=(4000, 128))
        return np.stack([np.bincount(row, minlength=128) for row in picks]) / 128
    seed, draws = (94280377, 20000) if family == "query" else (47501887, 10000)
    return np.random.default_rng(seed).multinomial(128, np.full(128, 1 / 128), draws) / 128


def paired_interval(weights, delta):
    # Reciprocal donors (0,1), (2,3), ... stay together. Each row resamples 128 whole pairs.
    by_pair = per_program(delta).reshape(128, 2).mean(axis=1)
    return np.percentile(weights @ by_pair, [2.5, 97.5, .625, 99.375])


def main_tests(grid, single, t):
    rows = []
    for family in ("anchor", "query"):
        weights = bootstrap_weights(family)
        for active, sham in MATCHES:
            obs = []
            for arm in (active, sham):
                if family == "anchor":
                    key = arm.replace("48_sham", "48_rand1")
                    a = single["A" + key][0][0] == t.a
                    c = single["C" + key][0][0] == t.a
                    obs.append({"C_missing_x": c, "A_correct_and_C_missing_x": a & c})
                else:
                    c = grid["C" + arm][0] == t.a[:, None]
                    u = single["U" + arm][0] == t.c
                    obs.append({"C_six_missing": c[:, :, t.six].reshape(3, 3, 256, 6),
                                "CU_both_missing": c[:, :, R, t.u] & u})
            for metric, a in obs[0].items():
                b = obs[1][metric]
                diff = a.astype(float) - b
                if metric == "C_six_missing":
                    diff = diff.mean(axis=-1)
                lo, hi, adj_lo, adj_hi = 100 * paired_interval(weights, diff)
                rows.append(dict(family=family, arm=active[1:], sham=sham[1:], metric=metric,
                                 active_hits=int(a.sum()), sham_hits=int(b.sum()), n=a.size,
                                 delta_pp=round(100 * diff.mean(), 6),
                                 lo95_pp=round(lo, 6), hi95_pp=round(hi, 6),
                                 lo9875_pp=round(adj_lo, 6), hi9875_pp=round(adj_hi, 6)))
    return rows


def diagnostic_rows(grid, single, t):
    rows, intervals = [], []
    weights = bootstrap_weights("ranks")
    for index, exits in enumerate(EXITS):
        by_arm = {}
        for arm in ARMS:
            A = grid["A" + arm][0][index]
            C, tok, logits = (q[index] for q in grid["C" + arm])
            U, utok, ulogits = (q[index] for q in single["U" + arm])
            at_x = A[:, R, t.x] == t.a
            missing = C == t.a[:, None]
            ranked = strict(logits, t.a[:, None])
            rank_pair = ranked[:, R, t.u] & strict(ulogits, t.c)
            paired = missing[:, R, t.u] & (U == t.c)
            ones = (tok[:, R, t.u] == ONE) & (utok == ONE)

            def six(y):
                return y[:, t.six].reshape(3, 256, 6)

            events = dict(A_x_correct=at_x, C_x_missing=missing[:, R, t.x],
                          joint_x=at_x & missing[:, R, t.x],
                          duplicate_missing=missing[:, ~t.six], six_missing=six(missing),
                          six_direct=six(C == t.C), six_outside=six(C < 0),
                          all_eight_missing=missing.all(-1), CU_missing=paired,
                          CU_direct=(C[:, R, t.u] == t.c) & (U == t.a),
                          six_strict_rank=six(ranked), CU_strict_rank=rank_pair,
                          CU_output_one_twice=ones)
            for room, sl in [("pooled", slice(None)), *zip(ROOMS, range(3))]:
                mats = {k: v[sl] for k, v in events.items()}
                mats["CU_strict_rank_given_two_ones"] = rank_pair[sl][ones[sl]]
                count_rows(rows, dict(exit_code=exits, rooms=room, arm=arm[1:] or "base"), mats)
            # Scores relative to the six distractors other than the direct and missing exits.
            direct = np.take_along_axis(logits, t.C[None, :, :, None], axis=-1)[..., 0]
            goal = np.take_along_axis(logits, t.a[None, :, None, None], axis=-1)[..., 0]
            distractors = (logits.sum(-1) - direct - goal) / 6
            by_arm[arm] = {"six_strict_rank_pp": six(ranked).mean(-1) * 100,
                           "CU_strict_rank_pp": 100.0 * rank_pair,
                           "missing_minus_six_logits": six(goal - distractors).mean(-1),
                           "direct_minus_six_logits": six(direct - distractors).mean(-1)}
        for active, sham in MATCHES:
            for metric, value in by_arm[active].items():
                diff = value - by_arm[sham][metric]
                lo, hi = paired_interval(weights, diff)[:2]
                intervals.append(dict(exit_code=exits, arm=active[1:], sham=sham[1:], metric=metric,
                                      delta=round(diff.mean(), 6), lo95=round(lo, 6), hi95=round(hi, 6)))
    return rows, intervals


def letter_results(grid, single, t):
    """Recount both prefix variants, checking the unchanged cue against the main data."""
    results = []
    replayed = 0
    for cue in (0, 1):
        chunks = {}
        for f, room in enumerate(ROOMS):
            members = {}
            for w in range(8):
                z = read_part(f"bq_lt_{cue}_{room}_{w}.npz", w)
                check(str(z["fam"]) == room and int(z["cue"]) == cue, "Wrong letter condition")
                check(np.array_equal(z["book"], LETTERS), "Unexpected letter spellings")
                ix = np.arange(w * 32, (w + 1) * 32)
                for prefix, count in (("", 7), ("alt", 11)):
                    names = z[prefix + "keys"].tolist()
                    check(len(names) == len(set(names)) == count, "Unexpected letter arms")
                    for j, key in enumerate(names):
                        ids, log = z[prefix + "token"][j], z[prefix + "L"][j].astype(float)
                        check(log.shape == ids.shape + (16,) and np.isfinite(log).all(), "Invalid letter scores")
                        if cue == 0:
                            # Compare every saved token and the first eight (bare) logits.
                            for field, data in ((1, ids), (2, log[..., :8])):
                                if key.startswith("U"):
                                    ref = single[key][field][2, f, ix]
                                elif key.startswith("C"):
                                    ref = grid[key][field][2, f, ix]
                                else:
                                    ref = grid[key][field][2, f, ix, t.x[ix]]
                                check(np.array_equal(ref, data), f"Letter replay mismatch for {key}")
                            replayed += ids.size
                        members.setdefault((key, "token"), []).append(ids)
                        members.setdefault((key, "scores"), []).append(log)
            for name, pieces in members.items():
                chunks.setdefault(name, []).append(np.concatenate(pieces))
        data = {k: np.stack(v) for k, v in chunks.items()}
        for arm in ARMS:
            name, alt = "C" + arm, "U" + arm
            token = data[name, "token"]
            answer = decode(token, LETTERS)
            other = decode(data[alt, "token"], LETTERS)
            anchor = decode(data["A" + arm, "token"], LETTERS)
            events = dict(A_x_correct=anchor == t.a, six_direct=(answer == t.C)[:, t.six],
                          six_missing=(answer == t.a[:, None])[:, t.six],
                          CU_missing=(answer[:, R, t.u] == t.a) & (other == t.c),
                          six_end_token=(token == END)[:, t.six],
                          six_valid=(answer >= 0)[:, t.six],
                          six_with_space=np.isin(token[:, t.six], LETTERS[1]))
            
            def variants(key):
                bare, spaced = np.split(data[key, "scores"], 2, axis=-1)
                return bare, spaced, np.logaddexp(bare, spaced)

            for tag, L, L2 in zip(("bare", "spaced", "merged"), variants(name), variants(alt)):
                rank = strict(L, t.a[:, None])
                events[f"six_strict_{tag}"] = rank[:, t.six]
                events[f"CU_strict_{tag}"] = rank[:, R, t.u] & strict(L2, t.c)
            for room, sl in [("pooled", slice(None)), *zip(ROOMS, range(3))]:
                ids = dict(cue=("space", "colon")[cue], rooms=room, arm=arm[1:] or "base")
                count_rows(results, ids, {k: v[sl] for k, v in events.items()})
    check(replayed == 51456, "Unexpected number of repeated next-token predictions")
    return results


def write_csv(filename, rows):
    with (ROOT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    verify_archives()
    targets = Targets()
    grid, single = load_main(targets)
    tests = main_tests(grid, single, targets)
    outcomes, scores = diagnostic_rows(grid, single, targets)
    letters = letter_results(grid, single, targets)
    write_csv("primary.csv", tests)
    write_csv("outcomes.csv", outcomes)
    write_csv("rank_contrasts.csv", scores)
    write_csv("letters.csv", letters)
    print("All archive, scoring and duplicate-prediction checks passed.")
    print("Active / matched sham / total, difference and 98.75% interval in percentage points")
    for row in tests:
        print("{family:6} {arm} {metric:25} {active_hits:4} / {sham_hits} / {n:5}  "
              "{delta_pp:6.2f} [{lo9875_pp:6.2f}, {hi9875_pp:6.2f}]".format(**row))
    for row in outcomes:
        if (row["exit_code"] == EXITS[1] and row["rooms"] == "pooled"
                and row["arm"] == "40_big" and row["outcome"] == "CU_strict_rank_given_two_ones"):
            print("Exploratory 2-9, L40, both outputs 1, strict rank success {hits}/{n}".format(**row))


if __name__ == "__main__":
    main()
