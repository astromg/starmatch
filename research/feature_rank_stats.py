"""Rank shifts in local features: how often element i of a field feature agrees with element i+d of the
reference feature, for true feature pairs and for random ones (synthetic data, research/synthetic.py).
Gives the weights log(p_true(d) / p_random(d)) used by the weighted comparison in research/engine_variants.py.

Run:  python research/feature_rank_stats.py [cases]
"""

import sys

import numpy as np

sys.path.insert(0, "research")
from synthetic import SCENARIOS, simulate  # noqa: E402

from starmatch.engine import star_pattern  # noqa: E402

SHIFTS = (0, 1, -1, 2, -2, 3, -3)  # tried in this order, the first agreeing one counts
ERR = 0.03
RANDOM_PER_TRUE = 30


def shifts(f1, f2, err=ERR):
    """Shift |d| of the first agreeing element of f2 for each element of f1 (-1: none)."""
    x1, y1, x2, y2 = f1["axis0"], f1["axis1"], f2["axis0"], f2["axis1"]
    n = min(len(x1), len(x2))
    out = []
    for i in range(n):
        d_found = -1
        for d in SHIFTS:
            j = i + d
            if 0 <= j < n and abs(x1[i] - x2[j]) < err and abs(y1[i] - y2[j]) < err:
                d_found = abs(d)
                break
        out.append(d_found)
    return out


def positions(f1, f2, err=ERR, max_shift=1):
    """1/0 per element of f1: agrees with element i, i+-1 (... max_shift) of f2."""
    x1, y1, x2, y2 = f1["axis0"], f1["axis1"], f2["axis0"], f2["axis1"]
    n = min(len(x1), len(x2))
    out = []
    for i in range(n):
        hit = 0
        for d in range(-max_shift, max_shift + 1):
            j = i + d
            if 0 <= j < n and abs(x1[i] - x2[j]) < err and abs(y1[i] - y2[j]) < err:
                hit = 1
                break
        out.append(hit)
    return out


def main():
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rng_pick = np.random.default_rng(0)
    for name in ("2", "12", "14"):
        k, sc = next((k, s) for k, s in enumerate(SCENARIOS) if s.name.split()[0] == name)
        for n_feat in (8, 20):
            true_d, rand_d, axis_ok, n_true = [], [], 0, 0
            true_pos = np.zeros((2, n_feat))  # hits, trials per position
            rand_pos = np.zeros((2, n_feat))
            for t in range(cases):
                ref, fld, p, _ = simulate(sc, np.random.default_rng([k, t]))
                ref.sort("mag")
                fld.sort("mag")
                rx, ry, fx, fy = (np.asarray(c, float) for c in (ref["x"], ref["y"], fld["x"], fld["y"]))
                rows = {s: j for j, s in enumerate(np.asarray(ref["sky"]))}
                rsky, fsky = np.asarray(ref["sky"]), np.asarray(fld["sky"])
                radius0 = max(np.ptp(fx), np.ptp(fy)) / 2
                for fs in (1, 2):
                    R = radius0 / fs
                    for fi in range(min(20, len(fx))):
                        ri = rows.get(fsky[fi])
                        if ri is None:
                            continue
                        ff = star_pattern(fx, fy, fx[fi], fy[fi], R, n=n_feat)
                        rf = star_pattern(rx, ry, rx[ri], ry[ri], R * p, n=n_feat)
                        if len(ff["idx"]) == 0 or len(rf["idx"]) == 0:
                            continue
                        n_true += 1
                        if fsky[ff["idx"][0]] != rsky[rf["idx"][0]]:  # another axis star: another feature
                            continue
                        axis_ok += 1
                        true_d += shifts(ff, rf)
                        h = positions(ff, rf)
                        true_pos[0, :len(h)] += h
                        true_pos[1, :len(h)] += 1
                        for rj in rng_pick.integers(len(rx), size=RANDOM_PER_TRUE):  # random reference stars
                            rr = star_pattern(rx, ry, rx[rj], ry[rj], R * p, n=n_feat)
                            if len(rr["idx"]):
                                rand_d += shifts(ff, rr)
                                h = positions(ff, rr)
                                rand_pos[0, :len(h)] += h
                                rand_pos[1, :len(h)] += 1
            td, rd = np.array(true_d), np.array(rand_d)
            pt = [np.mean(td == d) for d in range(4)]
            pr = [np.mean(rd == d) for d in range(4)]
            w = [np.log(a / b) if a > 0 and b > 0 else float("nan") for a, b in zip(pt, pr)]
            print(f"{sc.name:26s} n={n_feat:2d}: same axis star {axis_ok / max(n_true, 1):.0%} | "
                  + " | ".join(f"d={d}: true {pt[d]:.1%} random {pr[d]:.2%} w {w[d]:.2f}" for d in range(4))
                  + f" | none: true {np.mean(td == -1):.0%}", flush=True)
            pt = true_pos[0] / np.maximum(true_pos[1], 1)
            pr = (rand_pos[0] + 0.5) / (rand_pos[1] + 1)  # +0.5: no zero
            w = np.log(pt / pr)
            print("    position (+-1):  " + " ".join(f"{i + 1:>5d}" for i in range(n_feat)))
            print("    p true          " + " ".join(f"{v:5.0%}" for v in pt))
            print("    p random        " + " ".join(f"{v:5.2%}" for v in pr))
            print("    weight / w[0]   " + " ".join(f"{v / w[0]:5.2f}" for v in w), flush=True)


if __name__ == "__main__":
    main()
