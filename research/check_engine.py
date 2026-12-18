"""Check of the new engine (scale pyramid + tiles + convergent refinement) against the old schedule
(nb_use 400 -> 800 -> 1600, no tiles) on the hard benchmark scenarios and unrelated pairs."""

import time

import numpy as np
from benchmark import correct, make
from common import PAIRS, load_pair, true_partner

from starmatch import match
from starmatch.core import MatchError

METHODS = {"old schedule": dict(nb_use=400, tiles=False), "new engine": {}}
SCENARIOS = [
    "full",
    "small 1/16",
    "small 1/36",
    "few 10",
    "few 8",
    "few 6",
    "overlap 50%",
    "overlap 25%",
    "overlap 10%",
    "Gaia-like",
    "Gaia-like small+sat",
    "Gaia-like few 12",
]


def run(trials=20):
    rng = np.random.default_rng(42)
    data = []
    for name in PAIRS:
        ref, fld, ps, truth = load_pair(name)
        data.append((ref, fld, ps, true_partner(ref, fld, truth), match(ref, fld, ps).transform.field_to_ref))
    print(f"{'scenario':22s}" + "".join(f"{m:>18s}" for m in METHODS) + "   success [median ms]")
    tot, n = {m: 0 for m in METHODS}, 0
    for sc in SCENARIOS:
        cases = [(ps, pt, *make(sc, r, f, inv, rng)) for r, f, ps, pt, inv in data for _ in range(trials)]
        n += len(cases)
        row = f"{sc:22s}"
        for m, kw in METHODS.items():
            ok, tt = 0, []
            for ps, pt, r, f, ri, fi in cases:
                t0 = time.perf_counter()
                try:
                    ok += correct(match(r, f, ps, **kw), pt, ri, fi) >= 0.8
                except MatchError:
                    pass
                tt.append(1000 * (time.perf_counter() - t0))
            tot[m] += ok
            row += f"{100 * ok / len(cases):10.0f}% [{np.median(tt):4.0f}]"
        print(row, flush=True)
    print(f"{'TOTAL':22s}" + "".join(f"{tot[m]:>12d}/{n:<5d}" for m in METHODS))
    lists = [data[0][0], data[2][0], data[2][1]]
    fp, tt, n = {m: 0 for m in METHODS}, {m: [] for m in METHODS}, 0
    for sc in ("full", "small 1/16", "small 1/36", "few 10", "few 6", "Gaia-like", "Gaia-like few 12"):
        for a, b in ((0, 1), (1, 0), (0, 2)):
            for _ in range(trials):
                r, f, _, _ = make(sc, lists[a], lists[b], lambda x, y: (x, y), rng)
                n += 1
                for m, kw in METHODS.items():
                    t0 = time.perf_counter()
                    try:
                        match(r, f, 1.0, **kw)
                        fp[m] += 1
                    except MatchError:
                        pass
                    tt[m].append(1000 * (time.perf_counter() - t0))
    print(f"{'FALSE matches':22s}" + "".join(f"{fp[m]:>9d}/{n:<4d}[{np.median(tt[m]):4.0f}]" for m in METHODS))
    print(f"{'  max rejection time':22s}" + "".join(f"{max(tt[m]):>14.0f} ms   " for m in METHODS))


if __name__ == "__main__":
    run()
