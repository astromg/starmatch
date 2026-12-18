"""Experiment D: scale pyramid - start with features at the scale of the whole image, then go down.

The feature radius follows from the number of stars used: R = 0.5 * sqrt(10 / density), so with
n field stars R ~ 0.5 * side * sqrt(10 / n):  10 stars -> whole image (level 0), 40 -> 1/2 (level 1),
160 -> 1/4, 640 -> 1/8. Large scale = only the brightest stars, small scale = deeper.

pyramid: levels with 10 * 4^L field stars (the reference gets the same depth: n_field / area ratio),
         stop at the first accepted solution; triangles as the last resort (as now).
Compared with the current engine (base: 400 reference stars, then 800, 1600, triangles) and with the
reference tiling (tiles).
"""

import time

import numpy as np
from benchmark import correct, make
from common import PAIRS, load_pair, true_partner
from variants import match_tiled

import starmatch.core as core
from starmatch.core import MatchError

LEVELS = (10, 40, 160, 640)  # field stars per level


def match_pyramid(ref, fld, pixscale, levels=LEVELS, **kw):
    ratio = core.area_ratio(ref, fld, pixscale)
    for n_fld in levels:
        nb = int(np.clip(n_fld / ratio, 10, len(ref.x)))
        try:
            return core.match(ref, fld, pixscale, nb_use=nb, max_nb_use=nb, method="features", **kw)
        except MatchError:
            if n_fld >= len(fld.x) and nb >= len(ref.x):
                break
    return core.match(ref, fld, pixscale, method="triangles", **kw)


METHODS = {"base": core.match, "tiles": match_tiled, "pyramid": match_pyramid}
SCENARIOS = [
    "full",
    "small 1/16",
    "small 1/36",
    "few 10",
    "few 8",
    "few 6",
    "overlap 25%",
    "overlap 10%",
    "Gaia-like",
    "Gaia-like small+sat",
    "Gaia-like few 12",
]


def run(trials=20):
    rng = np.random.default_rng(42)
    data = {}
    for name in PAIRS:
        ref, fld, ps, truth = load_pair(name)
        data[name] = (ref, fld, ps, true_partner(ref, fld, truth), core.match(ref, fld, ps).transform.field_to_ref)
    print(f"{'scenario':22s}" + "".join(f"{m:>16s}" for m in METHODS) + "    cells: success [median ms]")
    total = {m: 0 for m in METHODS}
    n_all = 0
    for sc in SCENARIOS:
        cases = [
            (ps, partner, *make(sc, ref, fld, inv, rng))
            for ref, fld, ps, partner, inv in data.values()
            for _ in range(trials)
        ]
        n_all += len(cases)
        row = f"{sc:22s}"
        for m, f in METHODS.items():
            ok, tt = 0, []
            for ps, partner, r, fl, ri, fi in cases:
                t0 = time.perf_counter()
                try:
                    ok += correct(f(r, fl, ps), partner, ri, fi) >= 0.8
                except MatchError:
                    pass
                tt.append(1000 * (time.perf_counter() - t0))
            total[m] += ok
            row += f"{100 * ok / len(cases):8.0f}% [{np.median(tt):4.0f}]"
        print(row, flush=True)
    print(f"{'TOTAL':22s}" + "".join(f"{total[m]:>10d}/{n_all:<5d}" for m in METHODS))

    lists = [data["SOFI J-J (3 d)"][0], data["SMC K-K (5 yr)"][0], data["SMC K-K (5 yr)"][1]]
    fp, tt = {m: 0 for m in METHODS}, {m: [] for m in METHODS}
    n = 0
    for sc in ("full", "small 1/16", "small 1/36", "few 10", "Gaia-like", "Gaia-like few 12"):
        for a, b in ((0, 1), (1, 0), (0, 2)):
            for _ in range(trials):
                r, fl, _, _ = make(sc, lists[a], lists[b], lambda x, y: (x, y), rng)
                n += 1
                for m, f in METHODS.items():
                    t0 = time.perf_counter()
                    try:
                        f(r, fl, 1.0)
                        fp[m] += 1
                    except MatchError:
                        pass
                    tt[m].append(1000 * (time.perf_counter() - t0))
    print(f"{'FALSE matches':22s}" + "".join(f"{fp[m]:>7d}/{n:<4d}[{np.median(tt[m]):4.0f}]" for m in METHODS))


if __name__ == "__main__":
    run()
