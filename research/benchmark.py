"""Hard benchmark: real pairs with controlled degradations, plus unrelated pairs for false matches.

Every trial: random rotation of the field, random position of crops. Success = a solution whose
matched pairs are >= 80% the true pairs (ground truth from the full match). On unrelated pairs every
accepted solution is a false match.

Run:  python benchmark.py [trials_per_pair]       (results also saved to benchmark_results.txt)
"""

import sys
import time

import numpy as np
from common import PAIRS, load_pair, true_partner
from variants import VARIANTS, match_with

from starmatch.core import MatchError
from starmatch.engine import Stars as Catalog  # pixel lists as numpy arrays

# ----------------------------------------------------------------- degradations


def subset(cat, keep):
    keep = np.asarray(keep)
    return Catalog(cat.x[keep], cat.y[keep], cat.mag[keep]), keep


def rotate(cat, rng):
    a = rng.uniform(0, 2 * np.pi)
    cx, cy = np.median(cat.x), np.median(cat.y)
    x, y = cat.x - cx, cat.y - cy
    return Catalog(cx + x * np.cos(a) - y * np.sin(a), cy + x * np.sin(a) + y * np.cos(a), cat.mag)


def window(x, y, x0, y0, side):
    return np.nonzero((x >= x0) & (x < x0 + side) & (y >= y0) & (y < y0 + side))[0]


def random_crop(cat, fraction, rng):
    """Indices of stars in a random square with ``fraction`` of the (bounding box) area."""
    side = np.sqrt(fraction) * min(np.ptp(cat.x), np.ptp(cat.y))
    x0 = rng.uniform(cat.x.min(), cat.x.max() - side)
    y0 = rng.uniform(cat.y.min(), cat.y.max() - side)
    return window(cat.x, cat.y, x0, y0, side)


def colour_noise(mag, rng, sigma=0.15, tail=0.25, tail_sigma=1.0):
    """Non-Gaussian magnitude difference (different band): core + a fraction with large colour terms."""
    return mag + rng.normal(0, sigma, len(mag)) + (rng.random(len(mag)) < tail) * rng.normal(0, tail_sigma, len(mag))


def saturate(mag, x, y, rng, n=5):
    """The n brightest stars get the same magnitude (saturated) and noisier positions."""
    o = np.argsort(mag)[:n]
    mag, x, y = mag.copy(), x.copy(), y.copy()
    mag[o] = mag[o].max()
    x[o] += rng.normal(0, 0.5, n)
    y[o] += rng.normal(0, 0.5, n)
    return mag, x, y


def make(scenario, ref, fld, truth_inv, rng):
    """Degraded (ref, field) and index arrays into the original catalogues."""
    ri, fi = np.arange(len(ref.x)), np.arange(len(fld.x))
    fx, fy, fm = fld.x, fld.y, fld.mag
    if scenario == "full":
        pass
    elif scenario == "small 1/16":
        fi = random_crop(fld, 1 / 16, rng)
    elif scenario == "small 1/36":
        fi = random_crop(fld, 1 / 36, rng)
    elif scenario.startswith("few "):  # small field with only n stars
        n = int(scenario.split()[1])
        fi = random_crop(fld, 1 / 9, rng)
        fi = fi[np.argsort(fm[fi])[:n]]
    elif scenario.startswith("overlap"):  # two windows of equal size sharing a fraction f
        f = float(scenario.split()[1].rstrip("%")) / 100
        rx, ry = truth_inv(fx, fy)  # field stars in reference pixels
        x0, x1 = max(rx.min(), ref.x.min()), min(rx.max(), ref.x.max())
        y0, y1 = max(ry.min(), ref.y.min()), min(ry.max(), ref.y.max())
        side = min(x1 - x0, y1 - y0) / (2 - f)
        shift = (1 - f) * side
        wx, wy = x0 + rng.uniform(0, max(x1 - x0 - side - shift, 0)), y0 + rng.uniform(0, max(y1 - y0 - side, 0))
        ri = window(ref.x, ref.y, wx, wy, side)
        fi = window(rx, ry, wx + shift, wy, side)
    elif scenario.startswith("Gaia-like"):  # shallow, incomplete reference + colour terms
        ri = np.argsort(ref.mag)[: len(ref.mag) // 4]
        ri = ri[rng.random(len(ri)) > 0.1]
        fm = colour_noise(fm, rng)
        if "small" in scenario:
            fi = random_crop(fld, 1 / 9, rng)
            fm, fx, fy = saturate(fm, fx, fy, rng)
        if "few" in scenario:
            fi = random_crop(fld, 1 / 9, rng)
            fi = fi[np.argsort(fm[fi])[:12]]
    else:
        raise ValueError(scenario)
    r = Catalog(ref.x[ri], ref.y[ri], ref.mag[ri])
    f = rotate(Catalog(fx[fi], fy[fi], fm[fi]), rng)
    return r, f, ri, fi


SCENARIOS = [
    "full",
    "small 1/16",
    "small 1/36",
    "few 15",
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
FP_SCENARIOS = ["full", "small 1/16", "few 15", "Gaia-like"]


# ----------------------------------------------------------------- running


def correct(result, partner, ri, fi):
    """Fraction of matched pairs that are true pairs (indices back in the original catalogues)."""
    return np.mean(partner[ri[result.ref_idx]] == fi[result.field_idx])


def run(trials):
    rng = np.random.default_rng(42)
    data = {}
    for name in PAIRS:
        ref, fld, pixscale, truth = load_pair(name)
        from starmatch import match

        inv = match(ref, fld, pixscale).transform.field_to_ref
        data[name] = (ref, fld, pixscale, true_partner(ref, fld, truth), inv)

    # same random cases for all variants
    cases = []
    for sc in SCENARIOS:
        for name, (ref, fld, ps, partner, inv) in data.items():
            for _ in range(trials):
                cases.append((sc, name, ps, partner, *make(sc, ref, fld, inv, rng)))
    unrelated = [("CEP02 J", "SMC K"), ("SMC K", "CEP02 J"), ("CEP02 J", "SMC K 2")]
    lists = {
        "CEP02 J": data["SOFI J-J (3 d)"][0],
        "SMC K": data["SMC K-K (5 yr)"][0],
        "SMC K 2": data["SMC K-K (5 yr)"][1],
    }
    fp_cases = []
    for sc in FP_SCENARIOS:
        for a, b in unrelated:
            for _ in range(trials):
                r, f, _, _ = make(sc, lists[a], lists[b], lambda x, y: (x, y), rng)
                fp_cases.append((sc, r, f))

    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out(f"trials per pair and scenario: {trials} (x {len(PAIRS)} pairs); cells: success %  [median time ms]")
    out(f"{'scenario':22s}" + "".join(f"{v:>17s}" for v in VARIANTS))
    totals = {v: [0, 0.0] for v in VARIANTS}
    for sc in SCENARIOS:
        row = f"{sc:22s}"
        sel = [c for c in cases if c[0] == sc]
        for v in VARIANTS:
            ok, times = 0, []
            for _, _name, ps, partner, r, f, ri, fi in sel:
                t0 = time.perf_counter()
                try:
                    res = match_with(v, r, f, ps)
                    ok += correct(res, partner, ri, fi) >= 0.8
                except MatchError:
                    pass
                times.append(1000 * (time.perf_counter() - t0))
            totals[v][0] += ok
            totals[v][1] += sum(times)
            row += f"{100 * ok / len(sel):9.0f}% [{np.median(times):4.0f}]"
        out(row)
    out(f"{'TOTAL solved':22s}" + "".join(f"{totals[v][0]:>9d}/{len(cases):<4d}   " for v in VARIANTS))
    out(f"{'total time [s]':22s}" + "".join(f"{totals[v][1] / 1000:>14.1f}   " for v in VARIANTS))

    row = f"{'FALSE matches':22s}"
    for v in VARIANTS:
        fp, times = 0, []
        for _sc, r, f in fp_cases:
            t0 = time.perf_counter()
            try:
                match_with(v, r, f, 1.0)
                fp += 1
            except MatchError:
                pass
            times.append(1000 * (time.perf_counter() - t0))
        row += f"{fp:>6d}/{len(fp_cases):<3d}[{np.median(times):4.0f}]"
    out(row)
    with open("benchmark_results.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
