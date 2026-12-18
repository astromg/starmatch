"""Experiment E: how many neighbours per feature, and what happens in a globular cluster?

Part 1: nbStarsRadius (mean number of stars in the feature circle; ~0.8 of it are neighbours) on the
        hard benchmark scenarios.
Part 2: synthetic globular cluster - Plummer profile on a uniform field background, luminosity function
        N(<m) ~ 10^(0.35 m). Two images of the same stars with different seeing: stars closer than ~1
        FWHM blend into one (flux sum, flux-weighted position), so the core looks different in each
        image; random 5% losses; field rotated and shifted. The global feature radius (from the mean
        density) is compared with a *local* radius: distance to the 8th nearest neighbour of each star
        (every feature has ~8 neighbours, in the core and in the outskirts).
"""

import time
from contextlib import contextmanager

import numpy as np
from benchmark import correct, make
from common import PAIRS, load_pair, true_partner

import starmatch.core as core
import starmatch.engine as engine
from starmatch.core import MatchError
from starmatch.engine import Stars as Catalog  # pixel lists as numpy arrays

BASE_LOCAL_FEATURES = engine.local_features


@contextmanager
def local_radius(k=8):
    """Feature radius per star = distance to its k-th nearest neighbour (in the same list)."""

    def lf(star_x, star_y, all_x, all_y, radius, axis=0, kmax=32):
        d = np.hypot(star_x[:, None] - all_x[None, :], star_y[:, None] - all_y[None, :])
        rk = np.sort(d, axis=1)[:, min(k, d.shape[1] - 1)] * 1.0001  # column 0 = the star itself
        return BASE_LOCAL_FEATURES(star_x, star_y, all_x, all_y, rk[:, None], axis, kmax)

    engine.local_features = lf
    try:
        yield
    finally:
        engine.local_features = BASE_LOCAL_FEATURES


def run_match(variant, ref, fld, ps, **kw):
    if variant.startswith("nb"):
        return core.match(ref, fld, ps, nbStarsRadius=float(variant[2:]), **kw)
    if variant == "local":
        with local_radius():
            return core.match(ref, fld, ps, **kw)
    return core.match(ref, fld, ps, **kw)


# ------------------------------------------------------------------ part 1


def part1(trials=10):
    rng = np.random.default_rng(42)
    variants = ["nb5", "nb10", "nb20", "nb40", "local"]
    scenarios = ["full", "small 1/16", "few 10", "few 6", "overlap 10%", "Gaia-like", "Gaia-like few 12"]
    data = []
    for name in PAIRS:
        ref, fld, ps, truth = load_pair(name)
        data.append((ref, fld, ps, true_partner(ref, fld, truth), core.match(ref, fld, ps).transform.field_to_ref))
    print("Part 1: mean stars in the feature circle (nb10 = current) and local radius; success [median ms]")
    print(f"{'scenario':20s}" + "".join(f"{v:>14s}" for v in variants))
    tot = {v: 0 for v in variants}
    n = 0
    for sc in scenarios:
        cases = [(ps, pt, *make(sc, r, f, inv, rng)) for r, f, ps, pt, inv in data for _ in range(trials)]
        n += len(cases)
        row = f"{sc:20s}"
        for v in variants:
            ok, tt = 0, []
            for ps, pt, r, f, ri, fi in cases:
                t0 = time.perf_counter()
                try:
                    ok += correct(run_match(v, r, f, ps), pt, ri, fi) >= 0.8
                except MatchError:
                    pass
                tt.append(1000 * (time.perf_counter() - t0))
            tot[v] += ok
            row += f"{100 * ok / len(cases):7.0f}% [{np.median(tt):3.0f}]"
        print(row, flush=True)
    print(f"{'TOTAL':20s}" + "".join(f"{tot[v]:>9d}/{n:<4d}" for v in variants))


# ------------------------------------------------------------------ part 2


def cluster(rng, n_cluster, a, n_field=1500, size=2048, centre=(1024, 1024)):
    """True star positions and magnitudes: Plummer sphere (projected, scale a) + uniform background."""
    u = rng.random(n_cluster)
    r = a * np.sqrt(u / (1 - u))  # projected Plummer: N(<R) = R^2 / (R^2 + a^2)
    phi = rng.uniform(0, 2 * np.pi, n_cluster)
    x = np.r_[centre[0] + r * np.cos(phi), rng.uniform(0, size, n_field)]
    y = np.r_[centre[1] + r * np.sin(phi), rng.uniform(0, size, n_field)]
    m = 21 + np.log10(rng.random(len(x))) / 0.35
    keep = (x > 0) & (x < size) & (y > 0) & (y < size)
    return x[keep], y[keep], m[keep]


def observe(x, y, m, fwhm, rng, limit=21):
    """Detected list: blend stars within ~fwhm (brightest first absorbs the fainter), 5% random losses.

    Returns the catalogue and, for each detection, the index of the true star it is named after.
    """
    order = np.argsort(m)
    flux = 10 ** (-0.4 * m)
    taken = np.zeros(len(x), bool)
    cell = {}
    gx, gy = np.floor(x / fwhm).astype(int), np.floor(y / fwhm).astype(int)
    for i in range(len(x)):
        cell.setdefault((gx[i], gy[i]), []).append(i)
    out = []
    for i in order:
        if taken[i]:
            continue
        group = [
            j
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for j in cell.get((gx[i] + dx, gy[i] + dy), ())
            if not taken[j] and np.hypot(x[j] - x[i], y[j] - y[i]) < fwhm
        ]
        taken[group] = True
        f = flux[group]
        out.append((np.sum(x[group] * f) / f.sum(), np.sum(y[group] * f) / f.sum(), -2.5 * np.log10(f.sum()), i))
    xo, yo, mo, src = map(np.array, zip(*out))
    keep = (mo < limit) & (rng.random(len(mo)) > 0.05)
    xo, yo = xo + rng.normal(0, 0.05 * fwhm, len(xo)), yo + rng.normal(0, 0.05 * fwhm, len(yo))
    return Catalog(xo[keep], yo[keep], mo[keep] + rng.normal(0, 0.03, keep.sum())), src[keep]


def part2(trials=6):
    rng = np.random.default_rng(3)
    variants = ["nb10", "nb20", "local"]
    print("\nPart 2: globular cluster (Plummer a [px], cluster stars), seeing 2.5 vs 4.5 px; success [median ms]")
    print(f"{'cluster':26s}{'det. ref/field':>16s}" + "".join(f"{v:>14s}" for v in variants))
    for a, n_cl, off in [(150, 20000, 0), (60, 20000, 0), (60, 60000, 0), (60, 60000, 700)]:
        res = {v: [0, []] for v in variants}
        for _ in range(trials):
            x, y, m = cluster(rng, n_cl, a, centre=(1024 + off, 1024))
            ref, _ = observe(x, y, m, 2.5, rng)
            fld, _ = observe(x, y, m, 4.5, rng)
            ang = rng.uniform(0, 2 * np.pi)
            c, s = np.cos(ang), np.sin(ang)
            fx, fy = c * fld.x - s * fld.y + 300, s * fld.x + c * fld.y - 200
            f = Catalog(fx, fy, fld.mag + 0.7)  # other zero point
            for v in variants:
                t0 = time.perf_counter()
                try:
                    r = run_match(v, ref, f, 1.0)
                    # true transform: ref -> field = rotation + shift; check on a grid over the image
                    gx, gy = np.meshgrid(np.linspace(200, 1848, 5), np.linspace(200, 1848, 5))
                    px, py = r.transform.ref_to_field(gx.ravel(), gy.ravel())
                    err = np.hypot(
                        px - (c * gx.ravel() - s * gy.ravel() + 300), py - (s * gx.ravel() + c * gy.ravel() - 200)
                    )
                    res[v][0] += np.median(err) < 1.0
                except MatchError:
                    pass
                res[v][1].append(1000 * (time.perf_counter() - t0))
        label = f"a={a:3d} N={n_cl:5d}" + (" off-centre" if off else "")
        row = f"{label:26s}{len(ref.x):>8d}/{len(f.x):<7d}"
        for v in variants:
            row += f"{res[v][0]:>6d}/{trials} [{np.median(res[v][1]):4.0f}]"
        print(row, flush=True)


if __name__ == "__main__":
    part1()
    part2()
