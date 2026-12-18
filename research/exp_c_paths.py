"""Experiment C: brightness "paths" with halving radii, and a quadtree of brightest stars.

Path: start at a bright star s0; s1 = brightest star fainter than s0 within R1 = F/2 of s0;
s2 = brightest star fainter than s1 within R2 = F/4 of s1; ... (F = size of the field image).
Tree: the same, but the ``branch`` brightest candidates at every step (2 -> 2^k branches).

Quadtree: level L splits the field into 2^L x 2^L cells; the brightest star of each cell.
Note: cells are NOT rotation/translation invariant - here they are placed with the true transform,
so the quadtree numbers are an upper bound (only usable when the WCS is roughly known).

This experiment does not build descriptors; it measures how often the *same stars* form the structure
in both lists (ground truth), i.e. the best any descriptor of that structure could do:
  prefix  - number of stars agreeing from the start before the first difference
  common  - longest common subsequence (stars in the same order, gaps allowed): what a gap-tolerant
            comparison (sequence alignment) could recover after a lost / saturated star
"""

import numpy as np
from common import PAIRS, load_pair, true_partner

from starmatch.core import area_ratio

N_USE = 400  # as Params.nb_use
N_START = 30  # paths start at the N_START brightest reference stars that are in the field
LEVELS = 4  # radii F/2 .. F/16 -> paths of up to 5 stars
RNG = np.random.default_rng(2)


def path_tree(x, y, start, radii, branch=1):
    """All branches (tuples of indices) from ``start``; x, y sorted by brightness (index = rank)."""
    branches = [(start,)]
    for r in radii:
        grown = []
        for b in branches:
            c = b[-1]
            d = np.hypot(x - x[c], y - y[c])
            nxt = np.nonzero((np.arange(len(x)) > c) & (d < r))[0][:branch]  # fainter, brightest first
            grown += [b + (j,) for j in nxt] if len(nxt) else [b]
        branches = grown
    return branches


def prefix(a, b):
    n = 0
    for u, v in zip(a, b):
        if u != v:
            break
        n += 1
    return n


def lcs(a, b):
    """Length of the longest common subsequence (dynamic programming)."""
    t = np.zeros((len(a) + 1, len(b) + 1), int)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            t[i + 1, j + 1] = t[i, j] + 1 if u == v else max(t[i, j + 1], t[i + 1, j])
    return int(t[-1, -1])


def brightest_lists(ref, fld, pixscale):
    """Count-matched brightest stars (as starmatch does): returns sorted index arrays."""
    ratio = area_ratio(ref, fld, pixscale)
    n_ref = int(min(len(ref.x), N_USE, len(fld.x) / ratio))
    n_fld = int(min(len(fld.x), max(round(n_ref * ratio), 3)))
    return np.argsort(ref.mag, kind="stable")[:n_ref], np.argsort(fld.mag, kind="stable")[:n_fld]


def paths(ref, fld, pixscale, partner, branch):
    ro, fo = brightest_lists(ref, fld, pixscale)
    f_size = max(np.ptp(fld.x), np.ptp(fld.y))
    radii = [f_size / 2**L for L in range(1, LEVELS + 1)]
    # reference rank -> field rank of the counterpart (-1: not in the field list)
    fld_rank = np.full(len(fld.x), -1)
    fld_rank[fo] = np.arange(len(fo))
    to_fld = np.where(partner[ro] >= 0, fld_rank[partner[ro]], -1)
    starts = np.nonzero(to_fld >= 0)[0][:N_START]
    pre, com = [], []
    for s in starts:
        rb = path_tree(ref.x[ro], ref.y[ro], s, [r * pixscale for r in radii], branch)
        fb = path_tree(fld.x[fo], fld.y[fo], to_fld[s], radii, branch)
        rb = [tuple(to_fld[list(b)]) for b in rb]  # in field ranks
        pre.append(max(prefix(a, b) for a in rb for b in fb))
        com.append(max(lcs(a, b) for a in rb for b in fb))
    return np.array(pre), np.array(com)


def quadtree(ref, fld, pixscale, truth):
    """P(brightest star of a cell is the same star), levels 1..LEVELS, cells known exactly."""
    ro, fo = brightest_lists(ref, fld, pixscale)
    rx, ry = truth(ref.x[ro], ref.y[ro])  # reference stars in field pixels
    fx, fy = fld.x[fo], fld.y[fo]
    x0, y0, size = fx.min(), fy.min(), max(np.ptp(fx), np.ptp(fy)) * (1 + 1e-9)
    out = []
    for L in range(1, LEVELS + 1):
        m = 2**L

        def cells(x, y, m=m):
            return np.floor((x - x0) / size * m).astype(int) * m + np.floor((y - y0) / size * m).astype(int)

        cr, cf = cells(rx, ry), cells(fx, fy)
        same = []
        for c in np.unique(cf):
            ir, jf = np.nonzero(cr == c)[0], np.nonzero(cf == c)[0]
            if len(ir) and len(jf):  # first = brightest (lists sorted)
                same.append(np.hypot(rx[ir[0]] - fx[jf[0]], ry[ir[0]] - fy[jf[0]]) < 2)
        out.append(np.mean(same))
    return out


def scenario(cat, depth=1.0, noise=0.0, crop=1.0):
    """Degraded copy of a catalogue (same indices kept as a mask -> new Catalog)."""
    mag = cat.mag + (RNG.normal(0, noise, len(cat.mag)) if noise else 0)
    keep = np.ones(len(mag), bool)
    if depth < 1:
        keep &= mag <= np.quantile(mag, depth)
    if crop < 1:
        h = 0.5 * np.sqrt(crop)
        keep &= (np.abs(cat.x - np.median(cat.x)) < h * np.ptp(cat.x)) & (
            np.abs(cat.y - np.median(cat.y)) < h * np.ptp(cat.y)
        )
    return type(cat)(np.where(keep, cat.x, np.nan), np.where(keep, cat.y, np.nan), np.where(keep, mag, np.inf))


def drop_missing(cat):
    """Remove masked stars; returns (catalogue, original indices)."""
    i = np.nonzero(np.isfinite(cat.mag))[0]
    return type(cat)(cat.x[i], cat.y[i], cat.mag[i]), i


TESTS = {
    "full": ({}, {}),
    "noise 0.3": ({}, {"noise": 0.3}),
    "crop 1/4": ({}, {"crop": 0.25}),
    "crop 1/9": ({}, {"crop": 1 / 9}),
    "Gaia-like": ({"depth": 0.25}, {"noise": 0.3}),  # shallow reference, colour scatter
    "Gaia+crop1/4": ({"depth": 0.25}, {"noise": 0.3, "crop": 0.25}),
}


def run(name):
    ref0, fld0, pixscale, truth = load_pair(name)
    partner0 = true_partner(ref0, fld0, truth)
    print(f"\n=== {name}  (fraction of paths with >=3 / >=4 common stars; quadtree: P(same brightest) L1..L4)")
    print(f"{'':14s}{'path 1':>14s}{'path gaps':>14s}{'tree 2':>14s}{'tree 2 gaps':>14s}   quadtree (upper bound)")
    for label, (rk, fk) in TESTS.items():
        ref, ri = drop_missing(scenario(ref0, **rk))
        fld, fi = drop_missing(scenario(fld0, **fk))
        inv = np.full(len(fld0.x), -1)
        inv[fi] = np.arange(len(fi))
        p0 = partner0[ri]
        partner = np.where(p0 >= 0, inv[p0], -1)
        row = f"{label:14s}"
        for branch in (1, 2):
            pre, com = paths(ref, fld, pixscale, partner, branch)
            for v in (pre, com):
                row += f"{np.mean(v >= 3):7.2f} /{np.mean(v >= 4):5.2f}"
        q = quadtree(ref, fld, pixscale, truth)
        print(row + "   " + " ".join(f"{v:.2f}" for v in q))


if __name__ == "__main__":
    for name in PAIRS:
        run(name)
