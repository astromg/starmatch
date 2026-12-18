"""Experiment B: which star defines the axis (orientation + scale) of a local feature?

Variants (all compared with the unchanged ``feature_scores``; only the frame differs):
  brightest  - current starmatch: brightest neighbour inside the fixed radius R
  nearest    - nearest neighbour (by distance; classic grid / star-tracker choice)
  parent     - nearest *brighter* star ("parent"), neighbours inside the same fixed R
  parent-sf  - nearest brighter star, neighbours inside c * |star - parent| (scale-free: no R at all)

Metric: candidate pairs (best field feature for each reference feature, score > min_score) and the
fraction of them that are correct (ground truth from the full match). Consensus needs a few correct
candidates among the wrong ones, so both the number and the fraction matter.

Stress tests on the field list: shallower field (keep the brightest fraction) and extra magnitude
noise (models a different band / colour terms).
"""

import numpy as np
from common import PAIRS, load_pair, true_partner

from starmatch.core import Params, area_ratio, feature_scores, local_features

P = Params()
SF_FACTOR = 2.0  # parent-sf: neighbourhood radius in units of the parent distance
RNG = np.random.default_rng(1)


def frame_features(sx, sy, ax, ay, axis, radius, kmax=32):
    """Features of stars (sx, sy) in the frame of star ``axis`` (index into ax/ay, -1 = none).

    Neighbours: all stars (ax, ay; sorted by brightness) inside ``radius`` (scalar or per star),
    without the axis star, in brightness order, projected onto the axis and scaled by its length.
    Same output as ``local_features``: (p1, p2, n).
    """
    dx = ax[None, :] - sx[:, None]
    dy = ay[None, :] - sy[:, None]
    d2 = dx * dx + dy * dy
    radius = np.broadcast_to(radius, sx.shape)
    mask = (d2 < radius[:, None] ** 2) & (d2 > 0)
    has_axis = axis >= 0
    a = np.where(has_axis, axis, 0)
    mask[np.arange(len(sx)), a] = False
    k = min(kmax, len(ax))
    idx = np.argsort(~mask, axis=1, kind="stable")[:, :k]  # brightness order
    valid = np.take_along_axis(mask, idx, 1)
    ndx, ndy = np.take_along_axis(dx, idx, 1), np.take_along_axis(dy, idx, 1)
    ux, uy = dx[np.arange(len(sx)), a], dy[np.arange(len(sx)), a]
    r2 = np.maximum(ux * ux + uy * uy, 1e-12)
    p1 = (ux[:, None] * ndx + uy[:, None] * ndy) / r2[:, None]
    p2 = (-uy[:, None] * ndx + ux[:, None] * ndy) / r2[:, None]
    p1[~valid], p2[~valid] = np.nan, np.nan
    n = np.where(has_axis, valid.sum(1), 0)
    return p1, p2, n


def nearest(sx, sy, ax, ay, only_brighter):
    """Index of the nearest star in (ax, ay) for each feature star s = ax[i] (i < len(sx)).

    ``only_brighter``: only stars before it in the brightness order (the "parent"); -1 if none.
    """
    d2 = (ax[None, :] - sx[:, None]) ** 2 + (ay[None, :] - sy[:, None]) ** 2
    i = np.arange(len(sx))
    d2[i, i] = np.inf
    if only_brighter:
        d2[np.arange(len(ax))[None, :] >= i[:, None]] = np.inf
    j = np.argmin(d2, 1)
    j[~np.isfinite(d2[i, j])] = -1
    return j, np.sqrt(d2[i, j])


def features(variant, x, y, ns, radius):
    """Features of the ``ns`` brightest stars of (x, y) (sorted by brightness)."""
    sx, sy = x[:ns], y[:ns]
    if variant == "brightest":
        return local_features(sx, sy, x, y, radius)
    if variant == "nearest":
        j, _ = nearest(sx, sy, x, y, only_brighter=False)
        return frame_features(sx, sy, x, y, j, radius)
    j, d = nearest(sx, sy, x, y, only_brighter=True)
    if variant == "parent":
        return frame_features(sx, sy, x, y, j, radius)
    if variant == "parent-sf":
        return frame_features(sx, sy, x, y, j, SF_FACTOR * d)
    raise ValueError(variant)


def candidates(variant, ref, fld, pixscale, keep_fld):
    """Replicates step 1 of core._initial_features with a pluggable feature; returns (ref_i, fld_j)."""
    fld_x, fld_y, fld_m = fld.x[keep_fld], fld.y[keep_fld], fld.mag[keep_fld]
    ratio = area_ratio(ref, type(fld)(fld_x, fld_y, fld_m), pixscale)
    n_ref = int(min(len(ref.x), P.nb_use, len(fld_x) / ratio))
    n_fld = int(min(len(fld_x), max(round(n_ref * ratio), 3)))
    ro, fo = np.argsort(ref.mag, kind="stable")[:n_ref], np.argsort(fld_m, kind="stable")[:n_fld]
    ax, ay, bx, by = ref.x[ro], ref.y[ro], fld_x[fo], fld_y[fo]
    area = np.ptp(ax) * np.ptp(ay)
    radius = 0.5 * (P.nbStarsRadius / (len(ax) / area)) ** 0.5
    ns_r = min(len(ax), max(int(len(ax) * P.nbPCent_match), P.min_feature_stars))
    ns_f = min(len(bx), max(int(len(bx) * P.nbPCent_match), P.min_feature_stars))
    score = feature_scores(
        features(variant, ax, ay, ns_r, radius),
        features(variant, bx, by, ns_f, radius / pixscale),
        P.starlist_error,
    )
    jbest = score.argmax(1)
    ci = np.nonzero(score[np.arange(len(jbest)), jbest] > P.min_score)[0]
    return ro[ci], keep_fld[fo[jbest[ci]]]


def evaluate(variant, ref, fld, pixscale, partner, keep_fld):
    ri, fj = candidates(variant, ref, fld, pixscale, keep_fld)
    good = int((partner[ri] == fj).sum())
    return len(ri), good


def run(name, variants=("brightest", "nearest", "parent", "parent-sf")):
    ref, fld0, pixscale, truth = load_pair(name)
    partner = true_partner(ref, fld0, truth)
    print(f"\n=== {name}   cells: correct/candidates (fraction correct)")
    tests = [("full", 1.0, 0.0), ("depth 50%", 0.5, 0.0), ("depth 25%", 0.25, 0.0)]
    tests += [("noise 0.15", 1.0, 0.15), ("noise 0.3", 1.0, 0.3), ("d50%+n0.3", 0.5, 0.3)]
    tests += [("crop 1/4", -0.25, 0.0), ("crop 1/9", -1 / 9, 0.0), ("crop1/9+n.3", -1 / 9, 0.3)]
    print(f"{'':12s}" + "".join(f"{v:>18s}" for v in variants))
    for label, depth, noise in tests:
        fld = type(fld0)(fld0.x, fld0.y, fld0.mag + RNG.normal(0, noise, len(fld0.mag)) if noise else fld0.mag)
        if depth > 0:  # shallower field: keep the brightest fraction
            keep = np.argsort(fld.mag)[: int(depth * len(fld.mag))]
        else:  # small field: central part with the fraction -depth of the area
            half = 0.5 * np.sqrt(-depth)
            cx, cy = np.percentile(fld.x, [50]), np.percentile(fld.y, [50])
            w, h = np.ptp(fld.x), np.ptp(fld.y)
            keep = np.nonzero((np.abs(fld.x - cx) < half * w) & (np.abs(fld.y - cy) < half * h))[0]
        row = f"{label:12s}"
        for v in variants:
            n, good = evaluate(v, ref, fld, pixscale, partner, np.sort(keep))
            row += f"{good:>8d}/{n:<4d}({good / max(n, 1):4.2f})"
        print(row)


if __name__ == "__main__":
    for name in PAIRS:
        run(name)
