"""The four candidate changes, each as a small replacement of one library function.

Each variant is a context manager that swaps one function in ``starmatch.core`` (the library itself is
not modified), so the benchmark can run ``match`` unchanged with and without it.

1. weights      - feature_scores with weights from the calibration (calib_weights.py) instead of n-k
2. axis retry   - axis_stars=1, and if no match is found, once more with axis_stars=3
3. poisson      - analytic chance level (Poisson, uniform density) instead of the shifted solution
5. tiles        - (found by the benchmark) small field in a large reference: match against overlapping
                  reference tiles of ~4x the field area
4. alignment    - feature_scores comparing the ordered lists by alignment with gaps (weighted longest
                  common subsequence inside a band of +-3 ranks) instead of the +-1 shift rule
"""

from contextlib import contextmanager

import numpy as np
from scipy.stats import poisson

import starmatch.core as core
import starmatch.engine as engine
from starmatch.engine_back import design_qr, select_order

BASE_SCORES = engine.feature_scores
BASE_REFINE = engine.refine


@contextmanager
def patched(name, func):
    old = getattr(engine, name)
    setattr(engine, name, func)
    try:
        yield
    finally:
        setattr(engine, name, old)


# ------------------------------------------------------------- 1. weights from statistics


def llr_weight(k):
    """log(P(hit | true pair) / P(hit | random pair)) of element k, fitted to calib_weights.py."""
    return np.maximum(5.5 - 0.35 * k, 0.5)


def scores_llr(f1, f2, err):
    """feature_scores with likelihood-ratio weights (same hit rule: element k, k-1 or k+1)."""
    x1, y1, n1 = f1
    x2, y2, n2 = f2
    k = min(x1.shape[1], x2.shape[1])
    x1, y1, x2, y2 = x1[:, :k], y1[:, :k], x2[:, :k], y2[:, :k]
    nmax = np.minimum(np.minimum(n1[:, None], n2[None, :]), k)
    kk = np.arange(k)
    X1, Y1 = x1[:, None, :], y1[:, None, :]
    hit = np.zeros((len(x1), len(x2), k), bool)
    with np.errstate(invalid="ignore"):
        for s in (-1, 0, 1):
            xs = np.full_like(x2, np.nan)
            ys = np.full_like(y2, np.nan)
            if s >= 0:
                xs[:, : k - s], ys[:, : k - s] = x2[:, s:], y2[:, s:]
            else:
                xs[:, 1:], ys[:, 1:] = x2[:, :-1], y2[:, :-1]
            hit |= (np.abs(X1 - xs[None]) < err) & (np.abs(Y1 - ys[None]) < err)
    w = llr_weight(kk)[None, None, :] * (kk[None, None, :] < nmax[:, :, None])
    score = (hit * w).sum(2) / np.maximum(w.sum(2), 1e-9)
    score[nmax == 0] = 0
    return score


# ------------------------------------------------------------- 4. alignment with gaps


def scores_alignment(f1, f2, err, band=3):
    """Weighted longest common subsequence of the two ordered neighbour lists.

    Element i of the reference feature may pair with element j of the field feature (|i - j| <= band)
    if the projections agree within ``err``; pairs must keep the order (a lost or extra star is a gap).
    Weights and normalisation as llr_weight.
    """
    x1, y1, n1 = f1
    x2, y2, n2 = f2
    k = min(x1.shape[1], x2.shape[1])
    nmax = np.minimum(np.minimum(n1[:, None], n2[None, :]), k)
    shape = (len(x1), len(x2))
    prev = np.zeros(shape + (k + 1,))
    with np.errstate(invalid="ignore"):
        for i in range(k):
            cur = np.zeros_like(prev)
            w = llr_weight(i) * (i < nmax)
            for j in range(max(0, i - band), min(k, i + band + 1)):
                close = (np.abs(x1[:, None, i] - x2[None, :, j]) < err) & (
                    np.abs(y1[:, None, i] - y2[None, :, j]) < err
                )
                cur[..., j + 1] = np.maximum(np.maximum(prev[..., j + 1], cur[..., j]), prev[..., j] + w * close)
            # outside the band: carry the best value forward
            cur = np.maximum.accumulate(np.maximum(cur, prev), axis=2)
            prev = cur
    total = np.cumsum(llr_weight(np.arange(k)))
    score = prev[..., -1] / np.maximum(np.where(nmax > 0, total[np.maximum(nmax - 1, 0)], 1), 1e-9)
    score[nmax == 0] = 0
    return score


# ------------------------------------------------------------- 3. analytic chance level


def refine_poisson(
    rx,
    ry,
    fx,
    fy,
    px,
    py,
    r0,
    n_iter=4,
    clip=3.0,
    min_r=0.3,
    order=None,
    max_order=core.MAX_ORDER,
    min_pairs=core.MIN_PAIRS,
    min_significance=core.MIN_SIGNIFICANCE,
):
    """core.refine with the acceptance test replaced: chance pairs from the mean field density
    (Poisson), accepted if P(N >= n_close) < 10^(-1.2 * min_significance) (5 -> 1e-6, 7 -> 4e-9)."""
    out = BASE_REFINE(
        rx, ry, fx, fy, px, py, r0, n_iter, clip, min_r, order, max_order, min_pairs, min_significance=-1e9
    )
    if out is None:
        return None
    px, py, i, j = out
    o = order or select_order(rx[i], ry[i], fx[j], fy[j], max_order)[0]
    tx, ty = core.coo_trans(rx[i], ry[i], px, py)
    res = np.hypot(tx - fx[j], ty - fy[j]) / (1 - design_qr(rx[i], ry[i], o)[1])
    r_s = r0 / 3
    n_close = int((res < r_s).sum())
    (x0, x1), (y0, y1) = np.percentile(fx, [1, 99]), np.percentile(fy, [1, 99])
    ax, ay = core.coo_trans(rx, ry, px, py)
    n_in = ((ax > x0) & (ax < x1) & (ay > y0) & (ay < y1)).sum()
    density = ((fx > x0) & (fx < x1) & (fy > y0) & (fy < y1)).sum() / max((x1 - x0) * (y1 - y0), 1e-9)
    chance = n_in * density * np.pi * r_s**2
    p = poisson.sf(n_close - 1, chance)
    if n_close < min_pairs or p > 10 ** (-1.2 * min_significance):
        return None
    return out


# ------------------------------------------------------------- variants


def match_with(variant, ref, fld, pixscale, **kw):
    if variant == "base":
        return core.match(ref, fld, pixscale, **kw)
    if variant == "weights":
        with patched("feature_scores", scores_llr):
            return core.match(ref, fld, pixscale, **kw)
    if variant == "axis retry":
        try:
            return core.match(ref, fld, pixscale, **kw)
        except core.MatchError:
            return core.match(ref, fld, pixscale, axis_stars=3, **kw)
    if variant == "axis 2":
        return core.match(ref, fld, pixscale, axis_stars=2, **kw)
    if variant == "poisson":
        with patched("refine", refine_poisson):
            return core.match(ref, fld, pixscale, **kw)
    if variant == "alignment":
        with patched("feature_scores", scores_alignment):
            return core.match(ref, fld, pixscale, **kw)
    if variant == "tiles":
        return match_tiled(ref, fld, pixscale, **kw)
    raise ValueError(variant)


VARIANTS = ["base", "weights", "axis 2", "axis retry", "poisson", "alignment"]


# ------------------------------------------------------------- 5. tiling of a large reference


def match_tiled(ref, fld, pixscale, tile=2.0, **kw):
    """Small field in a large reference: if the field covers < 1/8 of the reference, match it against
    overlapping reference tiles (side = ``tile`` x field side, step = field side) and keep the solution
    with most pairs. Otherwise the normal match."""
    fside = max(np.ptp(fld.x), np.ptp(fld.y)) * pixscale  # field side in reference px
    if core.area_ratio(ref, fld, pixscale) > 1 / 8:
        return core.match(ref, fld, pixscale, **kw)
    side = tile * fside
    best = None
    for x0 in np.arange(ref.x.min(), max(ref.x.max() - side, ref.x.min()) + fside, fside):
        for y0 in np.arange(ref.y.min(), max(ref.y.max() - side, ref.y.min()) + fside, fside):
            keep = np.nonzero((ref.x >= x0) & (ref.x < x0 + side) & (ref.y >= y0) & (ref.y < y0 + side))[0]
            if len(keep) < 3:
                continue
            sub = engine.Stars(ref.x[keep], ref.y[keep], ref.mag[keep])
            try:
                r = core.match(sub, fld, pixscale, **kw)
            except core.MatchError:
                continue
            if best is None or r.n > best[0].n:
                best = (r, keep)
    if best is None:
        raise core.MatchError("no tile matched")
    r, keep = best
    r.ref_idx = keep[r.ref_idx]  # back to indices of the full reference
    return r
