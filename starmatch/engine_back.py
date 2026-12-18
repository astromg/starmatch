"""The matching engine: transformation between two pixel star lists (described in docs/DEVELOPMENT.md).

Star lists are astropy Tables with columns x, y, mag, sorted from the brightest star (:func:`run` sorts them).

0. tiles      - a small field is also matched against reference tiles
1. selection  - the same number of brightest stars per unit area in both lists, as a scale pyramid
2. features   - neighbours of each bright star in the frame of its brightest neighbour
3. candidates - the most similar field feature for each reference feature
4. consensus  - the shift + rotation + scale model most candidates agree with
5. refinement - nearest-neighbour pairs, polynomial fit with clipping, significance test
6. triangles  - fallback for few stars
7. final fit  - polynomial order by leave-one-out, both directions

Authors: Marek Gorski, Dominika Switlik
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field, replace
from functools import cache
from math import comb

import numpy as np
from astropy.table import Table

log = logging.getLogger(__name__)


# ======================================================================= polynomials (order 1-4)
# Coefficients are stored in this term order (the first 6 are the original 2nd-order layout):
#     1, x, y, x*y, x^2, y^2,              # order <= 2
#     x^3, x^2*y, x*y^2, y^3,              # order 3
#     x^4, x^3*y, x^2*y^2, x*y^3, y^4      # order 4
# Order 1 and 2: 6 coefficients, order 3: 10, order 4: 15. (Moved from transform.py on 2026-12-18.)

MAX_ORDER = 4


@cache
def poly_exponents(order: int) -> tuple:
    """Exponents ``(i, j)`` of the terms ``x^i * y^j`` up to ``order``, in the storage order."""
    terms = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]
    for d in range(3, order + 1):
        terms += [(d - k, k) for k in range(d + 1)]
    return tuple(terms[: n_terms(order)])


def n_terms(order: int) -> int:
    """Number of terms of a polynomial of ``order``: 3, 6, 10, 15."""
    return (order + 1) * (order + 2) // 2


def coeffs_order(coeffs) -> int:
    """Order of a coefficient vector from its length (6 -> 2, 10 -> 3, 15 -> 4)."""
    n = len(coeffs)
    for o in range(1, 9):
        if n_terms(o) == n:
            return o
    raise ValueError(f"invalid number of polynomial coefficients: {n}")


def effective_order(coeffs) -> int:
    """Highest order with a non-zero coefficient (1 for a linear transformation stored in 6)."""
    c = np.asarray(coeffs, float)
    nz = np.nonzero(c)[0]
    if len(nz) == 0:
        return 1
    exps = poly_exponents(coeffs_order(c))
    return max(1, max(sum(exps[k]) for k in nz))


def design_matrix(x, y, order: int = 2) -> np.ndarray:
    """(N, n_terms) matrix of the polynomial terms."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    exps = poly_exponents(max(order, 2) if order != 1 else 1)
    xp = [np.ones_like(x)]
    yp = [np.ones_like(y)]
    for _ in range(max(order, 2)):
        xp.append(xp[-1] * x)
        yp.append(yp[-1] * y)
    return np.column_stack([xp[i] * yp[j] for i, j in exps])


def substitute(coeffs, a: float, b: float, s: float = 1.0) -> np.ndarray:
    """Coefficients of ``q(u, v) = p(a + s*u, b + s*v)``: new origin and scale."""
    c = np.asarray(coeffs, float)
    order = coeffs_order(c)
    exps = poly_exponents(order)
    index = {e: k for k, e in enumerate(exps)}
    out = np.zeros_like(c)
    for (i, j), cij in zip(exps, c):
        if cij == 0:
            continue
        for k in range(i + 1):
            fx = comb(i, k) * a ** (i - k) * s**k
            for m in range(j + 1):
                out[index[(k, m)]] += cij * fx * comb(j, m) * b ** (j - m) * s**m
    return out


def _normalisation(x, y):
    """Centre and scale: normalised coordinates of order 1."""
    cx, cy = float(np.mean(x)), float(np.mean(y))
    s = float(max(np.max(np.abs(x - cx), initial=0), np.max(np.abs(y - cy), initial=0), 1e-12))
    return cx, cy, s


def fit_poly(x, y, target, order: int = 2) -> np.ndarray:
    """Least-squares ``target = poly(x, y)``, order 1-4 (fitted in normalised coordinates)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    cx, cy, s = _normalisation(x, y)
    a = design_matrix((x - cx) / s, (y - cy) / s, order)
    norm = np.linalg.norm(a, axis=0)
    norm[norm == 0] = 1
    q, *_ = np.linalg.lstsq(a / norm, np.asarray(target, dtype=float), rcond=None)
    full = np.zeros(n_terms(max(order, 2)))
    full[: a.shape[1]] = q / norm
    # p(x, y) = q((x - cx) / s, (y - cy) / s)
    return substitute(full, -cx / s, -cy / s, 1 / s)


def design_qr(x, y, order: int):
    """Q of the normalised design matrix and the leverages h (hat matrix diagonal; leave-one-out residual =
    residual / (1 - h))."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cx, cy, s = _normalisation(x, y)
    a = design_matrix((x - cx) / s, (y - cy) / s, order)
    q, _ = np.linalg.qr(a / np.maximum(np.linalg.norm(a, axis=0), 1e-300))
    return q, np.minimum((q * q).sum(1), 0.99)


def loo_rms(x, y, tx, ty, order: int) -> float:
    """Leave-one-out rms of ``(tx, ty) = poly(x, y)`` (exact: ``e / (1 - h)``)."""
    if len(x) <= n_terms(order):
        return np.inf
    q, h = design_qr(x, y, order)
    t = np.column_stack([tx, ty])
    e = t - q @ (q.T @ t)
    return float(np.sqrt(np.mean((e * e).sum(1) / (1 - h) ** 2)))


MIN_PAIRS_PER_TERM = 5  # pairs per polynomial coefficient needed to try that order
ORDER_TOLERANCE = 0.02  # a lower order is kept if its LOO rms is within 2% of the best


def select_order(x, y, tx, ty, max_order: int = MAX_ORDER, min_pairs: int = 0) -> tuple[int, dict]:
    """Lowest order within ``ORDER_TOLERANCE`` of the best leave-one-out rms (orders with
    ``MIN_PAIRS_PER_TERM`` pairs per coefficient tried); returns it and the rms of each order."""
    n = len(x)
    rms = {1: loo_rms(x, y, tx, ty, 1)}
    for o in range(2, max_order + 1):
        if n < max(MIN_PAIRS_PER_TERM * n_terms(o), min_pairs):
            break
        rms[o] = loo_rms(x, y, tx, ty, o)
    best = min(rms.values())
    order = min(o for o, r in rms.items() if r <= best * (1 + ORDER_TOLERANCE))
    return order, rms


def coo_trans(x, y, px, py):
    """Apply the polynomials ``px, py`` (6, 10 or 15 coefficients) to scalars or arrays ``x, y``."""
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    scalar = np.ndim(x) == 0 and np.ndim(y) == 0
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = max(coeffs_order(px), coeffs_order(py))
    a = design_matrix(np.atleast_1d(x).ravel(), np.atleast_1d(y).ravel(), order)
    xt = (a[:, : len(px)] @ px).reshape(np.shape(x))
    yt = (a[:, : len(py)] @ py).reshape(np.shape(y))
    if scalar:
        return float(xt), float(yt)
    return xt, yt


@dataclass
class XYTransform:
    """Field <-> reference transformation coefficients (as stored in ``.xytr`` files)."""

    fr_x: np.ndarray  # x field -> reference
    fr_y: np.ndarray  # y field -> reference
    rf_x: np.ndarray  # x reference -> field
    rf_y: np.ndarray  # y reference -> field
    reference: str | None = None
    field: str | None = None

    def field_to_ref(self, x, y):
        """Transform field coordinates into the reference frame."""
        return coo_trans(x, y, self.fr_x, self.fr_y)

    def ref_to_field(self, x, y):
        """Transform reference coordinates into the field frame."""
        return coo_trans(x, y, self.rf_x, self.rf_y)

    @property
    def order(self) -> int:
        """Polynomial order (highest order with non-zero coefficients)."""
        return max(effective_order(c) for c in (self.fr_x, self.fr_y, self.rf_x, self.rf_y))

    @property
    def scale(self) -> float:
        """Reference pixels per field pixel (linear part, = pixscale field/reference)."""
        a, b, c, d = self.fr_x[1], self.fr_x[2], self.fr_y[1], self.fr_y[2]
        return float(np.sqrt(abs(a * d - b * c)))

    @property
    def rotation(self) -> float:
        """Rotation field -> reference [deg] (linear part)."""
        a, b, c, d = self.fr_x[1], self.fr_x[2], self.fr_y[1], self.fr_y[2]
        if a * d - b * c < 0:  # mirrored: measure rotation of the x axis
            return float(np.degrees(np.arctan2(c, a)))
        return float(np.degrees(np.arctan2(c - b, a + d)))

    @property
    def flipped(self) -> bool:
        """True if field and reference are mirror images."""
        return bool(self.fr_x[1] * self.fr_y[2] - self.fr_x[2] * self.fr_y[1] < 0)

    def __repr__(self):
        flip = ", flipped" if self.flipped else ""
        return f"XYTransform(scale={self.scale:.5f}, rotation={self.rotation:.3f} deg{flip}, order={self.order})"


MIN_PAIRS = 6  # close pairs needed to accept a solution
MIN_SIGNIFICANCE = 5.0  # (close pairs - chance pairs) / sqrt(chance pairs)
STRICT_MIN_PAIRS = 10  # stricter limits when many hypotheses are tried (scale search, tiles)
STRICT_MIN_SIGNIFICANCE = 7.0
LEVELS = (10, 40, 160, 640)  # scale pyramid: field stars per level
TILE_RATIO = 1 / 8  # tiles when the field covers less than this part of the reference
SCALE_TOL = 0.03  # scale tolerance of the first model when the pixel scale is known
SCALE_STEP = 1.2  # step of the pixel scale hypotheses
SEARCH_SCALE_TOL = SCALE_STEP**0.5 - 1 + SCALE_TOL  # a hypothesis covers its step
SEARCH_NB_USE = 400  # reference stars at least, in the pixel scale search
SEARCH_FIELD_STARS = 150  # field stars aimed at in the pixel scale search
DEFAULT_SCALE_RANGE = (0.05, 20.0)
MAX_EXTRA_ITER = 6  # refinement: extra iterations until the pairs stop changing
CHANCE_SHIFTS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)])


class MatchError(RuntimeError):
    """No significant match."""


@dataclass
class Params:
    """Settings of the engine, see :func:`starmatch.match`."""

    pixscale: float = 1.0  # field/reference pixel scale ratio
    tol: float = 3.0  # tolerance of the first model [reference px]
    tol_field: float | None = None  # the same in field px; set from tol by run() if not given
    levels: tuple = LEVELS
    nb_use: int | None = None  # a number: the old schedule nb_use, 2x, 4x... instead of the pyramid
    max_nb_use: int = 1600
    starratio: float | None = None
    nbPCent_match: float = 0.25
    min_feature_stars: int = 100
    nbStarsRadius: float = 10
    starlist_error: float = 0.05
    min_score: float = 0.3
    axis_stars: int = 1
    n_iter: int = 4
    clip: float = 3.0
    order: int | None = None
    max_order: int = MAX_ORDER
    method: str = "auto"
    triangle_stars: int = 25
    tiles: bool = True
    min_pairs: int = MIN_PAIRS
    min_significance: float = MIN_SIGNIFICANCE


@dataclass
class MatchResult:
    """Result of :func:`starmatch.match`: the transformation and the matched pairs (``ref_idx[k]``, ``field_idx[k]``:
    rows of the k-th pair in the input tables; ``pairs``: one row per pair)."""

    transform: XYTransform
    ref_idx: np.ndarray
    field_idx: np.ndarray
    rms: float  # field -> reference residual rms [reference px]
    order: int  # polynomial order
    loo_rms: dict = field(default_factory=dict, repr=False)  # {order: leave-one-out rms [field px]}
    pixscale: float = 1.0  # pixel scale of the first solution (the found one if searched for)
    pixscale_auto: bool = False  # True if the pixel scale was searched for
    pairs: Table | None = field(default=None, repr=False)  # x_ref, y_ref, mag_ref, x, y, mag, dx, dy (+ ids)

    @property
    def n(self) -> int:
        """Number of matched pairs."""
        return len(self.ref_idx)

    def __repr__(self):
        t = self.transform
        return (
            f"MatchResult(n={self.n} pairs, rms={self.rms:.3f} px, scale={t.scale:.5f}, "
            f"rotation={t.rotation:.3f} deg{', flipped' if t.flipped else ''})"
        )


# ======================================================================= 0. area, tiles


def area_ratio(ref, fld, pixscale) -> float:
    """Field/reference ratio of star numbers = ratio of the covered areas (5-95 percentile boxes)."""

    def area(t):
        if len(t) < 3:
            return 1.0
        (x0, x1), (y0, y1) = np.percentile(np.asarray(t["x"]), [5, 95]), np.percentile(np.asarray(t["y"]), [5, 95])
        return max((x1 - x0) * (y1 - y0) / 0.81, 1e-9)

    return float(np.clip(area(fld) * pixscale**2 / area(ref), 0.05, 20))


def reference_tiles(ref, fld, pixscale):
    """Reference tiles (tables): side 2x and step 1x the field size."""
    side = max(np.ptp(np.asarray(fld["x"])), np.ptp(np.asarray(fld["y"]))) * pixscale
    x, y = np.asarray(ref["x"]), np.asarray(ref["y"])
    for x0 in np.arange(x.min(), max(x.max() - 2 * side, x.min()) + side, side):
        for y0 in np.arange(y.min(), max(y.max() - 2 * side, y.min()) + side, side):
            k = (x >= x0) & (x < x0 + 2 * side) & (y >= y0) & (y < y0 + 2 * side)
            if k.sum() >= 3:
                yield ref[k]


# ======================================================================= 1. selection


def pyramid(ref, fld, p: Params, ratio=None):
    """Numbers of reference stars of the pyramid levels: ``p.levels`` field stars / ``ratio``
    (with ``p.nb_use``: nb_use, 2 nb_use, ... up to max_nb_use)."""
    if p.nb_use:
        out = [p.nb_use]
        while out[-1] < min(max(len(ref), len(fld)), p.max_nb_use):
            out.append(min(2 * out[-1], p.max_nb_use))
        return out
    ratio = ratio or p.starratio or area_ratio(ref, fld, p.pixscale)
    cap = min(len(ref), p.max_nb_use, len(fld) / ratio)  # more is not used by select_stars
    out = []
    for n_fld in p.levels:
        nb = int(max(min(n_fld / ratio, cap), 3))
        if not out or nb > out[-1]:
            out.append(nb)
    return out


def select_stars(ref, fld, ratio, nb_use):
    """The ``nb_use`` brightest reference stars and the field stars of the same depth."""
    n_ref = int(min(len(ref), nb_use, len(fld) / ratio))
    n_fld = int(min(len(fld), max(round(n_ref * ratio), 3)))
    return ref[:n_ref], fld[:n_fld]


# ======================================================================= 2-3. features, candidates


def local_features(star_x, star_y, all_x, all_y, radius, axis=0, kmax=32):
    """Features of ``star_*`` (find_projection of the original code, for all stars at once): the neighbours from
    ``all_*`` (brightness order) projected on the direction to the ``axis``-th brightest neighbour and on its
    normal, in units of its distance. Returns (S, K) projections (NaN-padded) and the number of neighbours."""
    dx = star_x[:, None] - all_x[None, :]
    dy = star_y[:, None] - all_y[None, :]
    d2 = dx * dx + dy * dy
    mask = (d2 < radius * radius) & (d2 > 0)
    cnt = mask.sum(1)
    k = int(min(kmax + 1, max(cnt.max(initial=0), axis + 1)))
    idx = np.argsort(~mask, axis=1, kind="stable")[:, :k]  # neighbours in brightness order
    valid = np.take_along_axis(mask, idx, 1)
    ndx = np.take_along_axis(dx, idx, 1)
    ndy = np.take_along_axis(dy, idx, 1)
    rr = np.hypot(ndx[:, axis], ndy[:, axis])
    rr[rr == 0] = 1
    ux, uy = ndx[:, axis] / rr, ndy[:, axis] / rr
    p1 = (ux[:, None] * ndx + uy[:, None] * ndy) / rr[:, None]
    p2 = (-uy[:, None] * ndx + ux[:, None] * ndy) / rr[:, None]
    p1[~valid] = np.nan
    p2[~valid] = np.nan
    n = np.where(cnt > axis, np.minimum(cnt, k) - 1, 0)
    return np.delete(p1, axis, 1), np.delete(p2, axis, 1), n


def feature_scores(f1, f2, err):
    """check_starlist of the original code for all pairs of features: (R, F) scores in [0, 1]; neighbour k
    agreeing within ``err`` (also with k-1 or k+1 of the other list) adds weight n - k."""
    x1, y1, n1 = f1
    x2, y2, n2 = f2
    k = min(x1.shape[1], x2.shape[1])
    x1, y1, x2, y2 = x1[:, :k], y1[:, :k], x2[:, :k], y2[:, :k]
    nmax = np.minimum(np.minimum(n1[:, None], n2[None, :]), k)
    kk = np.arange(k)[None, None, :]
    X1, Y1 = x1[:, None, :], y1[:, None, :]

    def close(xb, yb):
        with np.errstate(invalid="ignore"):
            return (np.abs(X1 - xb[None]) < err) & (np.abs(Y1 - yb[None]) < err)

    pad = np.full((x2.shape[0], 1), np.nan)
    hit = close(x2, y2)
    hit |= close(np.hstack([x2[:, 1:], pad]), np.hstack([y2[:, 1:], pad])) & (kk < nmax[:, :, None] - 1)
    hit |= close(np.hstack([pad, x2[:, :-1]]), np.hstack([pad, y2[:, :-1]])) & (kk > 1)
    w = np.where(kk < nmax[:, :, None], nmax[:, :, None] - kk, 0)
    score = (hit * w).sum(2) / np.maximum(0.5 * nmax * (nmax + 1), 1)
    score[nmax == 0] = 0
    return score


def candidates(a, b, p: Params):
    """Steps 2-3: candidate pairs (rows of ``a``, rows of ``b``): the most similar feature, score > min_score."""
    ax, ay, bx, by = np.asarray(a["x"]), np.asarray(a["y"]), np.asarray(b["x"]), np.asarray(b["y"])
    area = max(np.ptp(ax) * np.ptp(ay), 1e-9)
    radius = 0.5 * (p.nbStarsRadius / (len(ax) / area)) ** 0.5  # about nbStarsRadius neighbours
    ns_r = min(len(ax), max(int(len(ax) * p.nbPCent_match), p.min_feature_stars))
    ns_f = min(len(bx), max(int(len(bx) * p.nbPCent_match), p.min_feature_stars))
    f_fld = local_features(bx[:ns_f], by[:ns_f], bx, by, radius / p.pixscale)
    # reference axis: each of the axis_stars brightest neighbours, the best score wins (other band)
    scores = [feature_scores(local_features(ax[:ns_r], ay[:ns_r], ax, ay, radius, axis=k), f_fld, p.starlist_error)
              for k in range(p.axis_stars)]  # fmt: skip
    score = np.max(scores, axis=0)
    jbest = score.argmax(1)
    ci = np.nonzero(score[np.arange(len(jbest)), jbest] > p.min_score)[0]
    return ci, jbest[ci]


# ======================================================================= 4. consensus


def similarity(rx, ry, fx, fy):
    """Least-squares shift + rotation + scale ref -> field over the last axis:
    ``fx = a*rx - b*ry + tx``, ``fy = b*rx + a*ry + ty``. Returns ``a, b, tx, ty`` (scale = hypot(a, b))."""
    mrx, mry, mfx, mfy = rx.mean(-1), ry.mean(-1), fx.mean(-1), fy.mean(-1)
    xr, yr = rx - rx.mean(-1, keepdims=True), ry - ry.mean(-1, keepdims=True)
    xf, yf = fx - fx.mean(-1, keepdims=True), fy - fy.mean(-1, keepdims=True)
    n = np.maximum((xr**2 + yr**2).sum(-1), 1e-300)
    a, b = (xr * xf + yr * yf).sum(-1) / n, (xr * yf - yr * xf).sum(-1) / n
    return a, b, mfx - a * mrx + b * mry, mfy - b * mrx - a * mry


def consensus(rx, ry, fx, fy, pixscale, tol, scale_tol=SCALE_TOL, max_models=20000):
    """Step 4: every two candidate pairs give a model; the one most candidates agree with (within ``tol`` field px,
    scale 1/pixscale +- scale_tol), refitted on them. Returns polynomials ref -> field and the number of agreeing
    candidates, or None."""
    i, j = np.triu_indices(len(rx), 1)
    a, b, tx, ty = similarity(rx[np.c_[i, j]], ry[np.c_[i, j]], fx[np.c_[i, j]], fy[np.c_[i, j]])
    keep = np.abs(np.hypot(a, b) * pixscale - 1) < scale_tol
    a, b, tx, ty = a[keep], b[keep], tx[keep], ty[keep]
    if len(a) == 0:
        return None
    if len(a) > max_models:  # an even sample
        s = np.linspace(0, len(a) - 1, max_models).astype(int)
        a, b, tx, ty = a[s], b[s], tx[s], ty[s]
    best, best_n = 0, -1
    for s in range(0, len(a), 2000):  # chunks of models x candidates
        e = slice(s, s + 2000)
        dx = a[e, None] * rx - b[e, None] * ry + tx[e, None] - fx
        dy = b[e, None] * rx + a[e, None] * ry + ty[e, None] - fy
        n = (np.hypot(dx, dy) < tol).sum(1)
        if n.max() > best_n:
            best, best_n = s + int(n.argmax()), int(n.max())
    a, b, tx, ty = a[best], b[best], tx[best], ty[best]
    ok = np.hypot(a * rx - b * ry + tx - fx, b * rx + a * ry + ty - fy) < tol
    if ok.sum() < 3:
        return None
    a, b, tx, ty = similarity(rx[ok], ry[ok], fx[ok], fy[ok])  # refit on the agreeing candidates
    return np.array([tx, a, -b, 0, 0, 0]), np.array([ty, b, a, 0, 0, 0]), int(ok.sum())


def initial_model(ref, fld, p: Params, ratio, nb_use, scale_tol=SCALE_TOL):
    """Steps 1-4: polynomials ref -> field of the first model and its support, or None."""
    a, b = select_stars(ref, fld, ratio, nb_use)
    if len(a) < 3 or len(b) < 3:
        return None
    ci, cj = candidates(a, b, p)
    log.debug("%d reference stars: %d candidates", len(a), len(ci))
    if len(ci) < 3:
        return None
    ax, ay = np.asarray(a["x"])[ci], np.asarray(a["y"])[ci]
    bx, by = np.asarray(b["x"])[cj], np.asarray(b["y"])[cj]
    return consensus(ax, ay, bx, by, p.pixscale, p.tol_field, scale_tol)


# ======================================================================= 5. refinement


def nearest_neighbour(qx, qy, px, py, r):
    """Nearest ``p`` within ``r`` of each query (index, -1 if none; distance). Grid of cells of size r."""
    best_d = np.full(len(qx), np.inf)
    best_i = np.full(len(qx), -1)
    if len(px) == 0 or len(qx) == 0:
        return best_i, best_d
    cx = np.floor(px / r).astype(np.int64)
    cy = np.floor(py / r).astype(np.int64)
    x0, y0 = cx.min() - 2, cy.min() - 2  # margin: points occupy cells 2..w-3, queries 1..w-2
    w = cx.max() - x0 + 3
    h = cy.max() - y0 + 3
    key = (cy - y0) * w + (cx - x0)
    order = np.argsort(key, kind="stable")
    skey = key[order]
    qcx = np.floor(qx / r).astype(np.int64) - x0
    qcy = np.floor(qy / r).astype(np.int64) - y0
    q_in = np.nonzero((qcx >= 1) & (qcx < w - 1) & (qcy >= 1) & (qcy < h - 1))[0]
    qkey = qcy[q_in] * w + qcx[q_in]
    q_in = q_in[np.argsort(qkey, kind="stable")]  # sorted queries: much faster searchsorted
    qkey = qcy[q_in] * w + qcx[q_in]
    for oy in (-1, 0, 1):
        row = qkey + oy * w
        lo = np.searchsorted(skey, row - 1, "left")  # cells (x-1, x, x+1) are contiguous keys
        cnt = np.searchsorted(skey, row + 1, "right") - lo
        for c in range(int(cnt.max(initial=0))):
            sel = np.nonzero(cnt > c)[0]
            q = q_in[sel]
            pi = order[lo[sel] + c]
            d = np.hypot(px[pi] - qx[q], py[pi] - qy[q])
            better = d < best_d[q]
            best_d[q[better]] = d[better]
            best_i[q[better]] = pi[better]
    best_i[best_d > r] = -1
    return best_i, best_d


def refine(ref, fld, p: Params, px, py, min_r=0.3):
    """Step 5: nearest-neighbour pairs of all stars + polynomial fit ref -> field with clipping, at least n_iter
    times, then until the pairs stop changing; radius tol_field, then clip x rms. Then the significance test.
    Returns ``(px, py, i, j)`` or None."""
    rx, ry, fx, fy = np.asarray(ref["x"]), np.asarray(ref["y"]), np.asarray(fld["x"]), np.asarray(fld["y"])
    r0 = r = p.tol_field
    previous = kept = None  # pairs of the last iteration, before and after clipping
    for it in range(p.n_iter + MAX_EXTRA_ITER):
        tx, ty = coo_trans(rx, ry, px, py)
        j, d = nearest_neighbour(tx, ty, fx, fy, r)
        i = np.nonzero(j >= 0)[0]
        j, d = j[i], d[i]
        k = np.lexsort((d, j))  # one to one: the closest reference star for each field star
        first = np.r_[True, j[k][1:] != j[k][:-1]] if len(k) else np.zeros(0, bool)
        i, j = i[k][first], j[k][first]
        if it >= p.n_iter and np.array_equal(i, previous[0]) and np.array_equal(j, previous[1]):
            i, j = kept  # converged: the same pairs as before, the fit is already done
            break
        previous = (i, j)
        if len(i) < MIN_PAIRS:
            return None
        o = p.order or select_order(rx[i], ry[i], fx[j], fy[j], p.max_order)[0]
        px, py = fit_poly(rx[i], ry[i], fx[j], o), fit_poly(rx[i], ry[i], fy[j], o)
        tx, ty = coo_trans(rx[i], ry[i], px, py)
        res = np.hypot(tx - fx[j], ty - fy[j])
        rms = np.sqrt(np.mean(res**2))
        keep = res < max(p.clip * rms, 1e-9)
        i, j = i[keep], j[keep]
        if len(i) < MIN_PAIRS:
            return None
        if len(i) < MIN_PAIRS_PER_TERM * n_terms(o):  # clipping left too few pairs for this order
            o = p.order or select_order(rx[i], ry[i], fx[j], fy[j], p.max_order)[0]
        px, py = fit_poly(rx[i], ry[i], fx[j], o), fit_poly(rx[i], ry[i], fy[j], o)
        kept = (i, j)
        r = min(r0, max(p.clip * rms, min_r))

    # significance: close pairs (leave-one-out residuals: a fit pulls its own pairs together) vs. chance
    tx, ty = coo_trans(rx[i], ry[i], px, py)
    res = np.hypot(tx - fx[j], ty - fy[j]) / (1 - design_qr(rx[i], ry[i], o)[1])
    r_s = r0 / 3
    n_close = int((res < r_s).sum())
    # chance level: the solution shifted, only stars still inside the field
    step = max(1, len(rx) // 5000)  # a subsample is enough
    ax, ay = coo_trans(rx[::step], ry[::step], px, py)
    (x0, x1), (y0, y1) = np.percentile(fx, [1, 99]), np.percentile(fy, [1, 99])
    n_in = ((ax > x0) & (ax < x1) & (ay > y0) & (ay < y1)).sum() * step
    rates = []
    for dx, dy in CHANCE_SHIFTS * 10 * r0:
        sx, sy = ax + dx, ay + dy
        inside = (sx > x0) & (sx < x1) & (sy > y0) & (sy < y1)
        if inside.sum() >= 5:
            rates.append((nearest_neighbour(sx[inside], sy[inside], fx, fy, r_s)[0] >= 0).mean())
    chance = n_in * (np.mean(rates) if rates else 1.0)
    sig = (n_close - chance) / np.sqrt(chance + 1)
    log.debug("refine: %d pairs, %d close, chance %.2f, significance %.1f", len(i), n_close, chance, sig)
    if n_close < p.min_pairs or sig < p.min_significance:
        return None
    return px, py, i, j


# ======================================================================= 6. triangles (few stars)


def triangles(x, y):
    """All triangles: vertices (by opposite side, shortest first), longest side, side ratios, orientation."""
    n = len(x)
    if n < 3:
        return np.zeros((0, 3), int), np.zeros(0), np.zeros((0, 2)), np.zeros(0)
    v = np.array(list(itertools.combinations(range(n), 3)))
    px, py = x[v], y[v]
    # side opposite vertex m connects the two other vertices
    opp = np.stack(
        [np.hypot(px[:, (m + 1) % 3] - px[:, (m + 2) % 3], py[:, (m + 1) % 3] - py[:, (m + 2) % 3]) for m in range(3)],
        axis=1,
    )
    o = np.argsort(opp, axis=1, kind="stable")
    v = np.take_along_axis(v, o, 1)
    sides = np.take_along_axis(opp, o, 1)
    longest = sides[:, 2]
    ratios = sides[:, :2] / np.maximum(longest, 1e-12)[:, None]
    x0, y0 = x[v[:, 0]], y[v[:, 0]]
    cross = (x[v[:, 1]] - x0) * (y[v[:, 2]] - y0) - (y[v[:, 1]] - y0) * (x[v[:, 2]] - x0)
    return v, longest, ratios, np.sign(cross)


def triangle_models(ax, ay, bx, by, s_lo, s_hi, tol, chunk=64):
    """Models ref -> field (``a, b, tx, ty``, see :func:`similarity`) from pairs of triangles of the same shape
    (side ratios), orientation and size (field/reference pixel scale between s_lo and s_hi, +- tol reference px).
    Both lists sorted by shape or by size (whichever gives fewer pairs), field chunks against a window."""
    vr, lr, rr, sr = triangles(ax, ay)
    vf, lf, rf, sf = triangles(bx, by)
    eps = np.clip(0.5 * tol / np.maximum(lf * np.sqrt(s_lo * s_hi), 1e-9), 0.005, 0.05)  # shape tolerance
    best = None
    for kr, lo, hi in ((rr[:, 0], rf[:, 0] - eps, rf[:, 0] + eps), (lr, lf * s_lo - tol, lf * s_hi + tol)):
        o_r, o_f = np.argsort(kr, kind="stable"), np.argsort(lo, kind="stable")
        skr = kr[o_r]
        w = []  # (first field triangle of a chunk, window in the reference)
        for st in range(0, len(vf), chunk):
            c = o_f[st : st + chunk]
            w.append((st, np.searchsorted(skr, lo[c].min(), "left"), np.searchsorted(skr, hi[c].max(), "right")))
        n_pairs = sum((w1 - w0) * min(chunk, len(vf) - st) for st, w0, w1 in w)
        if best is None or n_pairs < best[0]:
            best = n_pairs, o_r, o_f, w
    _, o_r, o_f, windows = best
    vr, lr, rr, sr = vr[o_r], lr[o_r], rr[o_r], sr[o_r]
    vf, lf, rf, sf, eps = vf[o_f], lf[o_f], rf[o_f], sf[o_f], eps[o_f]
    models = [np.zeros((4, 0))]
    for st, w0, w1 in windows:
        e, w = slice(st, st + chunk), slice(w0, w1)
        ok = np.abs(rr[None, w, 0] - rf[e, None, 0]) < eps[e, None]
        ok &= np.abs(rr[None, w, 1] - rf[e, None, 1]) < eps[e, None]
        ok &= sr[None, w] == sf[e, None]
        ok &= (lf[e, None] * s_lo < lr[None, w] + tol) & (lf[e, None] * s_hi > lr[None, w] - tol)
        fi, ri = np.nonzero(ok)
        r3, f3 = vr[w0 + ri], vf[st + fi]  # (M, 3) vertices
        a, b, tx, ty = similarity(ax[r3], ay[r3], bx[f3], by[f3])
        s = np.hypot(a, b)  # = 1 / pixel scale
        good = (s * s_lo <= 1) & (s * s_hi >= 1)
        models.append(np.array([a[good], b[good], tx[good], ty[good]]))
    return np.hstack(models)


def triangle_counts(ref, fld, p: Params, ratio):
    """Numbers of the brightest reference and field stars used for triangles."""
    n_fld = min(len(fld), p.triangle_stars)
    n_ref = int(min(len(ref), max(round(n_fld / ratio), 3), 2.5 * p.triangle_stars))
    return n_ref, n_fld


def initial_triangles(ref, fld, p: Params, ratio, s_lo, s_hi):
    """Step 6: the triangle model supported by most field stars: polynomials ref -> field and the support, or None."""
    n_ref, n_fld = triangle_counts(ref, fld, p, ratio)
    ax, ay = np.asarray(ref["x"])[:n_ref], np.asarray(ref["y"])[:n_ref]
    bx, by = np.asarray(fld["x"])[:n_fld], np.asarray(fld["y"])[:n_fld]
    a, b, tx, ty = triangle_models(ax, ay, bx, by, s_lo, s_hi, p.tol_field * np.sqrt(s_lo * s_hi))
    log.debug("triangles: %d models", len(a))
    if len(a) == 0:
        return None
    support = np.zeros(len(a), int)  # field stars with a predicted reference star within tol_field
    for s in range(0, len(a), 512):
        e = slice(s, s + 512)
        mx = a[e, None] * ax - b[e, None] * ay + tx[e, None]  # (models, reference stars)
        my = b[e, None] * ax + a[e, None] * ay + ty[e, None]
        d = np.hypot(mx[:, :, None] - bx, my[:, :, None] - by).min(1)  # (models, field stars)
        support[e] = (d < p.tol_field).sum(1)
    best = int(np.argmax(support))
    if support[best] < 4:  # 3 = the triangle itself
        return None
    a, b, tx, ty = a[best], b[best], tx[best], ty[best]
    return np.array([tx, a, -b, 0, 0, 0]), np.array([ty, b, a, 0, 0, 0]), int(support[best])


# ======================================================================= 7. final fit


def final_fit(ref, fld, i, j, order=None, max_order=MAX_ORDER):
    """Order (leave-one-out if not given) and polynomials in both directions; rms field -> ref."""
    rx, ry = np.asarray(ref["x"])[i], np.asarray(ref["y"])[i]
    fx, fy = np.asarray(fld["x"])[j], np.asarray(fld["y"])[j]
    o, loo = select_order(rx, ry, fx, fy, max_order) if order is None else (order, {})
    px, py = fit_poly(rx, ry, fx, o), fit_poly(rx, ry, fy, o)
    qx, qy = fit_poly(fx, fy, rx, o), fit_poly(fx, fy, ry, o)
    tx, ty = coo_trans(fx, fy, qx, qy)
    rms = float(np.sqrt(np.mean((tx - rx) ** 2 + (ty - ry) ** 2)))
    return px, py, qx, qy, o, loo, rms


# ======================================================================= driver


def match_levels(ref, fld, p: Params, ratio):
    """Steps 1-6 against one reference: the pyramid levels, then triangles. ``(px, py, i, j)`` or None."""
    if p.method in ("auto", "features"):
        for nb_use in pyramid(ref, fld, p, ratio):
            init = initial_model(ref, fld, p, ratio, nb_use)
            out = None if init is None else refine(ref, fld, p, init[0], init[1])
            if out is not None:
                return out
    if p.method in ("auto", "triangles"):
        init = initial_triangles(ref, fld, p, ratio, p.pixscale / (1 + SCALE_TOL), p.pixscale / (1 - SCALE_TOL))
        return None if init is None else refine(ref, fld, p, init[0], init[1])
    return None


def match_tiles(ref, fld, p: Params):
    """Step 0: steps 1-6 against each reference tile (strict test); the first solution refined on the whole
    reference. ``(px, py, i, j)`` or None."""
    strict = replace(p, min_pairs=max(p.min_pairs, STRICT_MIN_PAIRS),
                     min_significance=max(p.min_significance, STRICT_MIN_SIGNIFICANCE))  # fmt: skip
    for tile in reference_tiles(ref, fld, p.pixscale):
        out = match_levels(tile, fld, strict, p.starratio or area_ratio(tile, fld, p.pixscale))
        if out is not None:
            out = refine(ref, fld, strict, out[0], out[1])  # a tile has the coordinates of the reference
            if out is not None:
                return out
    return None


def match_known_scale(ref, fld, p: Params):
    """Steps 0-6 with a known pixel scale; the mirror image of the reference only if the direct one fails."""
    mirror = ref.copy()
    mirror["y"] = -mirror["y"]
    for r in (ref, mirror):
        ratio = p.starratio or area_ratio(r, fld, p.pixscale)
        out = match_levels(r, fld, p, ratio)
        if out is None and p.tiles and p.method != "triangles" and ratio < TILE_RATIO:
            out = match_tiles(r, fld, p)
        if out is not None:
            return out
    return None


def search_scale(ref, fld, p: Params, lo, hi):
    """Unknown pixel scale in [lo, hi]: the first model on each scale hypothesis (features tolerate about 12%,
    triangles a group of hypotheses), the scale from the model, then the strict test. ``(out, scale)``."""
    strict = replace(p, min_pairs=max(p.min_pairs, STRICT_MIN_PAIRS),
                     min_significance=max(p.min_significance, STRICT_MIN_SIGNIFICANCE))  # fmt: skip
    n = max(1, int(np.ceil(np.log(hi / lo) / np.log(SCALE_STEP))))
    step = (hi / lo) ** (1 / n)
    grid = lo * step ** (np.arange(n) + 0.5)
    centre = 1.0 if lo <= 1 <= hi else np.sqrt(lo * hi)
    grid = grid[np.argsort(np.abs(np.log(grid / centre)), kind="stable")]  # nearest to 1 (or the centre) first
    cell = np.sqrt(step)  # half-width of a hypothesis (factor)
    mirror = ref.copy()
    mirror["y"] = -mirror["y"]

    attempts = []  # (method, scale, (s_lo, s_hi) for triangles)
    if p.method in ("auto", "features"):
        attempts += [("features", s, None) for s in grid]
    if p.method in ("auto", "triangles"):
        groups = []  # [s_lo, s_hi, star numbers]: neighbouring hypotheses with the same numbers of stars
        for s in np.sort(grid):
            c = triangle_counts(ref, fld, p, p.starratio or area_ratio(ref, fld, s))
            if groups and groups[-1][2] == c:
                groups[-1][1] = s
            else:
                groups.append([s, s, c])
        groups.sort(key=lambda g: min(abs(np.log(g[0] / centre)), abs(np.log(g[1] / centre))))
        attempts += [("triangles", np.sqrt(g_lo * g_hi), (g_lo / cell, g_hi * cell)) for g_lo, g_hi, _ in groups]

    tried = []  # (scale, mirrored) already refined
    for method, s, srange in attempts:
        for mirrored, r in ((False, ref), (True, mirror)):
            q = replace(p, pixscale=float(s), tol_field=p.tol_field or p.tol / s)
            ratio = q.starratio or area_ratio(r, fld, s)
            if method == "features":
                nb = int(np.clip(min(len(fld), SEARCH_FIELD_STARS) / max(ratio, 1e-9), q.nb_use or SEARCH_NB_USE,
                                 q.max_nb_use))  # fmt: skip
                init = initial_model(r, fld, q, ratio, nb, scale_tol=SEARCH_SCALE_TOL)
            else:
                init = initial_triangles(r, fld, q, ratio, *srange)
            if init is None or init[2] < (MIN_PAIRS if method == "features" else 4):
                continue
            s_est = 1 / np.hypot(init[0][1], init[1][1])
            log.debug("scale %.4f (%s, mirrored=%s): support %d -> %.5f", s, method, mirrored, init[2], s_est)
            if not lo / cell <= s_est <= hi * cell:
                continue
            if any(m == mirrored and abs(s_est / s_ - 1) < SCALE_TOL / 2 for s_, m in tried):
                continue
            tried.append((s_est, mirrored))
            q = replace(strict, pixscale=float(s_est), tol_field=p.tol_field or p.tol / s_est)
            out = refine(r, fld, q, init[0], init[1])
            if out is not None:
                return out, float(s_est)
    return None, None


def run(ref, fld, p: Params, scale_range=None) -> MatchResult:
    """Match two star tables (columns x, y, mag); ``scale_range=(lo, hi)``: search the pixel scale.
    :class:`MatchError` if nothing significant."""
    tables = []  # copies sorted from the brightest star; "row": row in the input table
    for t in (ref, fld):
        o = np.argsort(np.asarray(t["mag"], float), kind="stable")
        tables.append(Table({"x": np.asarray(t["x"], float)[o], "y": np.asarray(t["y"], float)[o],
                             "mag": np.asarray(t["mag"], float)[o], "row": o}))  # fmt: skip
    ref, fld = tables
    if scale_range is None:
        p = replace(p, tol_field=p.tol_field or p.tol / p.pixscale)
        out = match_known_scale(ref, fld, p)
    else:
        out, s = search_scale(ref, fld, p, *scale_range)
        p = replace(p, pixscale=s or p.pixscale)
    if out is None:
        what = "check pixscale" if scale_range is None else f"no scale in {scale_range[0]:g}-{scale_range[1]:g} found"
        raise MatchError(f"no significant match - {what}")
    i, j = out[2], out[3]
    px, py, qx, qy, o, loo, rms = final_fit(ref, fld, i, j, p.order, p.max_order)
    return MatchResult(XYTransform(qx, qy, px, py), np.asarray(ref["row"])[i], np.asarray(fld["row"])[j], rms, o, loo,
                       p.pixscale, scale_range is not None)  # fmt: skip
