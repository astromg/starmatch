"""Calibration for change 1: how informative is a hit at element k of a feature?

For true pairs (reference feature, feature of its real counterpart) and for random pairs, the
probability that element k agrees (same rule as feature_scores: element k, k-1 or k+1 within the
tolerance). The log-likelihood ratio log(P_true / P_random) is the statistically right weight of a hit.
"""

import numpy as np
from common import PAIRS, load_pair, true_partner

from starmatch.core import Params, area_ratio, local_features

P = Params()
K = 20


def hits(f1, f2, err):
    """(S, K) hit table for row-aligned features f1[s] vs f2[s] (rule of feature_scores)."""
    x1, y1, n1 = f1
    x2, y2, n2 = f2
    k = min(x1.shape[1], x2.shape[1], K)
    x1, y1, x2, y2 = x1[:, :k], y1[:, :k], x2[:, :k], y2[:, :k]
    h = np.zeros(x1.shape, bool)
    with np.errstate(invalid="ignore"):
        for s in (-1, 0, 1):
            xs, ys = np.roll(x2, s, 1), np.roll(y2, s, 1)
            if s == 1:
                xs[:, 0] = np.nan
            if s == -1:
                xs[:, -1] = np.nan
            h |= (np.abs(x1 - xs) < err) & (np.abs(y1 - ys) < err)
    valid = np.arange(k)[None, :] < np.minimum(n1, n2)[:, None]
    return h, valid


def run():
    tot = {"true": np.zeros(K), "random": np.zeros(K)}
    cnt = {"true": np.zeros(K), "random": np.zeros(K)}
    rng = np.random.default_rng(0)
    for name in PAIRS:
        ref, fld, pixscale, truth = load_pair(name)
        partner = true_partner(ref, fld, truth)
        ratio = area_ratio(ref, fld, pixscale)
        n_ref = int(min(len(ref.x), P.nb_use, len(fld.x) / ratio))
        ro = np.argsort(ref.mag, kind="stable")[:n_ref]
        fo = np.argsort(fld.mag, kind="stable")[: int(round(n_ref * ratio))]
        ax, ay, bx, by = ref.x[ro], ref.y[ro], fld.x[fo], fld.y[fo]
        radius = 0.5 * (P.nbStarsRadius / (len(ax) / (np.ptp(ax) * np.ptp(ay)))) ** 0.5
        rank = np.full(len(fld.x), -1)
        rank[fo] = np.arange(len(fo))
        s_ref = np.nonzero(rank[np.maximum(partner[ro], 0)] * (partner[ro] >= 0) >= 0)[0][:150]
        s_ref = s_ref[partner[ro[s_ref]] >= 0]
        s_fld = rank[partner[ro[s_ref]]]
        fr = local_features(ax[s_ref], ay[s_ref], ax, ay, radius)
        ff = local_features(bx[s_fld], by[s_fld], bx, by, radius / pixscale)
        perm = rng.permutation(len(s_fld))
        ffr = tuple(a[perm] for a in ff)
        for kind, other in (("true", ff), ("random", ffr)):
            h, v = hits(fr, other, P.starlist_error)
            k = h.shape[1]
            tot[kind][:k] += (h & v).sum(0)
            cnt[kind][:k] += v.sum(0)
    pt, pr = tot["true"] / cnt["true"], tot["random"] / cnt["random"]
    print(" k   P(hit|true)  P(hit|random)  log ratio   current weight (n-k, n=20)")
    for k in range(K):
        print(f"{k:2d}   {pt[k]:8.3f}     {pr[k]:8.3f}     {np.log(pt[k] / pr[k]):6.2f}      {K - k:3d}")


if __name__ == "__main__":
    run()
