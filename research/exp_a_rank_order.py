"""Experiment A: how stable is the brightness order of neighbours between two star lists?

Theory: if the luminosity function near the bright end is N(<m) ~ 10^(alpha m), the gaps between the
brightest, 2nd, 3rd ... star in any neighbourhood are exponential with mean 1 / (i * alpha * ln10)
(i = rank). With a scatter ``sigma`` of the magnitude difference between the two lists (noise, colour),
the probability that ranks i and i+1 swap is

    P_swap(i) = E[ Phi(-gap / sigma) ],   gap ~ Exp(rate = i * alpha * ln10)

which does not depend on depth or on the number of neighbours.

Measured on real pairs, for the 400 brightest reference stars with a counterpart:
  - alpha (slope of log10 N(<m)) and sigma (robust scatter of m_field - m_ref, matched stars),
  - mean gaps between ranks 1-2, 2-3, 3-4 of neighbours inside the feature radius,
  - P(rank i neighbour keeps rank i in the field), matched neighbours only (pure order noise),
  - P(brightest field star in the radius is the counterpart of the brightest reference one), with all
    detected field stars (what the algorithm really sees: also missing/extra stars).
"""

import numpy as np
from common import PAIRS, load_pair, true_partner
from scipy.stats import norm

N_BRIGHT = 400
NB_RADIUS = 10  # mean number of neighbours in the radius, as Params.nbStarsRadius


def luminosity_slope(mag):
    """Slope alpha of log10 N(<m) for the given (brightest) stars, between the 5th and 95th percentile."""
    m = np.sort(mag)
    n = np.arange(1, len(m) + 1)
    lo, hi = int(0.05 * len(m)), int(0.95 * len(m))
    return np.polyfit(m[lo:hi], np.log10(n[lo:hi]), 1)[0]


def p_swap(rate, sigma):
    """E[Phi(-g/sigma)] for g ~ Exp(rate) (numerical integral)."""
    g = np.linspace(0, 20 / rate, 20001)
    return np.trapezoid(rate * np.exp(-rate * g) * norm.cdf(-g / sigma), g)


def run(name):
    ref, fld, pixscale, truth = load_pair(name)
    partner = true_partner(ref, fld, truth)

    bright = np.argsort(ref.mag)[:N_BRIGHT]  # population used by the algorithm
    bright = bright[partner[bright] >= 0]
    dm = fld.mag[partner[bright]] - ref.mag[bright]
    sigma = 1.4826 * np.median(np.abs(dm - np.median(dm)))
    alpha = luminosity_slope(ref.mag[np.argsort(ref.mag)[:N_BRIGHT]])
    rate = alpha * np.log(10)

    area = np.ptp(ref.x[bright]) * np.ptp(ref.y[bright])
    radius = 0.5 * np.sqrt(NB_RADIUS / (len(bright) / area))

    # all field stars down to the depth of the reference population
    fbright = np.nonzero(fld.mag <= fld.mag[partner[bright]].max())[0]
    gaps = {1: [], 2: [], 3: []}
    keep = {1: [], 2: [], 3: [], 4: []}
    axis_same = []
    for s in bright:
        d = np.hypot(ref.x[bright] - ref.x[s], ref.y[bright] - ref.y[s])
        nb = bright[(d > 0) & (d < radius)]
        nb = nb[np.argsort(ref.mag[nb])]  # brightness order in the reference
        if len(nb) < 2:
            continue
        for i in gaps:
            if len(nb) > i:
                gaps[i].append(ref.mag[nb[i]] - ref.mag[nb[i - 1]])
        order_fld = nb[np.argsort(fld.mag[partner[nb]])]  # same stars, field order
        for i in keep:
            if len(nb) >= i:
                keep[i].append(order_fld[i - 1] == nb[i - 1])
        # realistic: brightest of *all* field stars around the counterpart
        fx, fy = fld.x[partner[s]], fld.y[partner[s]]
        df = np.hypot(fld.x[fbright] - fx, fld.y[fbright] - fy)
        fnb = fbright[(df > 0) & (df < radius / pixscale)]
        if len(fnb):
            axis_same.append(fnb[np.argmin(fld.mag[fnb])] == partner[nb[0]])

    print(f"\n=== {name}:  alpha={alpha:.2f}  sigma(dm)={sigma:.3f} mag  radius={radius:.0f} px")
    print("  rank gap   measured   theory 1/(i alpha ln10)")
    for i, g in gaps.items():
        print(f"   {i}-{i + 1}       {np.mean(g):5.2f}      {1 / (i * rate):5.2f}")
    print("  rank i kept (matched neighbours only)   measured   theory ~ 1 - P_swap(i-1) - P_swap(i)")
    for i, k in keep.items():
        th = 1 - p_swap(i * rate, sigma * np.sqrt(2)) - (p_swap((i - 1) * rate, sigma * np.sqrt(2)) if i > 1 else 0)
        print(f"   {i}                                       {np.mean(k):5.2f}      {th:5.2f}")
    print(f"  brightest neighbour = same star, all detected field stars: {np.mean(axis_same):.2f}")


if __name__ == "__main__":
    for name in PAIRS:
        run(name)
