"""Why do small fields fail? Success (base algorithm) as a function of the number of field stars that
really have a counterpart in the reference - the information available - over the hard scenarios."""

import numpy as np
from benchmark import correct, make
from common import PAIRS, load_pair, true_partner

from starmatch import match
from starmatch.core import MatchError

SCENARIOS = ["small 1/36", "few 6", "few 8", "few 10", "Gaia-like few 12", "Gaia-like small+sat"]
BINS = [(0, 5), (5, 8), (8, 11), (11, 15), (15, 25), (25, 10**6)]


def run(trials=20):
    rng = np.random.default_rng(5)
    stats = {b: [0, 0] for b in BINS}
    for name in PAIRS:
        ref, fld, ps, truth = load_pair(name)
        partner = true_partner(ref, fld, truth)
        inv = match(ref, fld, ps).transform.field_to_ref
        for sc in SCENARIOS:
            for _ in range(trials):
                r, f, ri, fi = make(sc, ref, fld, inv, rng)
                n_true = np.isin(fi, partner[ri][partner[ri] >= 0]).sum()  # field stars with a partner
                try:
                    ok = correct(match(r, f, ps), partner, ri, fi) >= 0.8
                except MatchError:
                    ok = False
                b = next(b for b in BINS if b[0] <= n_true < b[1])
                stats[b][0] += ok
                stats[b][1] += 1
    print("field stars with a counterpart   solved")
    for (lo, hi), (ok, n) in stats.items():
        if n:
            print(f"  {lo:3d}-{min(hi - 1, 999):<4d}                      {ok:3d}/{n:<3d} ({100 * ok / n:3.0f}%)")


if __name__ == "__main__":
    run()
