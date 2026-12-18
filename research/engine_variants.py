"""Variants of the new engine (starmatch/engine.py) for the benchmarks; engine.py itself is not changed.

VariantMatch = StarMatch with find_candidates parametrised:
  n_feature      - neighbours in a feature (engine.py: 8)
  shift_weights  - {|rank shift|: weight} of an agreeing element; engine.py = {0: 1, 1: 1} (count, +-1)
  min_score      - score of the best reference feature needed (engine.py: None = automatic, 2 or 3)
  positions      - True: score = position weights (an agreement and a missing agreement at each position)
  pattern_scale  - may contain "density": a radius with about 10 field neighbours (as engine_back)
Weights from research/feature_rank_stats.py: log(p_true(d) / p_random(d)) relative to d = 0 is about
1, 0.9, 0.8, 0.7 for d = 0, 1, 2, 3 in every scenario tried (normal, shallow reference, other band; 8 or 20 stars).
By position: an agreement weighs about the same everywhere (0.9-1), a missing one -0.4 (1st) ... -0.05 (8th).
"""

import numpy as np

from starmatch.engine import StarMatch, star_pattern

WEIGHTS_1 = {0: 1.0, 1: 1.0}  # engine.py
WEIGHTS_2 = {0: 1.0, 1: 0.9, 2: 0.8}  # rank shifts up to 2, statistical weights

# position weights (research/feature_rank_stats.py, normal density): p_true of an agreeing element (+-1) at
# positions 1..n of the feature; p_random about 0.2% everywhere. Score: log(p_true / p_random) for an agreeing
# element, log((1 - p_true) / (1 - p_random)) for one that does not agree; in units of one agreement (log 450).
P_TRUE = {8: [.91, .77, .69, .61, .54, .45, .40, .25],
          20: [.91, .77, .69, .61, .54, .45, .40, .42, .37, .37, .31, .27, .30, .25, .22, .20, .15, .20, .20, .11]}
P_RANDOM = 0.002


def position_weights(n):
    pt = np.array(P_TRUE[n])
    unit = np.log(pt[0] / P_RANDOM)
    return np.log(pt / P_RANDOM) / unit, np.log((1 - pt) / (1 - P_RANDOM)) / unit  # (agree, not agree)


def compare_weighted(f1, f2, err, weights):
    """(agree, score): agreeing elements (i, j) of f1, f2 with |i - j| in weights (the smallest shift first)
    and the sum of their weights."""
    x1, y1, x2, y2 = f1["axis0"], f1["axis1"], f2["axis0"], f2["axis1"]
    n_max = min(len(x1), len(x2))
    shifts = [0]
    for d in range(1, max(weights) + 1):
        shifts += [d, -d]
    agree, score = [], 0.0
    for i in range(n_max):
        for d in shifts:
            j = i + d
            if 0 <= j < n_max and abs(x1[i] - x2[j]) < err and abs(y1[i] - y2[j]) < err:
                agree.append((i, j))
                score += weights[abs(d)]
                break
    return agree, score


def compare_positions(f1, f2, err, w_agree, w_miss):
    """(agree, score): agreeing elements (i, j) as engine.compare_pattern (+-1) and the sum of the position
    weights: w_agree[i] for an agreeing element i of f1, w_miss[i] for one that does not agree."""
    x1, y1, x2, y2 = f1["axis0"], f1["axis1"], f2["axis0"], f2["axis1"]
    n_max = min(len(x1), len(x2))
    agree, score = [], 0.0
    for i in range(n_max):
        for d in (0, 1, -1):
            j = i + d
            if 0 <= j < n_max and abs(x1[i] - x2[j]) < err and abs(y1[i] - y2[j]) < err:
                agree.append((i, j))
                score += w_agree[i]
                break
        else:
            score += w_miss[i]
    return agree, score


class VariantMatch(StarMatch):
    n_feature = 8
    shift_weights = WEIGHTS_1
    positions = False  # True: position weights instead of shift_weights
    n_circle = 30  # as engine.py

    def find_candidates(self, scan_reference):
        fx, fy = np.asarray(self.field["x"]), np.asarray(self.field["y"])
        n = self.n_feature
        w_agree, w_miss = position_weights(n) if self.positions else (None, None)
        scales = []
        for fs in self.pattern_scale:
            if fs == "density":  # radius with about 10 neighbours, as engine_back
                density = len(fx) / max(np.ptp(fx) * np.ptp(fy), 1e-9)
                fs = self.radius0 / (0.5 * (10 / density) ** 0.5)
            scales.append(fs)
        for fs in scales:
            n_f = max(int(self.n_circle * np.ptp(fx) * np.ptp(fy) / (np.pi * (self.radius0 / fs) ** 2)), self.n_field)
            n_r = max(int(n_f * self.area_ratio), 3)
            fxd, fyd, reference = fx[:n_f], fy[:n_f], self.reference[:n_r]  # depth as engine.py
            if scan_reference:
                r_sfl = self.scan_patterns(reference, self.reference_radius0 / fs, n=n)
            else:
                r_sfl = self.brightest_patterns(reference, self.reference_radius0 / fs, self.n_reference, n=n)
            for fi in range(0, min(self.n_field, len(fxd))):
                ff = star_pattern(fxd, fyd, fxd[fi], fyd[fi], self.radius0 / fs, n=n)
                for mirror in self.mirror_list:  # x -> -x changes only the sign of axis1
                    fm = {**ff, "axis1": mirror * np.asarray(ff["axis1"])}
                    s_max, ri_max, agree_max = 0, None, []
                    for ri, rf in r_sfl.items():
                        fkr, rkr = ff["axis_length"], rf["axis_length"]
                        if fkr == 0 or rkr == 0:
                            continue
                        if rkr / fkr < self.scale_lo or rkr / fkr > self.scale_hi:
                            continue
                        if self.positions:
                            agree, score = compare_positions(fm, rf, self.tol, w_agree, w_miss)
                        else:
                            agree, score = compare_weighted(fm, rf, self.tol, self.shift_weights)
                        if score > s_max:
                            s_max, ri_max, agree_max = score, ri, agree
                    if s_max >= self.score:
                        rf = r_sfl[ri_max]
                        pairs = [(fi, ri_max), (ff["idx"][0], rf["idx"][0])]
                        pairs += [(ff["idx"][i + 1], rf["idx"][j + 1]) for i, j in agree_max]
                        for f_star, r_star in pairs:
                            self.candidates[mirror][f_star] = {"reference": r_star, "pattern_scale": fs}
                if max(len(c) for c in self.candidates.values()) > self.min_candidates:
                    break
            if max(len(c) for c in self.candidates.values()) > self.min_candidates:
                break


# name -> settings of VariantMatch (class attributes) and of run()
VARIANTS = {
    "engine": {},
    "weights +-2": {"shift_weights": WEIGHTS_2},
    "n=20": {"n_feature": 20},
    "n=20 weights +-2": {"n_feature": 20, "shift_weights": WEIGHTS_2},
    "position weights": {"positions": True, "min_score": 2.5},
    "n=20 position weights": {"n_feature": 20, "positions": True, "min_score": 2.5},
}


def make(name, field, reference, pixscale, reference_mode=None):
    """A VariantMatch with the settings of VARIANTS[name]; reference_mode None = automatic."""
    sm = VariantMatch(field, reference, pixscale=pixscale)
    sm.scan_reference = {"windows": True, "brightest": False}.get(reference_mode)
    for k, v in VARIANTS[name].items():
        setattr(sm, k, v)
    return sm


if __name__ == "__main__":  # the "engine" variant must give the same model as engine.py
    import sys

    sys.path.insert(0, "research")
    from synthetic import SCENARIOS, simulate

    same = total = 0
    for k, sc in enumerate(SCENARIOS[:12]):
        for t in range(3):
            ref, fld, p, s = simulate(sc, np.random.default_rng([k, t]))
            a = StarMatch(fld.copy(), ref.copy(), pixscale=s)
            b = make("engine", fld.copy(), ref.copy(), s)
            for m in (a, b):
                try:
                    m.run()
                except ValueError:
                    m.model = None
            ma, mb = a.model, b.model
            total += 1
            same += (ma is None and mb is None) or (
                ma is not None and mb is not None and np.array_equal(ma["field_idx"], mb["field_idx"]))
    print(f"variant 'engine' == engine.py: {same}/{total} cases")
