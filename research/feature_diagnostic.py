"""Diagnostic of the feature step: where the true pair of features is lost, at every pattern scale.

engine.py settings, known pixel scale, every pattern scale computed in full (no breaks). For every field centre
(the n_field brightest field stars, as find_candidates) with a true counterpart in the reference depth n_r:
  centre    the counterpart has a reference feature (windows: brightest in a window; brightest: among n_reference)
  rank<=k   the counterpart has at most k brighter reference stars within the radius (k = 0: locally brightest;
            k = 1, 2: what several centres per window could reach)
  axis      the field and reference features of the true pair have the same axis star (every centre, also
            without a reference feature)
  top3      the field axis star is among the 3 brightest reference neighbours (several axes per reference centre)
  score     with the same axis and scale: agreeing elements >= score
  win       centre, axis and score: the true reference feature is also the best one (what the engine takes)
  ok/case   correct candidates per case (the engine's best reference feature is the true one, s_max >= score)
Axis lost (part of all centres): field axis star not in the reference depth (f miss); reference axis star outside
the field (edge) or inside but not detected in the field (r miss); counterpart beyond the depth of the other list
(depth); both there, other brightness order (order).
Also wrong candidates per case (s_max >= score, not the true star; any field centre) and reference features per case.

Run: python research/feature_diagnostic.py [cases] [scenario numbers, e.g. 2,7,14]
     (results of the default run: research/feature_diagnostic_results.txt)
"""

import sys
from collections import Counter

import numpy as np

from starmatch.engine import StarMatch, compare_pattern, star_pattern

sys.path.insert(0, "research")
from synthetic import SCENARIOS, simulate  # noqa: E402

COLS = ["centre", "rank<=0", "rank<=1", "rank<=2", "axis", "top3", "f miss", "edge", "r miss", "depth", "order",
        "score", "win"]  # fmt: skip


def setup(sm):
    """run() up to find_candidates for the known pixel scale (keep in step with engine.py)."""
    sm.field.sort("mag")
    sm.reference.sort("mag")
    sm.score = sm.min_score or (2 if len(sm.field) <= 25 else 3)
    sm.radius0 = max(np.ptp(sm.field["x"]), np.ptp(sm.field["y"])) / 2
    sm.scale = sm.pixscale
    sm.reference_radius0 = sm.radius0 * sm.scale
    sm.scale_lo, sm.scale_hi = sm.scale * (1 - sm.scale_tol), sm.scale * (1 + sm.scale_tol)
    field_area = np.ptp(sm.field["x"]) * np.ptp(sm.field["y"]) * sm.scale**2
    reference_area = np.ptp(sm.reference["x"]) * np.ptp(sm.reference["y"])
    sm.n_reference = int(sm.k_reference * sm.n_field * max(reference_area / field_area, 1))
    sm.area_ratio = reference_area / field_area
    n_stars = min(len(sm.field), len(sm.reference) / sm.area_ratio)
    sm.scan = n_stars > 30 if sm.scan_reference is None else sm.scan_reference


def diagnose(ref, fld, s, out):
    """Adds the counts of one case to out[pattern scale] (Counter)."""
    sm = StarMatch(fld, ref, pixscale=s)
    if len(fld) < 3 or len(ref) < 3:
        return
    setup(sm)
    fx, fy = np.asarray(fld["x"], float), np.asarray(fld["y"], float)
    rx_all, ry_all = np.asarray(ref["x"], float), np.asarray(ref["y"], float)
    rows = {v: k for k, v in enumerate(np.asarray(ref["sky"]))}
    f2r = np.array([rows.get(v, -1) for v in np.asarray(fld["sky"])])
    r2f = np.full(len(ref), -1)
    r2f[f2r[f2r >= 0]] = np.flatnonzero(f2r >= 0)
    # true transform reference -> field frame, for the field edge
    t = f2r >= 0
    p, q, x0, y0 = sm.fit_similarity(fx[t], fy[t], rx_all[f2r[t]], ry_all[f2r[t]])
    dx, dy = rx_all - x0, ry_all - y0
    u, v = (p * dx + q * dy) / (p * p + q * q), (-q * dx + p * dy) / (p * p + q * q)
    outside = (u < fx.min()) | (u > fx.max()) | (v < fy.min()) | (v > fy.max())

    for fs in sm.pattern_scale:
        c = out.setdefault(fs, Counter())
        c["cases"] += 1
        n_f = max(int(sm.n_circle * np.ptp(fx) * np.ptp(fy) / (np.pi * (sm.radius0 / fs) ** 2)), sm.n_field)
        n_r = max(int(n_f * sm.area_ratio), 3)
        fxd, fyd = fx[:n_f], fy[:n_f]
        reference = sm.reference[:n_r]
        rx, ry = rx_all[:n_r], ry_all[:n_r]
        radius = sm.reference_radius0 / fs
        if sm.scan:
            r_sfl = sm.scan_patterns(reference, radius, n=8)
        else:
            r_sfl = sm.brightest_patterns(reference, radius, sm.n_reference, n=8)
        c["nref"] += len(r_sfl)
        for fi in range(min(sm.n_field, len(fxd))):
            ff = star_pattern(fxd, fyd, fxd[fi], fyd[fi], sm.radius0 / fs, n=8)
            s_max, ri_max = 0, None  # the engine's choice
            for k, rf in r_sfl.items():
                if ff["axis_length"] == 0 or rf["axis_length"] == 0:
                    continue
                if not sm.scale_lo <= rf["axis_length"] / ff["axis_length"] <= sm.scale_hi:
                    continue
                a = len(compare_pattern(ff, rf, err=sm.tol))
                if a > s_max:
                    s_max, ri_max = a, k
            ri = f2r[fi]
            if s_max >= sm.score:
                c["ok" if ri_max == ri else "wrong"] += 1
            if ri < 0 or ri >= n_r:
                continue
            c["n"] += 1
            rank = ((rx[:ri] - rx[ri]) ** 2 + (ry[:ri] - ry[ri]) ** 2 < radius**2).sum()
            for k in range(3):
                c[f"rank<={k}"] += rank <= k
            centre = ri in r_sfl
            c["centre"] += centre
            rf = r_sfl[ri] if centre else star_pattern(rx, ry, rx[ri], ry[ri], radius, n=8)
            if len(ff["idx"]) == 0 or len(rf["idx"]) == 0:
                continue
            fa, ra = ff["idx"][0], rf["idx"][0]
            axis = f2r[fa] == ra
            c["axis"] += axis
            c["top3"] += f2r[fa] in rf["idx"][:3]
            if not axis:
                if f2r[fa] < 0 or f2r[fa] >= n_r:
                    c["f miss"] += 1
                elif r2f[ra] < 0:
                    c["edge" if outside[ra] else "r miss"] += 1
                elif r2f[ra] >= n_f:
                    c["depth"] += 1
                else:
                    c["order"] += 1
                continue
            good_scale = sm.scale_lo <= rf["axis_length"] / ff["axis_length"] <= sm.scale_hi
            score = good_scale and len(compare_pattern(ff, rf, err=sm.tol)) >= sm.score
            c["n_axis"] += 1
            c["score"] += score
            if score and centre:
                c["n_win"] += 1
                c["win"] += ri_max == ri


def line(label, c):
    n = max(c["n"], 1)
    pct = [100 * c[k] / n for k in COLS[:-2]] + [100 * c["score"] / max(c["n_axis"], 1),
                                                 100 * c["win"] / max(c["n_win"], 1)]  # fmt: skip
    per = [c[k] / max(c["cases"], 1) for k in ("n", "ok", "wrong", "nref")]
    return f"{label:30s}{per[0]:6.1f}" + "".join(f"{x:8.0f}" for x in pct) + "".join(f"{x:8.1f}" for x in per[1:])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    chosen = [sc for sc in SCENARIOS if not sc.unrelated and not sc.mirror]
    if len(sys.argv) > 2:
        chosen = [sc for sc in chosen if sc.name.split()[0] in sys.argv[2].split(",")]
    head = (f"{n} cases per scenario, known pixel scale; n: field centres with a counterpart per case; "
            "% of n (score: of the same axis, win: of centre+axis+score); ok, wrong, nref per case\n"
            f"{'scenario, pattern scale':30s}{'n':>6s}" + "".join(f"{k:>8s}" for k in COLS)
            + "".join(f"{k:>8s}" for k in ("ok", "wrong", "nref")))  # fmt: skip
    lines = [head]
    print(head, flush=True)
    total = {}
    for sc in chosen:
        out = {}
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([SCENARIOS.index(sc), t]))
            diagnose(ref, fld, s, out)
        for fs, c in out.items():
            lines.append(line(f"{sc.name[:24]}  {fs:g}", c))
            total.setdefault(fs, Counter()).update(c)
            print(lines[-1], flush=True)
    lines.append("")
    for fs, c in total.items():
        lines.append(line(f"all scenarios  {fs:g}", c))
    text = "\n".join(lines)
    print("\n".join(lines[-len(total):]))
    if len(sys.argv) <= 2:
        with open("research/feature_diagnostic_results.txt", "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
