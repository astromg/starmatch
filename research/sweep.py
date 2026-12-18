"""Parameter sweep of the new engine on the synthetic benchmark: one parameter at a time, the others at the
typical values (BASE), for both reference modes (windows, brightest). Known pixel scale.

Every configuration runs on the same cases (research/synthetic.py, fixed seeds). Columns: correct models on the
related scenarios, wrong models there, models on unrelated fields (23a-c, all false), mean / max time per case,
then the correct models of each related scenario.

Run:  python research/sweep.py [cases_per_scenario]      (results: research/synthetic_sweep_results.txt)
"""

import sys
import time

import numpy as np

sys.path.insert(0, "research")
from engine_variants import WEIGHTS_2, VariantMatch  # noqa: E402
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402

BASE = {"pattern_scale": [0.5, 1, 2, 3], "min_candidates": 10, "n_field": 20, "n_feature": 8, "tol": 0.03,
        "scale_tol": 0.05, "min_score": 3, "k_reference": 3}  # fmt: skip

SWEEP = [  # (label, changes to BASE, reference modes)
    ("base", {}, ("windows", "brightest")),
    ("pattern_scale [1,2,3]", {"pattern_scale": [1, 2, 3]}, ("windows", "brightest")),
    ("pattern_scale [1,2,4]", {"pattern_scale": [1, 2, 4]}, ("windows", "brightest")),
    ("pattern_scale [.5,1,2,4,8]", {"pattern_scale": [0.5, 1, 2, 4, 8]}, ("windows", "brightest")),
    ("pattern_scale +density", {"pattern_scale": [0.5, 1, 2, 3, "density"]}, ("windows", "brightest")),
    ("min_candidates 6", {"min_candidates": 6}, ("windows", "brightest")),
    ("min_candidates 20", {"min_candidates": 20}, ("windows", "brightest")),
    ("n_field 10", {"n_field": 10}, ("windows", "brightest")),
    ("n_field 40", {"n_field": 40}, ("windows", "brightest")),
    ("n_feature 6", {"n_feature": 6}, ("windows", "brightest")),
    ("n_feature 12", {"n_feature": 12}, ("windows", "brightest")),
    ("n_feature 20", {"n_feature": 20}, ("windows", "brightest")),
    ("compare weights +-2", {"shift_weights": WEIGHTS_2}, ("windows", "brightest")),
    ("compare position weights", {"positions": True, "min_score": 2.5}, ("windows", "brightest")),
    ("n_feature 20 + weights +-2", {"n_feature": 20, "shift_weights": WEIGHTS_2}, ("windows", "brightest")),
    ("n_feature 20 + position w.", {"n_feature": 20, "positions": True, "min_score": 2.5}, ("windows", "brightest")),
    ("tol 0.02", {"tol": 0.02}, ("windows", "brightest")),
    ("tol 0.05", {"tol": 0.05}, ("windows", "brightest")),
    ("scale_tol 0.03", {"scale_tol": 0.03}, ("windows", "brightest")),
    ("min_score 2", {"min_score": 2}, ("windows", "brightest")),
    ("min_score 4", {"min_score": 4}, ("windows", "brightest")),
    ("k_reference 2", {"k_reference": 2}, ("brightest",)),
    ("k_reference 5", {"k_reference": 5}, ("brightest",)),
]


def run_case(ref, fld, p, s, settings, mode):
    sm = VariantMatch(fld.copy(), ref.copy(), pixscale=s)
    for k, v in settings.items():
        setattr(sm, k, v)
    t0 = time.perf_counter()
    try:
        sm.scan_reference = {"windows": True, "brightest": False}.get(mode)
        sm.run()
        m = sm.model
    except ValueError:
        m = None
    dt = 1e3 * (time.perf_counter() - t0)
    pred = predict(m)
    return verdict(pred, sm.reference, sm.field, p), dt


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cases = [(sc, [simulate(sc, np.random.default_rng([k, t])) for t in range(n)]) for k, sc in enumerate(SCENARIOS)
             if not sc.mirror]  # fmt: skip
    related = [sc for sc, _ in cases if not sc.unrelated]
    head = (f"{n} cases per scenario, known pixel scale. correct (of {n * len(related)}) / wrong / models on unrelated "
            f"fields (of {n * (len(cases) - len(related))}) / time mean (max) ms | correct per scenario: "
            + " ".join(sc.name.split()[0] for sc in related))
    lines = [head]
    print(head, flush=True)
    for mode in ("windows", "brightest"):
        lines.append(f"\n{mode}")
        print(lines[-1], flush=True)
        for label, change, modes in SWEEP:
            if mode not in modes:
                continue
            settings = {**BASE, **change}
            good = bad = false = 0
            per, times = [], []
            for sc, cs in cases:
                c = 0
                for ref, fld, p, s in cs:
                    v, dt = run_case(ref, fld, p, s, settings, mode)
                    times.append(dt)
                    if sc.unrelated:
                        false += v is not None
                    else:
                        c += bool(v)
                        bad += v is False
                if not sc.unrelated:
                    good += c
                    per.append(c)
            line = (f"  {label:28s} {good:4d} {bad:3d} {false:3d}  {np.mean(times):6.0f} ({max(times):6.0f}) | "
                    + " ".join(f"{c:2d}" for c in per))
            print(line, flush=True)
            lines.append(line)
            with open("research/synthetic_sweep_results.txt", "w") as fh:
                fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
