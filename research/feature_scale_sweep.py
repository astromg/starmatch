"""pattern_scale lists of the current engine (automatic mode, depth selection) and engine_back steps 1-4, with time.

Synthetic benchmark (research/synthetic.py), known pixel scale, all scenarios but the mirror. Per scenario: correct
models (wrong; on unrelated fields: false models) and the median time ms; totals: correct / wrong / false, median,
mean and total time.

Run:  python research/feature_scale_sweep.py [cases]     (results: research/feature_scale_results.txt)
"""

import sys
import time

import numpy as np

sys.path.insert(0, "research")
from engine_variants import VariantMatch  # noqa: E402
from synthetic import SCENARIOS, predict, run_back_steps, simulate, verdict  # noqa: E402

LISTS = [[0.5, 1, 2, 4, 8], [0.7, 1, 1.5, 3, 9], [1, 2, 4, 8], [0.5, 1, 2, 4], [0.7, 1.4, 2.8, 5.6, 11],
         [1, 1.5, 2.2, 3.4, 5, 7.6], [0.5, 1, 2, 4, 8, 16]]  # fmt: skip


def new(scales):
    def run(ref, fld, p, s):
        sm = VariantMatch(fld.copy(), ref.copy(), pixscale=s)
        sm.pattern_scale = scales
        t0 = time.perf_counter()
        try:
            sm.run()
            m = sm.model
        except ValueError:
            m = None
        dt = 1e3 * (time.perf_counter() - t0)
        pred = predict(m)
        return verdict(pred, sm.reference, sm.field, p), dt

    return run


def back(ref, fld, p, s):
    r, f = ref.copy(), fld.copy()
    r.sort("mag")
    f.sort("mag")
    t0 = time.perf_counter()
    pred = run_back_steps(r, f, s)
    return verdict(pred, r, f, p), 1e3 * (time.perf_counter() - t0)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    engines = {"back 1-4": back, **{str(sc).replace(" ", ""): new(sc) for sc in LISTS}}
    cases = [(sc, [simulate(sc, np.random.default_rng([k, t])) for t in range(n)]) for k, sc in enumerate(SCENARIOS)
             if not sc.mirror]  # fmt: skip
    res = {e: [] for e in engines}  # per scenario: (good, bad, times)
    for sc, cs in cases:
        for e, fn in engines.items():
            good = bad = 0
            times = []
            for ref, fld, p, s in cs:
                v, dt = fn(ref, fld, p, s)
                times.append(dt)
                if sc.unrelated:
                    bad += v is not None
                else:
                    good += bool(v)
                    bad += v is False
            res[e].append((good, bad, times))
        print(sc.name, flush=True)
    lines = [f"{n} cases per scenario, known pixel scale: correct (wrong / false) median ms", f"{'scenario':24s}"
             + "".join(f"{e:>24s}" for e in engines)]  # fmt: skip
    for k, (sc, _) in enumerate(cases):
        lines.append(f"{sc.name[:24]:24s}" + "".join(
            f"{f'{r[k][0]:2d} ({r[k][1]}) {np.median(r[k][2]):6.0f}':>24s}" for r in res.values()))
    rel = [k for k, (sc, _) in enumerate(cases) if not sc.unrelated]
    unr = [k for k, (sc, _) in enumerate(cases) if sc.unrelated]
    for label, f in [("correct", lambda r: sum(r[k][0] for k in rel)), ("wrong", lambda r: sum(r[k][1] for k in rel)),
                     ("false (unrelated)", lambda r: sum(r[k][1] for k in unr)),
                     ("median ms", lambda r: np.median([t for x in r for t in x[2]])),
                     ("mean ms", lambda r: np.mean([t for x in r for t in x[2]])),
                     ("total s, related", lambda r: sum(sum(r[k][2]) for k in rel) / 1e3),
                     ("total s, unrelated", lambda r: sum(sum(r[k][2]) for k in unr) / 1e3)]:  # fmt: skip
        lines.append(f"{label:24s}" + "".join(f"{f(r):>24.1f}" for r in res.values()))
    text = "\n".join(lines)
    print(text)
    with open("research/feature_scale_results.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
