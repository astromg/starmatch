"""The current engine.py against engine_back, known and unknown pixel scale, first model only (no refine).

Engines: new engine (engine.py as it is, automatic settings), engine_back steps 1-4 (pyramid, first model);
unknown pixel scale: new engine with pixscale=None (scales 0.2-5 every 1.2, min_model 6) and engine_back's scale
search reduced to the same stage (features on every scale hypothesis nearest to 1 first, the first model with
>= MIN_PAIRS agreeing candidates; no triangles, mirror or refine). Synthetic benchmark, all scenarios but the
mirror (engine_back steps 1-4 do not handle it; see research/mirror.py).

Times are also split by outcome: cases where both engines of a pair (known: new / back 1-4, unknown: new / back)
found the correct model, only the new one, only engine_back, neither (related fields), and unrelated fields.

Run:  python research/final_compare.py [cases]     (results: research/final_compare_results.txt)
"""

import sys
import time
from dataclasses import replace

import numpy as np

from starmatch import engine_back as eb
from starmatch.engine import StarMatch

sys.path.insert(0, "research")
from synthetic import SCENARIOS, predict, run_back_steps, simulate, verdict  # noqa: E402


def new(unknown):
    def run(ref, fld, s):
        sm = StarMatch(fld, ref, pixscale=None if unknown else s)
        try:
            sm.run()
        except ValueError:
            return None
        m = sm.model
        return predict(m)

    return run


def back_unknown(ref, fld, s, lo=0.2, hi=5.0):
    """engine_back.search_scale up to the first model: features only, no mirror, no refine."""
    p = eb.Params()
    n = max(1, int(np.ceil(np.log(hi / lo) / np.log(eb.SCALE_STEP))))
    step = (hi / lo) ** (1 / n)
    grid = lo * step ** (np.arange(n) + 0.5)
    grid = grid[np.argsort(np.abs(np.log(grid)), kind="stable")]
    for g in grid:
        q = replace(p, pixscale=float(g), tol_field=p.tol / g)
        ratio = eb.area_ratio(ref, fld, g)
        nb = int(np.clip(min(len(fld), eb.SEARCH_FIELD_STARS) / max(ratio, 1e-9), eb.SEARCH_NB_USE, q.max_nb_use))
        init = eb.initial_model(ref, fld, q, ratio, nb, scale_tol=eb.SEARCH_SCALE_TOL)
        if init is None or init[2] < eb.MIN_PAIRS:
            continue
        (tx, a, *_), (ty, b, *_) = init[0], init[1]  # ref -> field
        det = a * a + b * b
        return lambda x, y: ((a * (x - tx) + b * (y - ty)) / det, (-b * (x - tx) + a * (y - ty)) / det)
    return None


ENGINES = {"new, known": new(False), "back 1-4, known": run_back_steps, "new, unknown": new(True),
           "back, unknown": back_unknown}  # fmt: skip


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cases = [(sc, [simulate(sc, np.random.default_rng([k, t])) for t in range(n)]) for k, sc in enumerate(SCENARIOS)
             if not sc.mirror]  # fmt: skip
    res = {e: [] for e in ENGINES}
    per = {e: [] for e in ENGINES}  # every case: (related, correct, time)
    for sc, cs in cases:
        for e, fn in ENGINES.items():
            good = bad = 0
            times = []
            for ref, fld, p, s in cs:
                r, f = ref.copy(), fld.copy()
                r.sort("mag")
                f.sort("mag")
                t0 = time.perf_counter()
                pred = fn(r, f, s)
                times.append(1e3 * (time.perf_counter() - t0))
                v = verdict(pred, r, f, p)
                per[e].append((not sc.unrelated, bool(v) and not sc.unrelated, times[-1]))
                if sc.unrelated:
                    bad += v is not None
                else:
                    good += bool(v)
                    bad += v is False
            res[e].append((good, bad, times))
        print(sc.name, flush=True)
    lines = [f"{n} cases per scenario: correct (wrong; unrelated: false) median ms", f"{'scenario':24s}"
             + "".join(f"{e:>22s}" for e in ENGINES)]  # fmt: skip
    for k, (sc, _) in enumerate(cases):
        lines.append(f"{sc.name[:24]:24s}" + "".join(
            f"{f'{r[k][0]:2d} ({r[k][1]}) {np.median(r[k][2]):6.0f}':>22s}" for r in res.values()))
    rel = [k for k, (sc, _) in enumerate(cases) if not sc.unrelated]
    unr = [k for k, (sc, _) in enumerate(cases) if sc.unrelated]
    rows = [("correct", lambda r: sum(r[k][0] for k in rel)), ("wrong", lambda r: sum(r[k][1] for k in rel)),
            ("false (unrelated)", lambda r: sum(r[k][1] for k in unr)),
            ("median ms", lambda r: np.median([t for x in r for t in x[2]])),
            ("mean ms", lambda r: np.mean([t for x in r for t in x[2]])),
            ("total s, related", lambda r: sum(sum(r[k][2]) for k in rel) / 1e3),
            ("total s, unrelated", lambda r: sum(sum(r[k][2]) for k in unr) / 1e3)]  # fmt: skip
    for label, f in rows:
        lines.append(f"{label:24s}" + "".join(f"{f(r):>22.1f}" for r in res.values()))
    lines.append("\ntime by outcome: cases, median / mean ms of the new engine and of engine_back")
    for new_e, back_e in (("new, known", "back 1-4, known"), ("new, unknown", "back, unknown")):
        a, b = np.array(per[new_e]), np.array(per[back_e])
        rel = a[:, 0] == 1
        groups = [("both correct", rel & (a[:, 1] == 1) & (b[:, 1] == 1)),
                  ("only new correct", rel & (a[:, 1] == 1) & (b[:, 1] == 0)),
                  ("only engine_back correct", rel & (a[:, 1] == 0) & (b[:, 1] == 1)),
                  ("neither (related)", rel & (a[:, 1] == 0) & (b[:, 1] == 0)), ("unrelated fields", ~rel)]
        lines.append(f"  {new_e} / {back_e}")
        for label, k in groups:
            if k.any():
                lines.append(f"    {label:26s} {k.sum():4d}   new {np.median(a[k, 2]):6.1f} / {np.mean(a[k, 2]):6.1f}"
                             f"   back {np.median(b[k, 2]):6.1f} / {np.mean(b[k, 2]):6.1f}")
    text = "\n".join(lines)
    print(text)
    with open("research/final_compare_results.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
