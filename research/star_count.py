"""Reference mode and min_score versus the number of stars: where to switch automatically.

Synthetic data (research/synthetic.py), default perturbations, known pixel scale, the new engine with the typical
settings (research/sweep.py BASE). Cells: field stars x reference size (side 2x = area 4x, area 10x); columns:
reference mode (brightest / windows) x min_score (2 / 3). Related fields: correct models (wrong), time per case
median / mean ms and the total of the cell in s (the better of two runs of each case). Unrelated fields: false
models of 50 cases (20 for 3000 stars), time the same way.
Last rows: a shallow reference (3 mag) with 200 field stars.

Run:  python research/star_count.py [cases]     (results: research/star_count_results.txt)
"""

import sys
import time

import numpy as np

sys.path.insert(0, "research")
from engine_variants import VariantMatch  # noqa: E402
from sweep import BASE  # noqa: E402
from synthetic import Scenario, predict, simulate, verdict  # noqa: E402

STARS = (12, 25, 30, 40, 50, 100, 200, 3000)
REF_AREA = (4, 10)
CONFIGS = [("brightest", 2), ("brightest", 3), ("windows", 2), ("windows", 3)]


def run(ref, fld, s, mode, min_score):
    sm = VariantMatch(fld.copy(), ref.copy(), pixscale=s)
    for k, v in {**BASE, "min_score": min_score}.items():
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
    return pred, sm, dt


def timing(times):
    return f"{np.median(times):5.0f} /{np.mean(times):5.0f} {np.sum(times) / 1e3:5.1f}s"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    head = (f"{n} cases per cell, known pixel scale: correct (wrong) median / mean ms, total s [related]; "
            f"false models [unrelated]\n  {'field stars, reference':28s}"
            + "".join(f"{f'{m} min_score {s}':>32s}" for m, s in CONFIGS))
    lines = [head]
    print(head, flush=True)

    def out(line):
        print(line, flush=True)
        lines.append(line)
        with open("research/star_count_results.txt", "w") as fh:
            fh.write("\n".join(lines) + "\n")

    rows = [(f"{nf:5d} stars, ref area {ra:2d}x", Scenario("", n_field=nf, ref_area=ra), 100 + 10 * i + j)
            for i, nf in enumerate(STARS) for j, ra in enumerate(REF_AREA)]  # fmt: skip
    rows.append(("  200 stars, ref -3 mag", Scenario("", ref_depth=-3), 200))
    for label, sc, seed in rows:
        cases = [simulate(sc, np.random.default_rng([seed, t])) for t in range(n)]
        cells = []
        for mode, ms in CONFIGS:
            good = bad = 0
            times = []
            for ref, fld, p, s in cases:
                pred, sm, dt1 = run(ref, fld, s, mode, ms)
                _, _, dt2 = run(ref, fld, s, mode, ms)
                v = verdict(pred, sm.reference, sm.field, p)
                good += bool(v)
                bad += v is False
                times.append(min(dt1, dt2))
            cells.append(f"{good:2d} ({bad}) {timing(times)}")
        out(f"  {label:28s}" + "".join(f"{c:>32s}" for c in cells))

    out("\nunrelated fields: false models")
    for i, nf in enumerate(STARS):
        for j, ra in enumerate(REF_AREA):
            sc = Scenario("", n_field=nf, ref_area=ra, unrelated=True)
            m = 20 if nf >= 3000 else 50
            cases = [simulate(sc, np.random.default_rng([300 + 10 * i + j, t])) for t in range(m)]
            cells = []
            for mode, ms in CONFIGS:
                false, times = 0, []
                for ref, fld, _, s in cases:
                    pred, _, dt = run(ref, fld, s, mode, ms)
                    false += pred is not None
                    times.append(dt)
                cells.append(f"{false:2d}/{m} {timing(times)}")
            out(f"  {f'{nf:5d} stars, ref area {ra:2d}x':28s}" + "".join(f"{c:>32s}" for c in cells))


if __name__ == "__main__":
    main()
