"""The parameter sweep (research/sweep.py) on the basic scenarios 1-6 (few / normal / many stars, reference
side 2x and area 10x), with the median time per scenario, and engine_back steps 1-4 for comparison.

Run:  python research/sweep_density.py [cases_per_scenario]   (results: research/synthetic_density_results.txt)
"""

import sys
import time

import numpy as np

sys.path.insert(0, "research")
from sweep import BASE, SWEEP, run_case  # noqa: E402
from synthetic import SCENARIOS, run_back_steps, simulate, verdict  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    chosen = [(k, sc) for k, sc in enumerate(SCENARIOS) if sc.name.split()[0] in ("1", "2", "3", "4", "5", "6")]
    cases = [(sc, [simulate(sc, np.random.default_rng([k, t])) for t in range(n)]) for k, sc in chosen]
    head = f"{n} cases per scenario: correct (median time ms)\n  {'':38s}" + "".join(
        f"{sc.name:>19s}" for sc, _ in cases)
    lines = [head]
    print(head, flush=True)

    def row(label, fn):
        cells = []
        for _, cs in cases:
            good, times = 0, []
            for ref, fld, p, s in cs:
                v, dt = fn(ref, fld, p, s)
                good += bool(v)
                times.append(dt)
            cells.append(f"{good:2d} ({np.median(times):5.0f})")
        line = f"  {label:38s}" + "".join(f"{c:>19s}" for c in cells)
        print(line, flush=True)
        lines.append(line)
        with open("research/synthetic_density_results.txt", "w") as fh:
            fh.write("\n".join(lines) + "\n")

    def back(ref, fld, p, s):
        r, f = ref.copy(), fld.copy()
        r.sort("mag")
        f.sort("mag")
        t0 = time.perf_counter()
        pred = run_back_steps(r, f, s)
        dt = 1e3 * (time.perf_counter() - t0)
        return verdict(pred, r, f, p), dt

    row("engine_back steps 1-4", back)
    for mode in ("windows", "brightest"):
        for label, change, modes in SWEEP:
            if mode in modes:
                settings = {**BASE, **change}
                row(f"{mode[:6]} {label}", lambda ref, fld, p, s, st=settings, m=mode: run_case(ref, fld, p, s, st, m))


if __name__ == "__main__":
    main()
