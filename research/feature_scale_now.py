"""pattern_scale lists on engine.py as it is (2026-12-15): known pixel scale, all scenarios but the mirror.

Run:  python research/feature_scale_now.py [cases]   (results: research/feature_scale_now_results.txt)
"""

import sys
import time

import numpy as np

from starmatch.engine import StarMatch

sys.path.insert(0, "research")
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402

LISTS = [[0.5, 1, 2, 4], [0.5, 1, 2, 3], [1, 2, 4], [1, 2, 3]]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    chosen = [sc for sc in SCENARIOS if not sc.mirror]
    res = {str(fl): {sc.name: [0, 0, []] for sc in chosen} for fl in LISTS}
    for sc in chosen:
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([SCENARIOS.index(sc), t]))
            for fl in LISTS:
                sm = StarMatch(fld.copy(), ref.copy(), pixscale=s)
                sm.pattern_scale = fl
                t0 = time.perf_counter()
                try:
                    sm.run()
                except ValueError:
                    pass
                ms = 1e3 * (time.perf_counter() - t0)
                m = sm.model
                pred = predict(m)
                v = verdict(pred, sm.reference, sm.field, p)
                r = res[str(fl)][sc.name]
                if sc.unrelated:
                    r[1] += v is not None
                else:
                    r[0] += bool(v)
                    r[1] += v is False
                r[2].append(ms)
        print(sc.name, flush=True)
    names = [str(fl) for fl in LISTS]
    lines = [f"{n} cases per scenario, known pixel scale: correct (wrong; unrelated: false), total s, median ms",
             f"{'scenario':24s}" + "".join(f"{x:>26s}" for x in names)]
    for sc in chosen:
        lines.append(f"{sc.name[:24]:24s}" + "".join(
            f"{f'{res[x][sc.name][0]:2d} ({res[x][sc.name][1]}) {sum(res[x][sc.name][2]) / 1e3:5.2f} {np.median(res[x][sc.name][2]):6.1f}':>26s}"
            for x in names))  # fmt: skip
    lines.append("")
    for label, sel in (("related fields", lambda sc: not sc.unrelated), ("unrelated fields", lambda sc: sc.unrelated)):
        cells = []
        for x in names:
            rr = [res[x][sc.name] for sc in chosen if sel(sc)]
            ms = [t for r in rr for t in r[2]]
            cells.append(f"{sum(r[0] for r in rr):3d} ({sum(r[1] for r in rr)}) {sum(ms) / 1e3:5.2f} {np.median(ms):6.1f}")
        lines.append(f"{label:24s}" + "".join(f"{c:>26s}" for c in cells))
    text = "\n".join(lines)
    print(text)
    with open("research/feature_scale_now_results.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
