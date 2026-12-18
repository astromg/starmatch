"""Mirrored fields: every scenario of synthetic.py as it is and mirrored (x -> -x), engine.py with mirror=None.

Known pixel scale (all scenarios) and unknown (UNKNOWN only: many stars are slow); a model is correct if it also has
the right parity.

Run:  python research/mirror.py [cases]     (results: research/mirror_results.txt)
"""

import sys
import time
from dataclasses import replace

import numpy as np

from starmatch.engine import StarMatch

sys.path.insert(0, "research")
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402

UNKNOWN = ["1", "2", "7", "9", "12", "15", "21", "23a", "23b"]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    lines = [f"{n} cases per scenario: correct / wrong / no model, median ms"]
    for unknown in (False, True):
        total = {}
        lines.append(f"\n{'unknown' if unknown else 'known'} pixel scale{'':10s}{'normal':>22s}{'mirrored':>22s}")
        for k, sc in enumerate(SCENARIOS):
            if sc.mirror or (unknown and sc.name.split()[0] not in UNKNOWN):
                continue
            cells = []
            for mirrored in (False, True):
                res, times = [0, 0, 0], []
                for t in range(n):
                    ref, fld, p, s = simulate(replace(sc, mirror=mirrored), np.random.default_rng([k, t]))
                    t0 = time.perf_counter()
                    try:
                        m = StarMatch(fld, ref, None if unknown else s).run()
                    except ValueError:
                        m = None
                    times.append(1e3 * (time.perf_counter() - t0))
                    good = verdict(predict(m), ref, fld, p) and m["mirror"] == (-1 if mirrored else 1)
                    res[2 if m is None else 0 if good else 1] += 1
                cells.append(f"{res[0]:3d} /{res[1]:2d} /{res[2]:3d} {np.median(times):6.0f}")
                r, tt = total.setdefault(("unrelated" if sc.unrelated else "related", mirrored), ([0, 0, 0], []))
                r[:] = np.add(r, res).tolist()
                tt += times
            lines.append(f"{sc.name[:26]:28s}" + "".join(f"{c:>22s}" for c in cells))
            print(lines[-1], flush=True)
        for (kind, mirrored), (r, tt) in total.items():
            lines.append(f"{kind}, {'mirrored' if mirrored else 'normal':10s} correct / wrong / no model "
                         f"{r[0]} / {r[1]} / {r[2]}   median {np.median(tt):.0f}, mean {np.mean(tt):.0f} ms")
            print(lines[-1], flush=True)
    with open("research/mirror_results.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
