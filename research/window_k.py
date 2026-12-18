"""Several centres per window: the k brightest stars of every window get a reference feature (windows mode).

engine.py as it is, only scan_patterns takes the k brightest stars of a window instead of the brightest one
(k = 1: the old engine.py; window centres every step * radius, default 0.5). Synthetic benchmark, known pixel scale, all scenarios but the mirror; the brightest mode (few
stars) is not changed by k. Also the feature diagnostic (research/feature_diagnostic.py) summed over the scenarios.

Run:  python research/window_k.py [cases] [k or k/step, e.g. 1,5,10,20 or 5/0.5,5/1,10/1]   (results: research/window_k_results.txt)
"""

import sys
import time

import numpy as np

from starmatch.engine import StarMatch, star_patterns

sys.path.insert(0, "research")
import feature_diagnostic as fd  # noqa: E402
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402


def k_window_match(k, step=0.5):
    class KWindow(StarMatch):
        def scan_patterns(self, stars, radius, n=8):
            x, y = np.asarray(stars["x"]), np.asarray(stars["y"])
            idx = np.arange(len(x))
            centers = {}  # the k brightest stars of every window, in order, without repeats
            xs = ys = radius * step  # window centres every step * radius
            for xc in np.arange(x.min() + xs, x.max(), xs):
                band = np.abs(x - xc) < radius  # only the stars in the band of this column of windows
                xb, yb, ib = x[band], y[band], idx[band]
                for yc in np.arange(y.min() + ys, y.max(), ys):
                    maska = ((xb - xc) ** 2 + (yb - yc) ** 2) ** 0.5 < radius
                    for i in ib[maska][:k]:
                        centers.setdefault(i, None)
            centers_idx = np.array(list(centers), dtype=int)
            return dict(zip(centers_idx, star_patterns(x, y, centers_idx, radius, n=n)))

    return KWindow


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    # k[/step]: k stars per window, window centres every step * radius (default 0.5)
    ks = [tuple(float(v) for v in k.split("/")) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else \
        [(1,), (5,), (10,), (20,)]
    ks = [(int(k[0]), k[1] if len(k) > 1 else 0.5) for k in ks]
    chosen = [sc for sc in SCENARIOS if not sc.mirror]
    cases = [(sc, [simulate(sc, np.random.default_rng([SCENARIOS.index(sc), t])) for t in range(n)]) for sc in chosen]
    res = {}
    for k in ks:
        cls = k_window_match(*k)
        rows = []
        for sc, cs in cases:
            good = bad = 0
            times, nref = [], []
            for ref, fld, p, s in cs:
                sm = cls(fld.copy(), ref.copy(), pixscale=s)
                t0 = time.perf_counter()
                try:
                    sm.run()
                except ValueError:
                    pass
                times.append(1e3 * (time.perf_counter() - t0))
                m = sm.model
                pred = predict(m)
                v = verdict(pred, sm.reference, sm.field, p)
                if sc.unrelated:
                    bad += v is not None
                else:
                    good += bool(v)
                    bad += v is False
            rows.append((good, bad, times))
        res[k] = rows
        print(f"k = {k} done", flush=True)

    lines = [f"{n} cases per scenario, known pixel scale: correct (wrong; unrelated: false) median ms",
             f"{'scenario':24s}" + "".join(f"{f'k = {k[0]}, step {k[1]:g}':>20s}" for k in ks)]
    for j, (sc, _) in enumerate(cases):
        lines.append(f"{sc.name[:24]:24s}" + "".join(
            f"{f'{res[k][j][0]:2d} ({res[k][j][1]}) {np.median(res[k][j][2]):6.0f}':>20s}" for k in ks))
    rel = [j for j, (sc, _) in enumerate(cases) if not sc.unrelated]
    unr = [j for j, (sc, _) in enumerate(cases) if sc.unrelated]
    summary = [("correct", lambda r: sum(r[j][0] for j in rel)), ("wrong", lambda r: sum(r[j][1] for j in rel)),
               ("false (unrelated)", lambda r: sum(r[j][1] for j in unr)),
               ("median ms", lambda r: np.median([t for x in r for t in x[2]])),
               ("mean ms", lambda r: np.mean([t for x in r for t in x[2]])),
               ("total s, related", lambda r: sum(sum(r[j][2]) for j in rel) / 1e3),
               ("total s, unrelated", lambda r: sum(sum(r[j][2]) for j in unr) / 1e3)]  # fmt: skip
    for label, f in summary:
        lines.append(f"{label:24s}" + "".join(f"{f(res[k]):>20.1f}" for k in ks))

    # feature diagnostic, all related scenarios
    lines.append(f"\nfeature diagnostic, {min(n, 10)} cases per scenario, all related scenarios")
    lines.append(f"{'k, pattern scale':30s}{'n':>6s}" + "".join(f"{c:>8s}" for c in fd.COLS)
                 + "".join(f"{c:>8s}" for c in ("ok", "wrong", "nref")))  # fmt: skip
    for k in ks:
        fd.StarMatch = k_window_match(*k)
        total = {}
        for sc in [sc for sc in chosen if not sc.unrelated]:
            for t in range(min(n, 10)):
                ref, fld, p, s = simulate(sc, np.random.default_rng([SCENARIOS.index(sc), t]))
                out = {}
                fd.diagnose(ref, fld, s, out)
                for fs, c in out.items():
                    total.setdefault(fs, fd.Counter()).update(c)
        for fs, c in total.items():
            lines.append(fd.line(f"k {k[0]} step {k[1]:g}  {fs:g}", c))
    text = "\n".join(lines)
    print(text)
    if len(sys.argv) <= 2:
        with open("research/window_k_results.txt", "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
