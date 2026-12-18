"""Field centres from windows (scan_field) and pattern scales for small coverage (2026-12-15).

engine.py with scan_field False / True and several pattern_scale lists. Known pixel scale. Per scenario: correct
(wrong; unrelated: false), median ms, and per pattern scale the field centres / those with a true counterpart among
the reference stars of that depth (the first case set, both settings of scan_field).

Run:  python research/scan_field.py [cases] [scenario names, comma separated]
      (results: research/scan_field_results.txt)
"""

import sys
import time
from dataclasses import replace

import numpy as np

from starmatch.engine import StarMatch

sys.path.insert(0, "research")
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402

BASE = {sc.name: sc for sc in SCENARIOS}
EXTRA = {"coverage 20%": replace(BASE["10 coverage 25%"], name="coverage 20%", coverage=0.2)}
DEFAULT = ["coverage 20%", "11 coverage 10%", "10 coverage 25%", "9 coverage 50%", "1 few stars", "2 normal density",
           "22 elongated 1:4", "23b unrelated, normal"]  # fmt: skip
SCALES = [[1, 2, 3], [1, 2, 3, 4], [1, 2, 4], [2, 4], [4], [4, 6], [1, 2, 4, 6]]


def centres(sm, scan, fs):
    """Field centres at pattern scale fs and how many of them have a true counterpart in the reference depth."""
    fx, fy = np.asarray(sm.field["x"]), np.asarray(sm.field["y"])
    n_f = max(int(sm.n_circle * np.ptp(fx) * np.ptp(fy) / (np.pi * (sm.radius0 / fs) ** 2)), sm.n_field)
    n_r = max(int(n_f * sm.area_ratio), 3)
    f = sm.field[:n_f]
    c = (sm.scan_patterns(f, sm.radius0 / fs) if scan else
         sm.brightest_patterns(f, sm.radius0 / fs, sm.n_field))  # fmt: skip
    rows = {x: j for j, x in enumerate(np.asarray(sm.reference["sky"])[:n_r])}
    sky = np.asarray(f["sky"])
    return len(c), sum(sky[i] in rows for i in c)


def run_one(sc, ref, fld, p, s, scan, fl):
    sm = StarMatch(fld.copy(), ref.copy(), pixscale=s)
    sm.scan_field, sm.pattern_scale = scan, fl
    t0 = time.perf_counter()
    try:
        sm.run()
    except ValueError:
        pass
    ms = 1e3 * (time.perf_counter() - t0)
    m = sm.model
    pred = predict(m)
    v = verdict(pred, sm.reference, sm.field, p)
    fs = None if m is None else max({c["pattern_scale"] for c in sm.candidates[m["mirror"]].values()})
    return sm, v, ms, fs


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else DEFAULT
    variants = [(scan, fl) for fl in SCALES for scan in (False, True)]
    lines = [f"{n} cases per scenario, known pixel scale: correct (wrong; unrelated: false), median ms, "
             "pattern scale of the solutions"]  # fmt: skip
    for name in names:
        sc = EXTRA.get(name) or BASE[name]
        seed = SCENARIOS.index(BASE[name]) if name in BASE else 100
        res = {v: [0, 0, [], []] for v in range(len(variants))}
        diag = {}
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([seed, t]))
            for vi, (scan, fl) in enumerate(variants):
                sm, v, ms, fs = run_one(sc, ref, fld, p, s, scan, fl)
                r = res[vi]
                if sc.unrelated:
                    r[1] += v is not None
                else:
                    r[0] += bool(v)
                    r[1] += v is False
                    if v:
                        r[3].append(fs)
                r[2].append(ms)
            if not sc.unrelated:
                for scan in (False, True):
                    for fs in (1, 2, 3, 4, 6):
                        diag.setdefault((scan, fs), []).append(centres(sm, scan, fs))
        lines += ["", sc.name]
        for vi, (scan, fl) in enumerate(variants):
            g, b, ms, fss = res[vi]
            where = ", ".join(f"{f}: {fss.count(f)}" for f in sorted(set(fss)))
            lines.append(f"  {str(fl):16s} scan_field {scan!s:5s}  {g:2d} ({b})  {np.median(ms):6.1f} ms   {where}")
        if diag:
            lines.append("  field centres / with a counterpart, mean per case:")
            for scan in (False, True):
                lines.append(f"    scan_field {scan!s:5s}" + "".join(
                    f"   fs {fs}: {np.mean([a for a, _ in diag[scan, fs]]):4.0f} / {np.mean([h for _, h in diag[scan, fs]]):4.1f}"
                    for fs in (1, 2, 3, 4, 6)))  # fmt: skip
        print("\n".join(lines[-(len(variants) + 5):]), flush=True)
    with open("research/scan_field_results.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
