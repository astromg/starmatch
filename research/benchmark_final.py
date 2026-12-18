"""engine.py now against its previous version (2026-12-13) and engine_back, every case recorded.

Engines:
  new       engine.py as it is (vectorised features, asterism_in_window stars per window, window step = radius)
  previous  engine.py of 2026-12-13, rebuilt here: one star per window, window step radius / 2, features and the
            comparison star by star (star_pattern without nan padding, compare_pattern)
  back      engine_back steps 1-4: the first model of the pyramid (known scale); the scale search reduced to the
            same stage (unknown scale, as research/final_compare.py)
All scenarios but the mirror, 20 cases each, engines run one after the other on every case.

Every case goes to research/benchmark_{known,unknown}_cases.csv: scenario, case, engine, field and reference stars,
result (correct / wrong / none), time [ms], pattern scale of the candidates (min, max), candidates, model pairs,
engine_back pyramid level (nb), unknown scale: the scale hypothesis of the model and the hypotheses tried.
Summary per scenario: research/benchmark_{known,unknown}_results.txt.

Run:  python research/benchmark_final.py [cases] [unknown]
"""

import csv
import sys
import time
from dataclasses import replace

import numpy as np

from starmatch import engine_back as eb
from starmatch.engine import StarMatch

sys.path.insert(0, "research")
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402

# ----------------------------------------------------------------------------------------------- previous version


def star_pattern_prev(xl, yl, x0, y0, radius, n=8):
    dx, dy = xl - x0, yl - y0
    idx = np.arange(len(dx))
    rr = (dx**2 + dy**2) ** 0.5
    maska = (rr > 0) & (rr < radius)
    dx, dy, idx = dx[maska][: n + 1], dy[maska][: n + 1], idx[maska][: n + 1]
    if len(dx) == 0:
        return {"axis0": [], "axis1": [], "axis_length": 0, "idx": idx}
    kx, ky = dx[0], dy[0]
    kr = (kx**2 + ky**2) ** 0.5
    direction = [(kx / kr, ky / kr), (-1 * ky / kr, kx / kr)]
    f = np.array([(d[0] * dx + d[1] * dy) / kr for d in direction])
    return {"axis0": f[0][1:], "axis1": f[1][1:], "axis_length": kr, "idx": idx}


def compare_prev(f1, f2, err=0.03):
    x1, y1, x2, y2 = f1["axis0"], f1["axis1"], f2["axis0"], f2["axis1"]
    n_max = min(len(x1), len(x2))
    agree = []
    for i in range(n_max):
        if np.abs(x1[i] - x2[i]) < err and np.abs(y1[i] - y2[i]) < err:
            agree.append((i, i))
        elif i < n_max - 1 and np.abs(x1[i] - x2[i + 1]) < err and np.abs(y1[i] - y2[i + 1]) < err:
            agree.append((i, i + 1))
        elif i > 0 and np.abs(x1[i] - x2[i - 1]) < err and np.abs(y1[i] - y2[i - 1]) < err:
            agree.append((i, i - 1))
    return agree


class Counted(StarMatch):
    """engine.py, counting the scale hypotheses (find_candidates calls)."""

    def find_candidates(self, scan_reference):
        self.tried = getattr(self, "tried", 0) + 1
        return super().find_candidates(scan_reference)


class Previous(Counted):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw, mirror=False)  # this version had no mirror: candidates[1] only

    def find_candidates(self, scan_reference):
        fx, fy = np.asarray(self.field["x"]), np.asarray(self.field["y"])
        self.tried = getattr(self, "tried", 0) + 1
        for fs in self.pattern_scale:
            n_f = max(int(self.n_circle * np.ptp(fx) * np.ptp(fy) / (np.pi * (self.radius0 / fs) ** 2)), self.n_field)
            n_r = max(int(n_f * self.area_ratio), 3)
            fxd, fyd = fx[:n_f], fy[:n_f]
            reference = self.reference[:n_r]
            if scan_reference:
                r_sfl = self.scan_patterns(reference, self.reference_radius0 / fs, n=8)
            else:
                r_sfl = self.brightest_patterns(reference, self.reference_radius0 / fs, self.n_reference, n=8)
            for fi in range(0, min(self.n_field, len(fxd))):
                ff = star_pattern_prev(fxd, fyd, fxd[fi], fyd[fi], self.radius0 / fs, n=8)
                s_max, ri_max, agree_max = 0, None, []
                for ri, rf in r_sfl.items():
                    fkr, rkr = ff["axis_length"], rf["axis_length"]
                    if fkr == 0 or rkr == 0:
                        continue
                    if rkr / fkr < self.scale_lo or rkr / fkr > self.scale_hi:
                        continue
                    agree = compare_prev(ff, rf, err=self.tol)
                    if len(agree) > s_max:
                        s_max, ri_max, agree_max = len(agree), ri, agree
                if s_max >= self.score:
                    rf = r_sfl[ri_max]
                    pairs = [(fi, ri_max), (ff["idx"][0], rf["idx"][0])]
                    pairs += [(ff["idx"][i + 1], rf["idx"][j + 1]) for i, j in agree_max]
                    for f_star, r_star in pairs:
                        self.candidates[1][f_star] = {"reference": r_star, "pattern_scale": fs}
                if len(self.candidates[1]) > self.min_candidates:
                    break
            if len(self.candidates[1]) > self.min_candidates:
                break

    def brightest_patterns(self, stars, radius, n_stars, n=8):
        x, y = np.asarray(stars["x"]), np.asarray(stars["y"])
        return {i: star_pattern_prev(x, y, x[i], y[i], radius, n=n) for i in range(min(n_stars, len(x)))}

    def scan_patterns(self, stars, radius, n=8):
        x, y = np.asarray(stars["x"]), np.asarray(stars["y"])
        idx = np.arange(len(x))
        slf = {}
        xs = ys = radius / 2
        for xc in np.arange(x.min() + xs, x.max(), xs):
            for yc in np.arange(y.min() + ys, y.max(), ys):
                maska = ((x - xc) ** 2 + (y - yc) ** 2) ** 0.5 < radius
                if maska.any():
                    i = idx[maska][0]
                    if i not in slf:
                        slf[i] = star_pattern_prev(x, y, x[i], y[i], radius, n=n)
        return slf


# ----------------------------------------------------------------------------------------------- runs


def run_star_match(cls, unknown):
    def run(ref, fld, s):
        sm = cls(fld, ref, pixscale=None if unknown else s)
        try:
            sm.run()
        except ValueError:
            return None, {}
        m = sm.model
        cand = sm.candidates[m["mirror"]] if m is not None else max(sm.candidates.values(), key=len)
        fs = [c["pattern_scale"] for c in cand.values()]
        info = {"fs_min": min(fs) if fs else "", "fs_max": max(fs) if fs else "", "candidates": len(cand),
                "pairs": 0 if m is None else len(m["field_idx"]), "tried": getattr(sm, "tried", 0),
                "scale": round(float(sm.scale), 4) if m is not None else ""}  # fmt: skip
        return predict(m), info

    return run


def to_field(init):
    (tx, a, *_), (ty, b, *_) = init[0], init[1]  # ref -> field: fx = tx + a rx - b ry
    det = a * a + b * b
    return lambda x, y: ((a * (x - tx) + b * (y - ty)) / det, (-b * (x - tx) + a * (y - ty)) / det)


def back_known(ref, fld, s):
    p = replace(eb.Params(pixscale=s), tol_field=eb.Params().tol / s)
    ratio = eb.area_ratio(ref, fld, s)
    for level, nb in enumerate(eb.pyramid(ref, fld, p, ratio)):
        init = eb.initial_model(ref, fld, p, ratio, nb)
        if init is not None:
            return to_field(init), {"nb": nb, "tried": level + 1, "pairs": init[2]}
    return None, {}


def back_unknown(ref, fld, s, lo=0.2, hi=5.0):
    p = eb.Params()
    n = max(1, int(np.ceil(np.log(hi / lo) / np.log(eb.SCALE_STEP))))
    step = (hi / lo) ** (1 / n)
    grid = lo * step ** (np.arange(n) + 0.5)
    grid = grid[np.argsort(np.abs(np.log(grid)), kind="stable")]
    for k, g in enumerate(grid):
        q = replace(p, pixscale=float(g), tol_field=p.tol / g)
        ratio = eb.area_ratio(ref, fld, g)
        nb = int(np.clip(min(len(fld), eb.SEARCH_FIELD_STARS) / max(ratio, 1e-9), eb.SEARCH_NB_USE, q.max_nb_use))
        init = eb.initial_model(ref, fld, q, ratio, nb, scale_tol=eb.SEARCH_SCALE_TOL)
        if init is None or init[2] < eb.MIN_PAIRS:
            continue
        return to_field(init), {"nb": nb, "tried": k + 1, "pairs": init[2], "scale": round(float(g), 4)}
    return None, {}


FIELDS = ["scenario", "case", "engine", "n_field", "n_ref", "result", "ms", "fs_min", "fs_max", "candidates",
          "pairs", "nb", "tried", "scale", "true_scale"]  # fmt: skip


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    unknown = len(sys.argv) > 2 and sys.argv[2] == "unknown"
    tag = "unknown" if unknown else "known"
    engines = {"new": run_star_match(Counted, unknown), "previous": run_star_match(Previous, unknown),
               "back": back_unknown if unknown else back_known}  # fmt: skip
    chosen = [sc for sc in SCENARIOS if not sc.mirror]
    rows = []
    for sc in chosen:
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([SCENARIOS.index(sc), t]))
            for e, fn in engines.items():
                r, f = ref.copy(), fld.copy()
                r.sort("mag")
                f.sort("mag")
                t0 = time.perf_counter()
                pred, info = fn(r, f, s)
                ms = 1e3 * (time.perf_counter() - t0)
                v = verdict(pred, r, f, p)
                res = "none" if v is None else ("correct" if v else "wrong")
                rows.append({"scenario": sc.name, "case": t, "engine": e, "n_field": len(fld), "n_ref": len(ref),
                             "result": res, "ms": round(ms, 2), "true_scale": round(p, 4),
                             **{k: info.get(k, "") for k in FIELDS[7:14]}})  # fmt: skip
        print(sc.name, flush=True)
    with open(f"research/benchmark_{tag}_cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)

    names = list(engines)
    lines = [f"{tag} pixel scale, {n} cases per scenario: correct (wrong; unrelated: false), total s, median ms",
             f"{'scenario':24s}" + "".join(f"{e:>28s}" for e in names)]  # fmt: skip
    for sc in chosen:
        cells = []
        for e in names:
            rr = [x for x in rows if x["scenario"] == sc.name and x["engine"] == e]
            ms = [x["ms"] for x in rr]
            good = sum(x["result"] == "correct" for x in rr)
            bad = sum(x["result"] != "none" for x in rr) if sc.unrelated else sum(x["result"] == "wrong" for x in rr)
            cells.append(f"{good:2d} ({bad}) {sum(ms) / 1e3:7.2f} {np.median(ms):7.1f}")
        lines.append(f"{sc.name[:24]:24s}" + "".join(f"{c:>28s}" for c in cells))
    unr = {sc.name for sc in chosen if sc.unrelated}
    lines.append("")
    for label, sel in (("related fields", lambda x: x["scenario"] not in unr), ("unrelated fields", lambda x: x["scenario"] in unr),
                       ("all", lambda x: True)):  # fmt: skip
        cells = []
        for e in names:
            rr = [x for x in rows if x["engine"] == e and sel(x)]
            ms = [x["ms"] for x in rr]
            good = sum(x["result"] == "correct" for x in rr)
            bad = sum(x["result"] != "none" for x in rr if x["scenario"] in unr) + sum(
                x["result"] == "wrong" for x in rr if x["scenario"] not in unr)
            cells.append(f"{good:3d} ({bad}) {sum(ms) / 1e3:6.2f} {np.median(ms):7.1f}")
        lines.append(f"{label:24s}" + "".join(f"{c:>28s}" for c in cells))

    # where the solution was found (new and previous engine, correct cases)
    lines.append("\ncorrect cases by the finest pattern scale with candidates (fs_max): cases, median ms")
    for e in ("new", "previous"):
        rr = [x for x in rows if x["engine"] == e and x["result"] == "correct"]
        parts = []
        for fs in sorted({x["fs_max"] for x in rr}):
            ms = [x["ms"] for x in rr if x["fs_max"] == fs]
            parts.append(f"fs {fs}: {len(ms)} ({np.median(ms):.1f} ms)")
        lines.append(f"  {e:10s}" + ",  ".join(parts))
    if unknown:
        lines.append("\ncorrect cases: scale hypotheses tried, median (max)")
        for e in names:
            tr = [x["tried"] for x in rows if x["engine"] == e and x["result"] == "correct" and x["tried"] != ""]
            lines.append(f"  {e:10s}{np.median(tr):.0f} ({max(tr)})")
    lines.append("\ntime by outcome (related fields): cases, total s / median ms")
    rel = [x for x in rows if x["scenario"] not in unr]
    key = {(x["scenario"], x["case"], x["engine"]): x for x in rel}
    cases = sorted({(x["scenario"], x["case"]) for x in rel})
    for other in ("previous", "back"):
        lines.append(f"  new / {other}")
        groups = {"both correct": [], "only new correct": [], f"only {other} correct": [], "neither": []}
        for c in cases:
            a, b = key[(*c, "new")]["result"] == "correct", key[(*c, other)]["result"] == "correct"
            g = "both correct" if a and b else "only new correct" if a else f"only {other} correct" if b else "neither"
            groups[g].append(c)
        for g, cs in groups.items():
            if cs:
                ta = [key[(*c, "new")]["ms"] for c in cs]
                tb = [key[(*c, other)]["ms"] for c in cs]
                lines.append(f"    {g:26s}{len(cs):4d}   new {sum(ta) / 1e3:6.2f} / {np.median(ta):6.1f}"
                             f"   {other} {sum(tb) / 1e3:6.2f} / {np.median(tb):6.1f}")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    with open(f"research/benchmark_{tag}_results.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
