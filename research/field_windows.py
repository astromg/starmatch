"""Field centres from windows: the k brightest field stars of every window (as the reference), not the n_field
brightest stars of the whole field.

engine.py as it is (pattern_scale [1, 2, 3]); variants change only the field centres of find_candidates:
  now          the n_field (20) brightest field stars
  windows k    the k brightest stars of every field window (circles of the feature radius, centres every radius),
               in brightness order
  20 + windows the 20 brightest and the windows k = 1, in brightness order
Known pixel scale, all scenarios but the mirror. Also the field centres per case at pattern scale 1 and how many of
them have a true counterpart in the reference depth.

Run:  python research/field_windows.py [cases]   (results: research/field_windows_results.txt)
"""

import sys
import time

import numpy as np

from starmatch.engine import StarMatch, match_patterns, star_patterns

sys.path.insert(0, "research")
from synthetic import SCENARIOS, predict, simulate, verdict  # noqa: E402


def window_stars(x, y, radius, k):
    """The k brightest stars (x, y sorted by brightness) of every window, centres every radius, brightness order."""
    idx = np.arange(len(x))
    centers = set()
    for xc in np.arange(x.min() + radius, x.max(), radius):
        for yc in np.arange(y.min() + radius, y.max(), radius):
            centers.update(idx[((x - xc) ** 2 + (y - yc) ** 2) ** 0.5 < radius][:k].tolist())
    return np.array(sorted(centers), dtype=int)


class FieldWindows(StarMatch):
    field_k = 0  # 0: the n_field brightest stars (engine.py)
    with_brightest = False
    f2r = None  # true reference row of every field row (statistics only)

    def field_centres(self, fxd, fyd, radius):
        if self.field_k == 0:
            return np.arange(min(self.n_field, len(fxd)))
        c = window_stars(fxd, fyd, radius, self.field_k)
        if self.with_brightest:
            c = np.union1d(c, np.arange(min(self.n_field, len(fxd))))
        return c

    def find_candidates(self, scan_reference):  # engine.py, only the field centres differ
        fx, fy = np.asarray(self.field["x"]), np.asarray(self.field["y"])
        for fs in self.pattern_scale:
            n_f = max(int(self.n_circle * np.ptp(fx) * np.ptp(fy) / (np.pi * (self.radius0 / fs) ** 2)), self.n_field)
            n_r = max(int(n_f * self.area_ratio), 3)
            fxd, fyd = fx[:n_f], fy[:n_f]
            reference = self.reference[:n_r]
            if scan_reference:
                r_sfl = self.scan_patterns(reference, self.reference_radius0 / fs, n=8)
            else:
                r_sfl = self.brightest_patterns(reference, self.reference_radius0 / fs, self.n_reference, n=8)
            if not r_sfl:
                continue
            r_idx = list(r_sfl.keys())
            r_features = list(r_sfl.values())
            r_length = np.array([rf["axis_length"] for rf in r_features])
            r_ax0 = np.array([rf["axis0"] for rf in r_features])
            r_ax1 = np.array([rf["axis1"] for rf in r_features])

            centres = self.field_centres(fxd, fyd, self.radius0 / fs)
            if self.f2r is not None and fs == self.pattern_scale[0]:
                t = self.f2r[centres]
                self.stats = (len(centres), int(((t >= 0) & (t < n_r)).sum()))
            f_features = star_patterns(fxd, fyd, centres, self.radius0 / fs, n=8)
            for fi, ff in zip(centres, f_features):
                if ff["axis_length"] == 0:
                    continue
                ratio = r_length / ff["axis_length"]
                good = np.flatnonzero((r_length > 0) & (ratio >= self.scale_lo) & (ratio <= self.scale_hi))
                if len(good) == 0:
                    continue
                for mirror in self.mirror_list:
                    score, match = match_patterns(ff, r_ax0[good], r_ax1[good], err=self.tol, mirror=mirror)
                    k = np.argmax(score)
                    if score[k] >= self.score:
                        ri_max = r_idx[good[k]]
                        rf = r_features[good[k]]
                        pairs = [(fi, ri_max), (ff["idx"][0], rf["idx"][0])]
                        pairs += [(ff["idx"][i + 1], rf["idx"][j + 1]) for i, j in enumerate(match[k]) if j >= 0]
                        for f_star, r_star in pairs:
                            self.candidates[mirror][f_star] = {"reference": r_star, "pattern_scale": fs}
                if max(len(c) for c in self.candidates.values()) > self.min_candidates:
                    break
            if max(len(c) for c in self.candidates.values()) > self.min_candidates:
                break


VARIANTS = {"now": (0, False), "windows k=1": (1, False), "windows k=2": (2, False), "windows k=3": (3, False),
            "20 + windows k=1": (1, True)}  # fmt: skip


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    chosen = [sc for sc in SCENARIOS if not sc.mirror]
    res = {v: {sc.name: [0, 0, [], []] for sc in chosen} for v in VARIANTS}
    for sc in chosen:
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([SCENARIOS.index(sc), t]))
            for v, (k, both) in VARIANTS.items():
                sm = FieldWindows(fld.copy(), ref.copy(), pixscale=s)
                sm.field_k, sm.with_brightest = k, both
                sm.field.sort("mag")
                sm.reference.sort("mag")
                rows = {x: j for j, x in enumerate(np.asarray(sm.reference["sky"]))}
                sm.f2r = np.array([rows.get(x, -1) for x in np.asarray(sm.field["sky"])])
                sm.stats = None
                t0 = time.perf_counter()
                try:
                    sm.run()
                except ValueError:
                    pass
                ms = 1e3 * (time.perf_counter() - t0)
                m = sm.model
                pred = predict(m)
                vv = verdict(pred, sm.reference, sm.field, p)
                r = res[v][sc.name]
                if sc.unrelated:
                    r[1] += vv is not None
                else:
                    r[0] += bool(vv)
                    r[1] += vv is False
                r[2].append(ms)
                if sm.stats:
                    r[3].append(sm.stats)
        print(sc.name, flush=True)

    names = list(VARIANTS)
    lines = [f"{n} cases per scenario, known pixel scale: correct (wrong; unrelated: false), total s, median ms;",
             "centres: field centres per case at pattern scale 1 / with a true counterpart in the reference depth",
             f"{'scenario':24s}" + "".join(f"{v:>34s}" for v in names)]  # fmt: skip
    for sc in chosen:
        cells = []
        for v in names:
            g, b, ms, st = res[v][sc.name]
            c = f" {np.mean([a for a, _ in st]):4.0f}/{np.mean([h for _, h in st]):4.1f}" if st and not sc.unrelated else ""
            cells.append(f"{g:2d} ({b}) {sum(ms) / 1e3:5.2f} {np.median(ms):6.1f}{c}")
        lines.append(f"{sc.name[:24]:24s}" + "".join(f"{c:>34s}" for c in cells))
    lines.append("")
    for label, sel in (("related fields", lambda sc: not sc.unrelated), ("unrelated fields", lambda sc: sc.unrelated)):
        cells = []
        for v in names:
            rr = [res[v][sc.name] for sc in chosen if sel(sc)]
            ms = [x for r in rr for x in r[2]]
            cells.append(f"{sum(r[0] for r in rr):3d} ({sum(r[1] for r in rr)}) {sum(ms) / 1e3:5.2f} {np.median(ms):6.1f}")
        lines.append(f"{label:24s}" + "".join(f"{c:>34s}" for c in cells))
    text = "\n".join(lines)
    print(text)
    with open("research/field_windows_results.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
