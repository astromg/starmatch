"""Synthetic benchmark: a simulated sky, a reference and a field observed from it, 24 scenarios.

Every case: random rotation, pixel scale (field px -> reference px, log-uniform 0.2-2) and shift; position noise
0.1 px (bright) to 1 px (faint) and magnitude noise 0.05 to 0.3 mag in each list; random field zero point +-2 mag;
luminosity function log N ~ 0.3 m; reference depth = field depth +-0.3 mag. Defaults: 200 field stars, reference
area 4x the field (side 2x), field inside the reference. Ground truth: the sky star behind each detection.

Engines (ALL_ENGINES): the new StarMatch and its variants (research/engine_variants.py: candidates + consensus),
engine_back steps 1-4 (first model of the pyramid, no refine) and engine_back.run (everything: refine, tiles,
triangles, mirror; slow, not in the default run). A model is correct if the true pairs lie (median) within
2 + 3*pixscale reference px of it.

Run:  python research/synthetic.py [cases_per_scenario] [scenario numbers, e.g. 1,2,11 or all] [engines]
      engines: names of ALL_ENGINES separated by ";" (default: new engine, engine_back steps 1-4)
      (the default run is also saved to research/synthetic_results.txt)
"""

import sys
import time
from dataclasses import dataclass, replace

import numpy as np
from astropy.table import Table

from starmatch import engine_back as eb

sys.path.insert(0, "research")
from engine_variants import VARIANTS, make  # noqa: E402

M_FIELD = 20.0  # field limiting magnitude (true scale)
LF_SLOPE = 0.3  # log N ~ LF_SLOPE * m
L = 1000.0  # field side [reference px] (area L**2)


@dataclass
class Scenario:
    name: str
    n_field: float = 200  # expected field stars
    ref_area: float = 4  # reference area / field area
    coverage: float = 1.0  # part of the field inside the reference
    cluster: str = ""  # "in": cluster in the field, "out": in the reference, outside the field
    ref_depth: float = 0.0  # reference limit - field limit [mag]
    band: bool = False  # 25% of stars +-1 mag in the field
    saturated: bool = False  # the 5 brightest field stars: one magnitude, 1 px position noise
    false_det: float = 0.0  # false detections in the field, part of the field stars
    scale_err: float = 0.0  # error of the pixel scale given to the engines
    distortion: float = 0.0  # radial, at the field edge
    holes: bool = False  # about 20% of the field without stars
    aspect: float = 1.0  # field side ratio
    unrelated: bool = False  # field from another sky
    mirror: bool = False  # field mirrored


SCENARIOS = [
    Scenario("1 few stars", n_field=12),
    Scenario("2 normal density"),
    Scenario("3 many stars", n_field=3000),
    Scenario("4 few, ref 10x", n_field=12, ref_area=10),
    Scenario("5 normal, ref 10x", ref_area=10),
    Scenario("6 many, ref 10x", n_field=3000, ref_area=10),
    Scenario("7 cluster in field", cluster="in"),
    Scenario("8 cluster outside field", cluster="out"),
    Scenario("9 coverage 50%", coverage=0.5),
    Scenario("10 coverage 25%", coverage=0.25),
    Scenario("11 coverage 10%", coverage=0.1),
    Scenario("12 shallow ref -3 mag", ref_depth=-3),
    Scenario("13 deep ref +2 mag", ref_depth=2),
    Scenario("14 other band", band=True),
    Scenario("15 saturated", saturated=True),
    Scenario("16 false detections 10%", false_det=0.1),
    Scenario("17 pixscale 1% off", scale_err=0.01),
    Scenario("18 pixscale 3% off", scale_err=0.03),
    Scenario("19 pixscale 6% off", scale_err=0.06),
    Scenario("20 distortion 0.5%", distortion=0.005),
    Scenario("21 holes 20%", holes=True),
    Scenario("22 elongated 1:4", aspect=4),
    Scenario("23a unrelated, few", n_field=12, unrelated=True),
    Scenario("23b unrelated, normal", unrelated=True),
    Scenario("23c unrelated, many", n_field=3000, unrelated=True),
    Scenario("24 mirror", mirror=True),
]


# ----------------------------------------------------------------------------------------------- simulation


def magnitudes(n, m_max, rng):
    """n magnitudes of the luminosity function, fainter than m_max - 12, brighter than m_max."""
    u = rng.uniform(10 ** (-LF_SLOPE * 12), 1, n)
    return m_max + np.log10(u) / LF_SLOPE


def plummer(n, a, rng):
    r = a / np.sqrt(rng.uniform(0.001, 0.98, n) ** (-2 / 3) - 1)
    phi = rng.uniform(0, 2 * np.pi, n)
    return r * np.cos(phi), r * np.sin(phi)


def to_field(x, y, g):
    """Sky (reference px) -> field frame centred on the field (reference px units, not scaled)."""
    dx, dy = x - g["cx"], y - g["cy"]
    c, s = np.cos(g["theta"]), np.sin(g["theta"])
    return c * dx + s * dy, -s * dx + c * dy


def in_footprint(x, y, g):
    u, v = to_field(x, y, g)
    return (np.abs(u) < g["w"] / 2) & (np.abs(v) < g["h"] / 2)


def geometry(sc, rng):
    lr = L * np.sqrt(sc.ref_area)
    w, h = L * np.sqrt(sc.aspect), L / np.sqrt(sc.aspect)
    theta = rng.uniform(0, 2 * np.pi)
    ex = (w * abs(np.cos(theta)) + h * abs(np.sin(theta))) / 2
    ey = (w * abs(np.sin(theta)) + h * abs(np.cos(theta))) / 2
    g = {"lr": lr, "w": w, "h": h, "theta": theta}
    if sc.coverage >= 1:
        g["cx"] = rng.uniform(-max(lr / 2 - ex, 0), max(lr / 2 - ex, 0))
        g["cy"] = rng.uniform(-max(lr / 2 - ey, 0), max(lr / 2 - ey, 0))
        return g
    # partial coverage: shift the field from the centre until the given part of it is inside the reference
    pu, pv = np.meshgrid(np.linspace(-w / 2, w / 2, 40), np.linspace(-h / 2, h / 2, 40))
    c, s = np.cos(theta), np.sin(theta)
    px, py = c * pu.ravel() - s * pv.ravel(), s * pu.ravel() + c * pv.ravel()
    phi = rng.uniform(0, 2 * np.pi)
    lo, hi = 0.0, lr + w + h
    for _ in range(40):
        d = (lo + hi) / 2
        x, y = px + d * np.cos(phi), py + d * np.sin(phi)
        inside = np.mean((np.abs(x) < lr / 2) & (np.abs(y) < lr / 2))
        lo, hi = (d, hi) if inside > sc.coverage else (lo, d)
    g["cx"], g["cy"] = d * np.cos(phi), d * np.sin(phi)
    return g


def sky(sc, g, m_gen, rng):
    """True stars (x, y in reference px, magnitude) over the reference and the field."""
    ex = ey = (g["w"] + g["h"]) / 2
    x0, x1 = min(-g["lr"] / 2, g["cx"] - ex), max(g["lr"] / 2, g["cx"] + ex)
    y0, y1 = min(-g["lr"] / 2, g["cy"] - ey), max(g["lr"] / 2, g["cy"] + ey)
    k = 10 ** (LF_SLOPE * (m_gen - M_FIELD))  # stars to m_gen per star to M_FIELD
    n = rng.poisson(sc.n_field / L**2 * (x1 - x0) * (y1 - y0) * k)
    x, y, m = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), magnitudes(n, m_gen, rng)
    if sc.cluster:
        nc, a = (300, 0.08 * L) if sc.cluster == "in" else (3000, 0.1 * L)
        if sc.cluster == "in":
            u, v = rng.uniform(-0.25, 0.25, 2) * [g["w"], g["h"]]
            c, s = np.cos(g["theta"]), np.sin(g["theta"])
            ccx, ccy = g["cx"] + c * u - s * v, g["cy"] + s * u + c * v
        else:  # a reference point far from the field
            for _ in range(1000):
                ccx, ccy = rng.uniform(-g["lr"] / 2 + 2 * a, g["lr"] / 2 - 2 * a, 2)
                if np.hypot(ccx - g["cx"], ccy - g["cy"]) > (g["w"] + g["h"]) / 2 * 0.71 + 4 * a:
                    break
        n = rng.poisson(nc * k)
        dx, dy = plummer(n, a, rng)
        x, y, m = np.r_[x, ccx + dx], np.r_[y, ccy + dy], np.r_[m, magnitudes(n, m_gen, rng)]
    return x, y, m


def observe(x, y, m, limit, px_size, rng):
    """Detections: magnitude and position noise growing to the limit; px_size: reference px per catalogue px."""
    f = 10 ** (0.4 * np.minimum(m - limit, 0.5))  # noise of the faintest detectable stars, not beyond
    mo = m + rng.normal(0, 0.05 + 0.25 * f)
    keep = mo < limit
    sp = (0.1 + 0.9 * f) * px_size
    return x + rng.normal(0, sp), y + rng.normal(0, sp), mo, keep


def simulate(sc, rng):
    """(reference Table, field Table, true pixel scale, pixel scale given to the engines)."""
    g = geometry(sc, rng)
    p = float(np.exp(rng.uniform(np.log(0.2), np.log(2))))  # reference px per field px
    m_ref = M_FIELD + sc.ref_depth + rng.uniform(-0.3, 0.3)
    m_gen = max(M_FIELD + 1.5, m_ref) + 0.5
    x, y, m = sky(sc, g, m_gen, rng)
    sid = np.arange(len(x))

    k = (np.abs(x) < g["lr"] / 2) & (np.abs(y) < g["lr"] / 2)
    rx, ry, rm, keep = observe(x[k], y[k], m[k], m_ref, 1.0, rng)
    ref = Table({"x": rx[keep], "y": ry[keep], "mag": rm[keep], "sky": sid[k][keep]})

    if sc.unrelated:  # the field from another sky
        x, y, m = sky(sc, g, m_gen, rng)
        sid = -np.arange(1, len(x) + 1)
    k = in_footprint(x, y, g)
    mf = m[k] + (rng.random(k.sum()) < 0.25) * rng.normal(0, 1, k.sum()) * sc.band
    fx, fy, fm, keep = observe(x[k], y[k], mf, M_FIELD, p, rng)
    fx, fy, fm, fid = fx[keep], fy[keep], fm[keep], sid[k][keep]
    u, v = to_field(fx, fy, g)  # field frame, reference px units
    if sc.false_det:
        n = int(round(sc.false_det * len(u)))
        u = np.r_[u, rng.uniform(-g["w"] / 2, g["w"] / 2, n)]
        v = np.r_[v, rng.uniform(-g["h"] / 2, g["h"] / 2, n)]
        fm = np.r_[fm, rng.uniform(fm.min() if len(fm) else 10, M_FIELD, n)]
        fid = np.r_[fid, np.full(n, -10**9)]
    if sc.holes:  # two circles and a bad column band
        hole = np.zeros(len(u), bool)
        for _ in range(2):
            hu, hv = rng.uniform(-0.5, 0.5, 2) * [g["w"], g["h"]]
            hole |= np.hypot(u - hu, v - hv) < 0.18 * L
        bu = rng.uniform(-0.5, 0.47) * g["w"]
        hole |= (u > bu) & (u < bu + 0.03 * g["w"])
        u, v, fm, fid = u[~hole], v[~hole], fm[~hole], fid[~hole]
    u, v = u / p, v / p  # field px
    if sc.distortion:
        r_edge = L / 2 / p
        f = 1 + sc.distortion * (u**2 + v**2) / r_edge**2
        u, v = u * f, v * f
    if sc.mirror:
        u = -u
    if sc.saturated and len(fm) > 5:
        o = np.argsort(fm)[:5]
        fm[o] = fm[o].max()
        u[o] += rng.normal(0, 1, 5)
        v[o] += rng.normal(0, 1, 5)
    fld = Table({"x": u + g["w"] / 2 / p + rng.uniform(0, 200), "y": v + g["h"] / 2 / p + rng.uniform(0, 200),
                 "mag": fm + rng.uniform(-2, 2), "sky": fid})  # fmt: skip
    s_given = p * (1 + sc.scale_err * rng.choice([-1, 1]))
    return ref, fld, p, s_given


# ----------------------------------------------------------------------------------------------- evaluation


def true_pairs(ref, fld):
    rows = {s: k for k, s in enumerate(np.asarray(ref["sky"]))}
    pairs = [(k, rows[s]) for k, s in enumerate(np.asarray(fld["sky"])) if s in rows]
    return np.array(pairs, int).reshape(-1, 2)


def verdict(pred, ref, fld, p):
    """pred(field x, y) -> reference x, y; None: no model. True / False."""
    if pred is None:
        return None
    tp = true_pairs(ref, fld)
    if len(tp) == 0:
        return False
    px, py = pred(np.asarray(fld["x"], float)[tp[:, 0]], np.asarray(fld["y"], float)[tp[:, 0]])
    d = np.hypot(px - np.asarray(ref["x"])[tp[:, 1]], py - np.asarray(ref["y"])[tp[:, 1]])
    return bool(np.median(d) < 2 + 3 * p)


def predict(m):
    """StarMatch model -> function (field x, y) -> reference x, y (for verdict); None: no model."""
    if m is None:
        return None
    p, q, x0, y0, mirror = m["p"], m["q"], m["x0"], m["y0"], m["mirror"]
    return lambda x, y: (p * mirror * x - q * y + x0, q * mirror * x + p * y + y0)


def new_engine(variant="engine", reference_mode=None, unknown_scale=False):
    """The new engine (a variant of research/engine_variants.py); unknown_scale: pixscale=None."""

    def run_new(ref, fld, s):
        sm = make(variant, fld, ref, None if unknown_scale else s, reference_mode)  # sorts both in place
        try:
            sm.run()
        except ValueError:
            return None
        return predict(sm.model)

    return run_new


def run_back_steps(ref, fld, s):
    """engine_back steps 1-4: the first model of the pyramid (tables sorted by mag)."""
    p = replace(eb.Params(pixscale=s), tol_field=eb.Params().tol / s)
    ratio = eb.area_ratio(ref, fld, s)
    for nb in eb.pyramid(ref, fld, p, ratio):
        init = eb.initial_model(ref, fld, p, ratio, nb)
        if init is not None:
            (tx, a, _, *_), (ty, b, *_) = init[0], init[1]  # ref -> field: fx = tx + a rx - b ry
            det = a * a + b * b

            def pred(x, y, tx=tx, ty=ty, a=a, b=b, det=det):  # inverse similarity
                dx, dy = x - tx, y - ty
                return (a * dx + b * dy) / det, (-b * dx + a * dy) / det

            return pred
    return None


def run_back(ref, fld, s):
    try:
        r = eb.run(ref, fld, eb.Params(pixscale=s))
    except eb.MatchError:
        return None
    return r.transform.field_to_ref


ENGINES = {"new": new_engine(), "back 1-4": run_back_steps}  # default; "back full": run_back - slow, later
ALL_ENGINES = {
    **{f"new {v}": new_engine(v) for v in VARIANTS},
    **{f"new {v} brightest": new_engine(v, "brightest") for v in VARIANTS},
    **{f"new {v} windows": new_engine(v, "windows") for v in VARIANTS},
    "new unknown scale": new_engine(unknown_scale=True),
    "new brightest unknown scale": new_engine(reference_mode="brightest", unknown_scale=True),
    "back 1-4": run_back_steps,
    "back full": run_back,
}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    chosen = SCENARIOS
    if len(sys.argv) > 2 and sys.argv[2] != "all":
        want = sys.argv[2].split(",")
        chosen = [sc for sc in SCENARIOS if sc.name.split()[0] in want]
    engines = ENGINES if len(sys.argv) <= 3 else {e: ALL_ENGINES[e] for e in sys.argv[3].split(";")}
    lines = [f"{n} cases per scenario: correct / wrong / no model, time median (max) ms"]
    lines.append(f"  {'scenario':26s} {'field':>6s} {'ref':>6s} | " + " | ".join(f"{e:>26s}" for e in engines))
    print("\n".join(lines), flush=True)
    for k, sc in enumerate(SCENARIOS):
        if sc not in chosen:
            continue
        res = {e: [0, 0, 0, []] for e in engines}
        nf, nr = [], []
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([k, t]))
            nf.append(len(fld))
            nr.append(len(ref))
            for e, fn in engines.items():
                r, f = ref.copy(), fld.copy()
                if e == "back 1-4":
                    r.sort("mag")
                    f.sort("mag")
                t0 = time.perf_counter()
                pred = fn(r, f, s)
                dt = 1e3 * (time.perf_counter() - t0)
                v = verdict(pred, r, f, p)
                res[e][0 if v else (2 if v is None else 1)] += 1
                res[e][3].append(dt)
        line = f"  {sc.name:26s} {np.median(nf):6.0f} {np.median(nr):6.0f} | " + " | ".join(
            f"{c:2d}/{w:2d}/{z:2d} {np.median(t):6.0f} ({max(t):5.0f})" for c, w, z, t in res.values())
        print(line, flush=True)
        lines.append(line)
    if len(sys.argv) <= 2:
        with open("research/synthetic_results.txt", "w") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
