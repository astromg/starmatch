"""engine.py on real lists (examples/data): SOFI J - J, SOFI J - HAWKI K, SMC K - K and FS001 J - Gaia G.

Truth: the full solution of engine_back (``match`` / ``match_sky``); every field star gets the number of its
reference star ("sky" column), so ``verdict`` of synthetic.py works here too. Every trial: a random rotation, a part of
the field (crops, few stars, overlap) or a shallow incomplete reference with colour noise (Gaia-like), the field as
it is and mirrored; engine.py (mirror=None, default settings), first model only. Unrelated: fields and references
of different sky areas.

Run:  python research/real_data.py [trials per pair] [unknown]     (results: research/real_data_{known,unknown}.txt)
"""

import sys
import time

import numpy as np
from astropy.table import Table

from starmatch import at_epoch, load_field_file, load_reference_file, match, match_sky
from starmatch.engine import StarMatch
from starmatch.core import radec2tan

sys.path.insert(0, "research")
from synthetic import predict, verdict  # noqa: E402

DATA = "examples/data/"
PAIRS = {  # reference, field, reference px per field px
    "SOFI J-J": ("CEP02_081212_1_J.ap", "CEP02_081215_1_J.ap", 1.0),
    "SOFI-HAWKI": ("CEP02_081215_1_J.ap", "CEP02_151230_K_CHIP3.out", 0.368),
    "SMC K-K": ("SMC24_131127_1_K.out", "SMC24_181228_1_K.out", 1.0),
}
UNRELATED = [("SOFI J-J", "SMC K-K"), ("SMC K-K", "SOFI J-J"), ("SMC K-K", "SOFI-HAWKI"), ("SOFI J-J", "FS001-Gaia")]
SCENARIOS = ["full", "crop 1/16", "crop 1/36", "15 stars", "10 stars", "8 stars", "overlap 50%", "overlap 25%",
             "overlap 10%", "Gaia-like", "Gaia-like 12 stars"]  # fmt: skip


def table(t):
    t = Table({k: np.asarray(t[k], float) for k in ("x", "y", "mag")})
    return t[np.isfinite(t["x"]) & np.isfinite(t["y"]) & np.isfinite(t["mag"])]


def with_truth(ref, fld, px, py, p):
    """"sky" column: the reference star nearest to the predicted place (< 1 field px or 1 ref px), else < 0."""
    ref["sky"] = np.arange(len(ref))
    d = np.hypot(px[:, None] - np.asarray(ref["x"]), py[:, None] - np.asarray(ref["y"]))
    near = d.argmin(axis=1)
    fld["sky"] = np.where(d.min(axis=1) < max(p, 1), near, -1 - np.arange(len(fld)))
    fld["rx"], fld["ry"] = px, py
    return ref, fld, p


def load():
    data = {}
    for name, (r, f, p) in PAIRS.items():
        ref, fld = table(load_reference_file(DATA + r)), table(load_field_file(DATA + f))
        px, py = match(ref, fld, pixscale=p).transform.field_to_ref(np.asarray(fld["x"]), np.asarray(fld["y"]))
        data[name] = with_truth(ref, fld, px, py, p)
    gaia = at_epoch(load_reference_file(DATA + "FS001_gaia.txt"), "2012-10-12T01:46:40")
    fld = table(load_field_file(DATA + "FS001_121011_1_J.ap"))
    t = match_sky(fld, gaia, pixscale=0.288).transform
    ra0, dec0 = np.mean(gaia["ra"]), np.mean(gaia["dec"])
    xi, eta = radec2tan(np.asarray(gaia["ra"]), np.asarray(gaia["dec"]), ra0, dec0)
    px, py = radec2tan(*t.pix_to_sky(np.asarray(fld["x"]), np.asarray(fld["y"])), ra0, dec0)
    ref = Table({"x": -xi, "y": eta, "mag": np.asarray(gaia["mag"], float)})  # arcsec, east to the left
    data["FS001-Gaia"] = with_truth(ref, fld, -px, py, 0.288)
    return data


def crop(t, x, y, side, rng):
    x0, y0 = rng.uniform(x.min(), x.max() - side), rng.uniform(y.min(), y.max() - side)
    return t[(x >= x0) & (x < x0 + side) & (y >= y0) & (y < y0 + side)]


def degrade(sc, ref, fld, rng):
    side = min(np.ptp(fld["x"]), np.ptp(fld["y"]))
    if sc.startswith("Gaia-like"):
        ref = ref[np.sort(np.argsort(ref["mag"])[: len(ref) // 4])]
        ref = ref[rng.random(len(ref)) > 0.1]
        fld = fld.copy()
        fld["mag"] += rng.normal(0, 0.15, len(fld)) + (rng.random(len(fld)) < 0.25) * rng.normal(0, 1, len(fld))
    if sc.startswith("crop"):
        fld = crop(fld, fld["x"], fld["y"], side / int(sc.split("/")[1]) ** 0.5, rng)
    if sc.endswith("stars"):  # the brightest stars of a crop 1/9
        fld = crop(fld, fld["x"], fld["y"], side / 3, rng)
        fld = fld[np.argsort(fld["mag"])[: int(sc.split()[-2])]]
    if sc.startswith("overlap"):  # two equal windows with a common part f, in reference px
        f = float(sc.split()[1].rstrip("%")) / 100
        x0, x1 = max(fld["rx"].min(), ref["x"].min()), min(fld["rx"].max(), ref["x"].max())
        y0, y1 = max(fld["ry"].min(), ref["y"].min()), min(fld["ry"].max(), ref["y"].max())
        side = min(x1 - x0, y1 - y0) / (2 - f)
        shift = (1 - f) * side
        wx, wy = x0 + rng.uniform(0, max(x1 - x0 - side - shift, 0)), y0 + rng.uniform(0, max(y1 - y0 - side, 0))
        ref = ref[(ref["x"] >= wx) & (ref["x"] < wx + side) & (ref["y"] >= wy) & (ref["y"] < wy + side)]
        fld = fld[(fld["rx"] >= wx + shift) & (fld["rx"] < wx + shift + side) & (fld["ry"] >= wy)
                  & (fld["ry"] < wy + side)]  # fmt: skip
    return ref.copy(), fld.copy()


def run(ref, fld, p, mirrored, unknown, rng):
    a = rng.uniform(0, 2 * np.pi)
    x, y = np.asarray(fld["x"]) * (-1 if mirrored else 1), np.asarray(fld["y"])
    fld["x"], fld["y"] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    t0 = time.perf_counter()
    try:
        m = StarMatch(fld, ref, None if unknown else p).run()
    except ValueError:
        m = None
    return m, 1e3 * (time.perf_counter() - t0)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    unknown = "unknown" in sys.argv[2:]
    data = load()
    lines = [f"{n} trials per pair, {'unknown' if unknown else 'known'} pixel scale: correct (wrong) of {n}, median ms"]
    lines += [f"{k}: {len(r)} / {len(f)} stars, {(f['sky'] >= 0).sum()} true pairs" for k, (r, f, _) in data.items()]
    lines.append(f"\n{'scenario':20s}{'field':9s}" + "".join(f"{k:>20s}" for k in data))
    print("\n".join(lines), flush=True)
    total = {}
    for k, sc in enumerate(SCENARIOS):
        for mirrored in (False, True):
            row = ""
            for j, (name, (ref0, fld0, p)) in enumerate(data.items()):
                if name == "FS001-Gaia" and sc != "full":  # 90 stars only
                    row += f"{'-':>20s}"
                    continue
                good = wrong = 0
                times = []
                for t in range(n):
                    rng = np.random.default_rng([k, j, t])
                    ref, fld = degrade(sc, ref0, fld0, rng)
                    m, ms = run(ref, fld, p, mirrored, unknown, rng)
                    times.append(ms)
                    if m is not None:
                        ok = verdict(predict(m), ref, fld, p) and m["mirror"] == (-1 if mirrored else 1)
                        good, wrong = good + bool(ok), wrong + (not ok)
                row += f"{f'{good} ({wrong}) {np.median(times):6.0f}':>20s}"
                total[mirrored] = np.add(total.get(mirrored, [0, 0, 0]), [good, wrong, n])
            lines.append(f"{sc:20s}{'mirrored' if mirrored else 'normal':9s}{row}")
            print(lines[-1], flush=True)
    for mirrored, (good, wrong, cases) in total.items():
        lines.append(f"{'mirrored' if mirrored else 'normal'}: {good} correct, {wrong} wrong of {cases}")
    false, cases, times = 0, 0, []
    for k, sc in enumerate(["full", "crop 1/16", "15 stars", "10 stars", "Gaia-like"]):
        for j, (a, b) in enumerate(UNRELATED):
            if b == "FS001-Gaia" and sc != "full":
                continue
            for t in range(n):
                rng = np.random.default_rng([100 + k, j, t])
                if sc.startswith("Gaia"):
                    ref, fld = degrade(sc, data[a][0], data[b][1], rng)
                else:
                    ref, fld = data[a][0].copy(), degrade(sc, data[a][0], data[b][1], rng)[1]
                m, ms = run(ref, fld, data[b][2], False, unknown, rng)
                false, cases = false + (m is not None), cases + 1
                times.append(ms)
    lines.append(f"unrelated: {false} false models of {cases}, median {np.median(times):.0f}, max {max(times):.0f} ms")
    print("\n".join(lines[-3:]))
    with open(f"research/real_data_{'unknown' if unknown else 'known'}.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
