"""The three engines end to end, on the same cases (for docs/DEVELOPMENT.md, 2026-12-18).

- ``lib``: ``starmatch/starmatch_lib.py``, the original 2023 code, run as it was used (``pixscale``,
  ``fieldStarsRatio`` = field / reference area, ``nb_use`` 200): features -> random triangles -> polynomial of order 2.
  It has no verification, so it always returns a model unless it crashes (with fewer than ``nb_use`` stars it always
  does: a float slice index); ``random`` is seeded per case.
- ``back``: ``engine_back.run`` (pyramid, triangles, tiles, refinement with the significance test, order 1-4); the
  mirror as the old ``core.match`` did it: the mirrored field if the direct match fails.
- ``engine``: ``engine.StarMatch(field, reference, pixscale).run()`` (patterns, consensus, refinement, WCS).

A model is correct if the true pairs lie (median) within 2 + 3*pixscale reference px of it (research/synthetic.py);
``err`` is that median for the correct models (reference px), the median over the cases.

Run:  python research/compare_engines.py [cases] [synthetic|real|unknown]    -> research/compare_engines_<part>.txt
"""

import contextlib
import io
import random
import sys
import time

import numpy as np
from astropy.table import Table

sys.path.insert(0, "research")
np.float = float  # starmatch_lib uses numpy.float (removed in numpy 1.24)
from real_data import PAIRS, UNRELATED, table  # noqa: E402
from real_data import SCENARIOS as REAL_SCENARIOS  # noqa: E402
from synthetic import SCENARIOS, simulate, true_pairs  # noqa: E402

from starmatch import at_epoch, load_field_file, load_reference_file, match, match_sky  # noqa: E402
from starmatch import engine_back as eb  # noqa: E402
from starmatch import starmatch_lib as lib  # noqa: E402
from starmatch.core import radec2tan  # noqa: E402
from starmatch.engine import StarMatch  # noqa: E402

DATA = "examples/data/"


def run_lib(ref, fld, s, seed):
    random.seed(seed)
    sm = lib.StarMatch()
    sm.pixscale = s
    sm.fieldStarsRatio = min(eb.area_ratio(ref, fld, s), 1.0)
    sm.ref_xr, sm.ref_yr, sm.ref_mr = (list(np.asarray(ref[c], float)) for c in ("x", "y", "mag"))
    sm.field_xr, sm.field_yr, sm.field_mr = (list(np.asarray(fld[c], float)) for c in ("x", "y", "mag"))
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # its prints
            sm.go()
        px, py = sm.p_fr_x, sm.p_fr_y
    except TypeError:  # with fewer than nb_use stars: a float slice index
        return "crash"
    except (ValueError, np.linalg.LinAlgError):  # no candidates or no triangle confirmed: no model
        return None
    return lambda x, y: lib.coo_trans(x, y, px, py)


def run_back(ref, fld, s, seed, unknown=False):
    for m in (1, -1):
        f = fld.copy()
        f["x"] = m * np.asarray(f["x"])
        try:
            r = eb.run(ref, f, eb.Params(pixscale=1.0 if unknown else s), (0.05, 20.0) if unknown else None)
        except eb.MatchError:
            continue
        return lambda x, y, m=m, t=r.transform: t.field_to_ref(m * np.asarray(x), np.asarray(y))
    return None


def run_engine(ref, fld, s, seed, unknown=False):
    try:
        w = StarMatch(fld.copy(), ref.copy(), None if unknown else s).run()
    except ValueError:
        return None
    return None if w is None else (lambda x, y: w.all_pix2world(x, y, 1))


ENGINES = {"lib": run_lib, "back": run_back, "engine": run_engine}


def error(pred, ref, fld):
    """Median distance of the true pairs from the model [reference px]; None: no true pairs."""
    tp = true_pairs(ref, fld)
    if len(tp) == 0:
        return None
    px, py = pred(np.asarray(fld["x"], float)[tp[:, 0]], np.asarray(fld["y"], float)[tp[:, 0]])
    return float(np.median(np.hypot(px - np.asarray(ref["x"])[tp[:, 1]], py - np.asarray(ref["y"])[tp[:, 1]])))


def score(engines, cases, unknown=False):
    """cases: (ref, fld, true scale, given scale, seed) -> {engine: [correct, wrong, none, crash, errors, times]}."""
    res = {e: [0, 0, 0, 0, [], []] for e in engines}
    for ref, fld, p, s, seed in cases:
        for e in engines:
            t0 = time.perf_counter()
            pred = ENGINES[e](ref, fld, s, seed, unknown) if unknown else ENGINES[e](ref, fld, s, seed)
            res[e][5].append(1e3 * (time.perf_counter() - t0))
            if pred is None or pred == "crash":
                res[e][2 if pred is None else 3] += 1
                continue
            try:
                err = error(pred, ref, fld)
            except Exception:  # a degenerate polynomial
                err = None
            ok = err is not None and err < 2 + 3 * p
            res[e][0 if ok else 1] += 1
            if ok:
                res[e][4].append(err)
    return res


def cell(r, related=True):
    good, wrong, none, crash, errs, times = r
    if not related:  # every model is false
        return f"{good + wrong} false{f' ({crash} crash)' if crash else ''}, {np.median(times):.0f} ms"
    err = f"{np.median(errs):.2f}" if errs else "-"
    return f"{good}/{wrong}/{none + crash}{'*' if crash else ''} {err} {np.median(times):.0f}"


def synthetic(n, engines, unknown=False):
    lines = [f"Synthetic, {n} cases per scenario ({'unknown' if unknown else 'known'} pixel scale): "
             "correct/wrong/no model (* incl. crashes), median err [ref px], median ms"]
    lines.append(f"{'scenario':26s}" + "".join(f"{e:>28s}" for e in engines))
    print("\n".join(lines), flush=True)
    total = {e: [0, 0, 0, 0, [], []] for e in engines}
    for k, sc in enumerate(SCENARIOS):
        cases = []
        for t in range(n):
            ref, fld, p, s = simulate(sc, np.random.default_rng([k, t]))
            cases.append((ref, fld, p, s, 1000 * k + t))
        res = score(engines, cases, unknown)
        lines.append(f"{sc.name:26s}" + "".join(f"{cell(res[e], not sc.unrelated):>28s}" for e in engines))
        print(lines[-1], flush=True)
        for e in engines:
            if not sc.unrelated:
                total[e] = [a + b for a, b in zip(total[e], res[e], strict=True)]
    lines.append(f"{'all related':26s}" + "".join(f"{cell(total[e]):>28s}" for e in engines))
    lines.append(" ".join(f"{e}: total {sum(total[e][5]) / 1e3:.1f} s, mean {np.mean(total[e][5]):.0f} ms;"
                          for e in engines))
    return lines


def real_data():
    """The real pairs with the truth from engine.py (match / match_sky): "sky" = reference row, "rx", "ry"."""
    data = {}
    for name, (r, f, p) in PAIRS.items():
        ref, fld = table(load_reference_file(DATA + r)), table(load_field_file(DATA + f))
        px, py = match(ref, fld, pixscale=p).wcs.all_pix2world(np.asarray(fld["x"]), np.asarray(fld["y"]), 1)
        data[name] = truth(ref, fld, px, py, p)
    gaia = at_epoch(load_reference_file(DATA + "FS001_gaia.txt"), "2012-10-12T01:46:40")
    fld = table(load_field_file(DATA + "FS001_121011_1_J.ap"))
    w = match_sky(fld, gaia, pixscale=0.288).wcs
    ra0, dec0 = np.mean(gaia["ra"]), np.mean(gaia["dec"])
    xi, eta = radec2tan(np.asarray(gaia["ra"]), np.asarray(gaia["dec"]), ra0, dec0)
    px, py = radec2tan(*w.all_pix2world(np.asarray(fld["x"]), np.asarray(fld["y"]), 1), ra0, dec0)
    ref = Table({"x": -xi, "y": eta, "mag": np.asarray(gaia["mag"], float)})  # arcsec, east to the left
    data["FS001-Gaia"] = truth(ref, fld, -px, py, 0.288)
    return data


def truth(ref, fld, px, py, p):
    ref["sky"] = np.arange(len(ref))
    d = np.hypot(px[:, None] - np.asarray(ref["x"]), py[:, None] - np.asarray(ref["y"]))
    fld["sky"] = np.where(d.min(axis=1) < max(p, 1), d.argmin(axis=1), -1 - np.arange(len(fld)))
    fld["rx"], fld["ry"] = px, py
    return ref, fld, p


def degrade(sc, ref, fld, rng):
    from real_data import degrade as d

    ref, fld = d(sc, ref, fld, rng)
    a = rng.uniform(0, 2 * np.pi)  # random rotation of the field
    x, y = np.asarray(fld["x"]), np.asarray(fld["y"])
    fld["x"], fld["y"] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    return ref, fld


def real(n, engines):
    data = real_data()
    lines = [f"Real data, {n} trials per pair and scenario (known pixel scale, random rotation): "
             "correct/wrong/no model (* incl. crashes), median err [ref px], median ms"]
    lines.append(f"{'scenario':20s}" + "".join(f"{e:>28s}" for e in engines))
    print("\n".join(lines), flush=True)
    total = {e: [0, 0, 0, 0, [], []] for e in engines}
    for k, sc in enumerate(REAL_SCENARIOS):
        cases = []
        for j, (name, (ref0, fld0, p)) in enumerate(data.items()):
            if name == "FS001-Gaia" and sc != "full":
                continue
            for t in range(n):
                ref, fld = degrade(sc, ref0, fld0, np.random.default_rng([k, j, t]))
                cases.append((ref, fld, p, p, 1000 * k + 100 * j + t))
        res = score(engines, cases)
        lines.append(f"{sc:20s}" + "".join(f"{cell(res[e]):>28s}" for e in engines))
        print(lines[-1], flush=True)
        for e in engines:
            total[e] = [a + b for a, b in zip(total[e], res[e], strict=True)]
    lines.append(f"{'all':20s}" + "".join(f"{cell(total[e]):>28s}" for e in engines))
    cases = []
    for k, sc in enumerate(["full", "crop 1/16", "15 stars", "10 stars"]):
        for j, (a, b) in enumerate(UNRELATED):
            if b == "FS001-Gaia" and sc != "full":
                continue
            for t in range(n):
                rng = np.random.default_rng([100 + k, j, t])
                fld = degrade(sc, data[a][0], data[b][1], rng)[1]
                fld["sky"] = -1 - np.arange(len(fld))
                cases.append((data[a][0].copy(), fld, data[b][2], data[b][2], 10000 + 1000 * k + 100 * j + t))
    res = score(engines, cases)
    lines.append(f"{'unrelated':20s}" + "".join(f"{cell(res[e], False):>28s}" for e in engines))
    return lines


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    part = sys.argv[2] if len(sys.argv) > 2 else "synthetic"
    if part == "synthetic":
        lines = synthetic(n, list(ENGINES))
    elif part == "unknown":
        lines = synthetic(n, ["back", "engine"], unknown=True)
    else:
        lines = real(n, list(ENGINES))
    print("\n".join(lines[-3:]))
    with open(f"research/compare_engines_{part}.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
