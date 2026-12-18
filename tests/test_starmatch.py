from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from astropy.wcs import WCS, Sip

from starmatch import MatchError, load_daophot_file, load_field_file, load_reference_file, load_wcs, match, save_wcs
from starmatch.cli import main
from starmatch.engine import choose_order, field_to_reference, fit_field_to_reference, match_star_pairs

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
SOFI_J1 = DATA / "CEP02_081212_1_J.ap"
SOFI_J2 = DATA / "CEP02_081215_1_J.ap"
HAWKI = DATA / "CEP02_151230_K_CHIP3.out"
SMC_K1 = DATA / "SMC24_131127_1_K.out"
SMC_K2 = DATA / "SMC24_181228_1_K.out"


def match_files(ref, field, **kw):
    return match(load_reference_file(ref), load_field_file(field), **kw)


def synthetic_pair(n=1500, size=1000.0, angle_deg=12.0, scale=1.0, shift=(35.0, -20.0), seed=0, noise=0.0):
    """Random reference field and the same stars rotated/scaled/shifted (field), with known truth."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, size, n)
    y = rng.uniform(0, size, n)
    m = 12 + np.log10(1 + rng.uniform(0, 1, n) * (10**2.7 - 1)) / 0.3  # power-law luminosity function
    a = np.deg2rad(angle_deg)

    def truth(xr, yr):  # reference -> field
        return (
            (np.cos(a) * xr - np.sin(a) * yr) / scale + shift[0],
            (np.sin(a) * xr + np.cos(a) * yr) / scale + shift[1],
        )

    fx, fy = truth(x, y)
    fx = fx + rng.normal(0, noise, n)
    fy = fy + rng.normal(0, noise, n)
    return (x, y, m), (fx, fy, m + 0.3), truth


# ------------------------------------------------------------------------- engine functions


def test_field_to_reference_equals_astropy():
    rng = np.random.default_rng(0)
    crpix, crval = np.array([500.0, 400.0]), np.array([1000.0, -200.0])
    cd = np.array([[0.36, -0.02], [0.03, 0.37]])
    a, b = np.zeros((4, 4)), np.zeros((4, 4))
    for p, q in [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]:
        a[p, q], b[p, q] = rng.normal(0, 1e-6 * 300.0 ** (2 - p - q)), rng.normal(0, 1e-6 * 300.0 ** (2 - p - q))
    w = WCS(naxis=2)
    w.wcs.crpix, w.wcs.crval, w.wcs.cd, w.wcs.ctype = crpix, crval, cd, ["X-SIP", "Y-SIP"]
    w.sip = Sip(a, b, None, None, crpix)
    x, y = rng.uniform(0, 1000, 200), rng.uniform(0, 800, 200)
    np.testing.assert_allclose(field_to_reference(x, y, crpix, crval, cd, a, b), w.all_pix2world(x, y, 1), atol=1e-9)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_fit_field_to_reference_exact(order):
    """A polynomial of the order is recovered exactly (SIP form: CRVAL, CD, A, B)."""
    rng = np.random.default_rng(order)
    x, y = rng.uniform(0, 2000, 300), rng.uniform(0, 2000, 300)
    crpix = np.array([1000.0, 1000.0])
    crval, cd = np.array([10.0, 20.0]), np.array([[0.5, 0.1], [-0.1, -0.5]])  # mirrored
    a = b = None
    if order > 1:
        a, b = np.zeros((order + 1, order + 1)), np.zeros((order + 1, order + 1))
        for p in range(order + 1):
            for q in range(order + 1 - p):
                if p + q >= 2:
                    a[p, q], b[p, q] = rng.normal(0, 1e-3 / 1000.0 ** (p + q - 1), 2)
    xr, yr = field_to_reference(x, y, crpix, crval, cd, a, b)
    c2, cd2, a2, b2 = fit_field_to_reference(x, y, xr, yr, crpix, order)
    np.testing.assert_allclose(c2, crval, atol=1e-8)
    np.testing.assert_allclose(cd2, cd, atol=1e-10)
    np.testing.assert_allclose(field_to_reference(x, y, crpix, c2, cd2, a2, b2), (xr, yr), atol=1e-8)


@pytest.mark.parametrize("seed", range(3))
def test_match_star_pairs_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    n, m, r = rng.integers(1, 1000), rng.integers(1, 2000), rng.uniform(0.3, 5)
    x, y = rng.uniform(-8, 108, n), rng.uniform(-8, 108, n)
    xr, yr = rng.uniform(0, 100, m), rng.uniform(0, 100, m)
    i, j, d = match_star_pairs(x, y, xr, yr, r)
    dist = np.hypot(x[:, None] - xr, y[:, None] - yr)
    near, dmin = dist.argmin(1), dist.min(1)
    ok = np.nonzero(dmin < r)[0]
    best = {}  # one to one: each reference star keeps its closest field star
    for k in ok[np.argsort(dmin[ok], kind="stable")]:
        best.setdefault(near[k], k)
    expected = np.sort(list(best.values()))
    np.testing.assert_array_equal(i, expected)
    np.testing.assert_array_equal(j, near[expected])
    np.testing.assert_allclose(d, dmin[expected])


def test_choose_order_radial_and_few_pairs():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 2000, 400), rng.uniform(0, 2000, 400)
    u, v = x - 1000, y - 1000
    f = 1 + 3e-8 * (u * u + v * v)  # barrel distortion: 3rd order
    xr, yr = u * f + rng.normal(0, 0.05, 400), v * f + rng.normal(0, 0.05, 400)
    order, loo = choose_order(x, y, xr, yr, np.array([1000.0, 1000.0]))
    assert order == 3 and set(loo) == {1, 2, 3, 4} and loo[3] < 0.5 * loo[2]
    order, loo = choose_order(x[:20], y[:20], xr[:20], yr[:20], np.array([1000.0, 1000.0]))  # < 30 pairs: linear
    assert order == 1 and set(loo) == {1}


# ------------------------------------------------------------------------- match


@pytest.mark.parametrize("angle,scale", [(12.0, 1.0), (180.0, 0.5), (30, 2.7)])
def test_synthetic_transform_recovered(angle, scale):
    ref, field, truth = synthetic_pair(angle_deg=angle, scale=scale)
    r = match(ref, field, pixscale=scale)
    assert r.n > 0.95 * len(ref[0]) and r.order == 1
    np.testing.assert_array_equal(r.reference_idx, r.field_idx)  # synthetic: same star order
    x, y = r.wcs.all_pix2world(field[0], field[1], 1)
    np.testing.assert_allclose(x, ref[0], atol=1e-6)
    np.testing.assert_allclose(y, ref[1], atol=1e-6)
    tx, ty = truth(ref[0], ref[1])
    x, y = r.wcs.all_world2pix(ref[0], ref[1], 1)
    np.testing.assert_allclose(x, tx, atol=1e-6)
    np.testing.assert_allclose(y, ty, atol=1e-6)
    assert r.scale == pytest.approx(scale, rel=1e-6) and not r.flipped
    assert np.cos(np.radians(r.rotation + angle)) == pytest.approx(1.0)


def test_noisy_positions():
    ref, field, truth = synthetic_pair(noise=0.2, seed=3)
    r = match(ref, field)
    tx, ty = truth(ref[0], ref[1])
    x, y = r.wcs.all_world2pix(ref[0], ref[1], 1)
    assert np.max(np.hypot(x - tx, y - ty)) < 0.1
    assert r.rms == pytest.approx(0.2 * np.sqrt(2), rel=0.2)  # 2D rms, noise only in the field


def test_deterministic():
    ref, field, _ = synthetic_pair(n=600, noise=0.1)
    a, b = match(ref, field), match(ref, field)
    np.testing.assert_array_equal(a.wcs.wcs.cd, b.wcs.wcs.cd)
    np.testing.assert_array_equal(a.reference_idx, b.reference_idx)


@pytest.mark.parametrize("n", [300, 3000])
def test_unrelated_fields_fail(n):
    ref, _, _ = synthetic_pair(n=n, seed=1)
    _, other, _ = synthetic_pair(n=n, seed=2, angle_deg=40)
    with pytest.raises(MatchError):
        match(ref, other)


def test_wrong_pixscale_fails():
    with pytest.raises(MatchError):
        match_files(SOFI_J2, HAWKI, pixscale=1.0)


def test_input_forms():
    ref, field, _ = synthetic_pair(n=500)
    expected = match(ref, field).wcs.wcs.cd  # (x, y, mag) arrays
    table = Table({"id": np.arange(500), "x": field[0], "y": field[1], "mag": field[2]})
    np.testing.assert_allclose(match(Table(ref, names=("x", "y", "mag")), table).wcs.wcs.cd, expected)
    with pytest.raises(ValueError, match="needs columns x, y, mag"):
        match(ref, Table({"X": field[0], "Y": field[1], "mag": field[2]}))


def test_order_radial_distortion():
    # barrel distortion x*r^2 is 3rd order: leave-one-out must prefer order 3 over 2
    ref, field, _ = synthetic_pair(n=800, angle_deg=20, seed=3, noise=0.03)
    fx, fy, fm = field
    c = np.array([fx.mean(), fy.mean()])
    r2 = ((fx - c[0]) ** 2 + (fy - c[1]) ** 2) / 1000**2
    field = (c[0] + (fx - c[0]) * (1 + 2e-3 * r2), c[1] + (fy - c[1]) * (1 + 2e-3 * r2), fm)
    r = match(ref, field)
    assert r.order == 3 and r.rms < 0.1
    assert r.engine.loo[3] < 0.5 * r.engine.loo[2]
    assert list(r.wcs.wcs.ctype) == ["X-SIP", "Y-SIP"] and r.wcs.sip.a.shape == (4, 4)


# ---------------------------------------------------------------- real data


@pytest.mark.parametrize(
    "ref,field,pixscale,min_pairs,max_rms,order",
    [(SOFI_J1, SOFI_J2, 1.0, 800, 0.36, 2), (SOFI_J2, HAWKI, 0.368, 420, 0.27, 3),
     (SMC_K1, SMC_K2, 1.0, 1400, 0.24, 4)],
)
def test_real_data(ref, field, pixscale, min_pairs, max_rms, order):
    r = match_files(ref, field, pixscale=pixscale)
    assert r.n > min_pairs and r.rms < max_rms and r.order == order
    assert r.scale == pytest.approx(pixscale, rel=0.01)
    p = r.pairs  # one row per pair, with daophot ids and residuals
    assert len(p) == r.n and {"id_ref", "id", "dx", "dy"} <= set(p.colnames)
    assert np.sqrt(np.mean(p["dx"] ** 2 + p["dy"] ** 2)) == pytest.approx(r.rms, rel=1e-6)
    x, y = r.wcs.all_pix2world(np.asarray(p["x"]), np.asarray(p["y"]), 1)
    np.testing.assert_allclose(x - p["x_ref"], p["dx"], atol=1e-9)


def test_real_data_mirrored():
    ref, fld = load_reference_file(SMC_K1), load_field_file(SMC_K2)
    fld["x"] = -fld["x"]
    r = match(ref, fld)
    assert r.flipped and r.order == 4 and r.n > 1400 and r.rms < 0.24


def test_small_field():
    """A real field of 1/36 of the reference (180 px of 1024)."""
    ref, fld = load_reference_file(SOFI_J1), load_field_file(SOFI_J2)
    x, y = np.asarray(fld["x"]), np.asarray(fld["y"])
    keep = np.nonzero((x >= 561) & (x < 741) & (y >= 391) & (y < 571))[0]
    r = match(ref, fld[keep])
    assert r.n > 20
    full = match(ref, fld)  # truth: the pairs of the full field
    partner = dict(zip(full.reference_idx, full.field_idx, strict=True))
    ok = [partner.get(i) == keep[j] for i, j in zip(r.reference_idx, r.field_idx, strict=True)]
    assert np.mean(ok) > 0.9


def test_unrelated_small_field_fails():
    ref, _, _ = synthetic_pair(n=3000, size=1800.0, seed=5)
    _, (x, y, m), _ = synthetic_pair(n=3000, size=1800.0, seed=6)
    k = (x >= 700) & (x < 1000) & (y >= 600) & (y < 900)
    with pytest.raises(MatchError):
        match(ref, (x[k], y[k], m[k]))


# ------------------------------------------------------------------------- io


def test_load_field_file(tmp_path):
    cat = load_field_file(SOFI_J1)  # daophot .ap: 2 lines per star, 6 apertures
    ap = [f"{m}{i}" for i in range(1, 7) for m in ("mag", "mag_err")]
    assert cat.colnames == ["id", "x", "y", "mag", "mag_err", *ap] and len(cat) == 1361
    assert cat["id"].dtype.kind == "i"
    assert np.isnan(cat["mag"]).sum() == 219 and np.isnan(cat["mag_err"]).sum() == 226  # 99.999, 9.999 -> nan
    assert np.nanmax(cat["mag6"]) < 99 and np.array_equal(cat["mag"], cat["mag1"], equal_nan=True)
    out = load_field_file(HAWKI)  # .als-like: 1 line per star
    assert out.colnames == ["id", "x", "y", "mag", "mag_err", "sky", "chi", "sharp"] and len(out) == 801
    assert out["chi"][0] == pytest.approx(4.506)
    with pytest.raises(ValueError, match="not recognised"):
        load_daophot_file(DATA / "FS001_gaia.txt")
    p = tmp_path / "stars.txt"
    p.write_text("id,x,y,mag\nA,10.0,20.0,12.5\nB,30.0,40.0,\n")  # CSV with a header, missing mag
    cat = load_field_file(p)
    assert list(cat["id"]) == ["A", "B"] and list(cat["x"]) == [10, 30] and np.isnan(cat["mag"][1])
    p.write_text("1 10 20 0.5 12.5\n2 30 40 0.6 13.5\n")  # no header: column numbers from 0
    cat = load_field_file(p, columns={"x": 1, "y": 2, "mag": 4})
    assert list(cat["y"]) == [20, 40] and list(cat["mag"]) == [12.5, 13.5]
    with pytest.raises(ValueError, match="cant load"):
        load_field_file(p, columns={"x": 1, "y": 2})


def test_load_reference_file(tmp_path):
    assert {"x", "y", "mag"} <= set(load_reference_file(SOFI_J1).colnames)  # pixel reference
    p = tmp_path / "ref.txt"
    p.write_text("10.0 -20.0 15.0 1.5\n10.1 -20.1 16.0 --\n")  # sky reference, no header
    cat = load_reference_file(p, columns={"ra": 0, "dec": 1, "mag": 2, "pmra": 3})
    assert list(cat["dec"]) == [-20.0, -20.1] and cat["pmra"][0] == 1.5 and np.isnan(cat["pmra"][1])
    with pytest.raises(ValueError, match="cant load"):
        load_reference_file(p, columns={"x": 0, "dec": 1, "mag": 2})


def test_wcs_roundtrip(tmp_path):
    r = match_files(SOFI_J2, HAWKI, pixscale=0.368)
    w = load_wcs(save_wcs(tmp_path / "f.wcs", r.wcs))
    assert list(w.wcs.ctype) == ["X-SIP", "Y-SIP"] and w.sip.a.shape == (4, 4)
    x, y = np.asarray(r.pairs["x"]), np.asarray(r.pairs["y"])
    np.testing.assert_allclose(w.all_pix2world(x, y, 1), r.wcs.all_pix2world(x, y, 1), atol=1e-9)
    linear = match(*synthetic_pair(n=300)[:2])
    w = load_wcs(save_wcs(tmp_path / "l.wcs", linear.wcs))
    assert list(w.wcs.ctype) == ["X", "Y"] and w.sip is None


def test_cli(tmp_path):
    out = tmp_path / "out.wcs"
    pairs = tmp_path / "out.pairs"
    rc = main(["pix", str(SOFI_J2), str(HAWKI), "--pixscale", "0.368", "-o", str(out), "--pairs", str(pairs), "-q"])
    assert rc == 0
    w = load_wcs(out)
    assert np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) == pytest.approx(0.37, abs=0.01)
    lines = pairs.read_text().splitlines()
    assert lines[0].startswith("#") and len(lines) > 300


def test_cli_failure(tmp_path):
    assert main(["pix", str(SOFI_J2), str(HAWKI), "--pixscale", "1", "-o", str(tmp_path / "x.wcs"), "-q"]) == 1


# ------------------------------------------------------------------ automatic pixel scale


@pytest.mark.parametrize("scale", [0.07, 1.0, 15.0])
def test_auto_pixscale_synthetic(scale):
    ref, field, truth = synthetic_pair(n=300, scale=scale, angle_deg=-71, noise=0.02)
    r = match(ref, field, pixscale=None)
    assert r.scale == pytest.approx(scale, rel=0.01)
    assert r.n > 0.95 * 300
    tx, ty = truth(ref[0], ref[1])
    x, y = r.wcs.all_world2pix(ref[0], ref[1], 1)
    assert np.max(np.hypot(x - tx, y - ty)) < 0.1


@pytest.mark.parametrize("seed", range(2))
def test_auto_pixscale_few_stars(seed):
    ref, field, _ = synthetic_pair(n=15, scale=[0.3, 2.5][seed % 2], seed=seed, angle_deg=40 * seed, noise=0.05)
    r = match(ref, field, pixscale=None)
    assert r.n >= 12


def test_auto_pixscale_mirrored():
    ref, field, _ = synthetic_pair(n=300, scale=0.4, angle_deg=25)
    field = (field[0], -field[1], field[2])
    r = match(ref, field, pixscale=None)
    assert r.flipped and r.scale == pytest.approx(0.4, rel=1e-3)


def test_auto_pixscale_real():
    r = match_files(SOFI_J2, HAWKI, pixscale=None)
    assert r.scale == pytest.approx(0.37, abs=0.005) and r.n > 400
    r2 = match_files(SOFI_J2, HAWKI, pixscale=(0.3, 0.45))
    np.testing.assert_array_equal(np.sort(r.field_idx), np.sort(r2.field_idx))


def test_auto_pixscale_out_of_range_fails():
    ref, field, _ = synthetic_pair(n=300, scale=2.5)
    with pytest.raises(MatchError, match="scale 0.2-0.5"):
        match(ref, field, pixscale=(0.2, 0.5))


def test_invalid_parameters():
    ref, field, _ = synthetic_pair(n=100)
    with pytest.raises(ValueError):
        match(ref, field, pixscale=(0, 1))


@pytest.mark.parametrize("n", [20, 300])
def test_auto_pixscale_unrelated_fails(n):
    ref, _, _ = synthetic_pair(n=n, seed=1)
    _, field, _ = synthetic_pair(n=n, seed=2)
    with pytest.raises(MatchError):
        match(ref, field, pixscale=None)


def test_cli_pixscale_argument():
    import argparse

    from starmatch.cli import _pixscale

    assert _pixscale("0.368") == 0.368
    assert _pixscale("auto") is None
    assert _pixscale("0.2:0.5") == (0.2, 0.5)
    for bad in ("0", "x", "0.5:0.2", "-1:2"):
        with pytest.raises(argparse.ArgumentTypeError):
            _pixscale(bad)
