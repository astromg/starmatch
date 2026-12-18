from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from starmatch import MatchError, load_field_file, load_reference_file, load_wcs, save_wcs
from starmatch.cli import main
from starmatch.core import at_epoch, match_sky, radec2tan, tan2radec

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
FS001 = DATA / "FS001_121011_1_J.ap"
FS001_GAIA = DATA / "FS001_gaia.txt"


def synthetic_sky(
    n_cat=400,
    ra0=150.0,
    dec0=-30.0,
    radius_arcsec=400,
    pixscale=0.3,
    pa=35.0,
    flip=False,
    size=1024,
    noise_px=0.05,
    colour=0.3,
    epoch=None,
    seed=0,
    dist=0.0,
    radial=0.0,
):
    """Random sky catalogue and an image of part of it with a known pixel -> sky relation.

    Returns (catalog, field (x, y, mag), truth(x, y) -> (ra, dec)).
    """
    rng = np.random.default_rng(seed)
    r = radius_arcsec * np.sqrt(rng.uniform(0, 1, n_cat))
    phi = rng.uniform(0, 2 * np.pi, n_cat)
    xi, eta = r * np.cos(phi), r * np.sin(phi)
    ra, dec = tan2radec(xi, eta, ra0, dec0)
    mag = 12 + np.log10(1 + rng.uniform(0, 1, n_cat) * (10**2.4 - 1)) / 0.3
    pmra, pmdec = rng.normal(0, 20, n_cat), rng.normal(0, 20, n_cat)
    cat = Table({"ra": ra, "dec": dec, "mag": mag, "pmra": pmra, "pmdec": pmdec}, meta={"epoch": 2016.0})
    obs = cat if epoch is None else at_epoch(cat, epoch)

    a = np.radians(pa)
    s = -1.0 if flip else 1.0
    c = size / 2

    def sky_to_pix(ra_, dec_):
        x_, e_ = radec2tan(ra_, dec_, ra0, dec0)
        # usual orientation: +y at PA, +x at PA - 90 (east counter-clockwise from north)
        u = (-x_ * np.cos(a) + e_ * np.sin(a)) * s / pixscale
        v = (x_ * np.sin(a) + e_ * np.cos(a)) / pixscale
        u = u + dist * (u / c) ** 2
        f = 1 + radial * (u * u + v * v) / c**2  # barrel / pincushion (3rd order)
        return u * f + c, v * f + c

    def truth(x, y):
        # numerical inverse of sky_to_pix (Newton on the small distortion)
        u, v = np.asarray(x, float) - c, np.asarray(y, float) - c
        u0, v0 = u.copy(), v.copy()
        for _ in range(50):
            f = 1 + radial * (u * u + v * v) / c**2
            u, v = u0 / f, v0 / f
        uu = u.copy()
        for _ in range(20):
            uu = u - dist * (uu / c) ** 2
        u = uu * s * pixscale
        v = v * pixscale
        x_ = -u * np.cos(a) + v * np.sin(a)
        e_ = u * np.sin(a) + v * np.cos(a)
        return tan2radec(x_, e_, ra0, dec0)

    x, y = sky_to_pix(obs["ra"], obs["dec"])
    inside = (x > 1) & (x < size) & (y > 1) & (y < size)
    fm = np.asarray(obs["mag"])[inside] + 1.2 + rng.normal(0, colour, inside.sum())
    field = Table({"x": x[inside] + rng.normal(0, noise_px, inside.sum()),
                   "y": y[inside] + rng.normal(0, noise_px, inside.sum()), "mag": fm})
    return cat, field, truth


def _err_arcsec(r, truth, field):
    ra, dec = r.wcs.all_pix2world(field["x"], field["y"], 1)
    tra, tdec = truth(field["x"], field["y"])
    return np.max(np.hypot((ra - tra) * np.cos(np.radians(tdec)), dec - tdec)) * 3600


@pytest.mark.parametrize("pa,flip", [(35, False), (270, False), (123, True)])
def test_synthetic_orientation(pa, flip):
    cat, field, truth = synthetic_sky(pa=pa, flip=flip)
    r = match_sky(field, cat, pixscale=0.3)
    assert r.flipped == flip
    assert (r.rotation - pa + 180) % 360 - 180 == pytest.approx(0, abs=0.05)
    assert r.scale == pytest.approx(0.3, rel=1e-3)
    assert _err_arcsec(r, truth, field) < 0.05


def test_proper_motion_epoch():
    cat, field, truth = synthetic_sky(epoch=2005.0, seed=2)
    r_good = match_sky(field, cat, pixscale=0.3, epoch=2005.0)
    assert r_good.rms < 0.05
    r_bad = match_sky(field, cat, pixscale=0.3)  # no correction: 11 yr x 20 mas/yr scatter
    assert r_bad.rms > 3 * r_good.rms


@pytest.mark.parametrize("seed", range(2))
def test_few_stars_linear(seed):
    # ~20 catalogue stars in the image: the lower limit for reliable matching
    cat, field, truth = synthetic_sky(n_cat=120, seed=200 + seed, colour=0.5)
    assert len(field) < 30
    r = match_sky(field, cat, pixscale=0.3)
    assert r.order == 1 and r.n >= 10
    assert _err_arcsec(r, truth, field) < 0.1


def test_wrong_pixscale_fails():
    cat, field, _ = synthetic_sky()
    with pytest.raises(MatchError):
        match_sky(field, cat, pixscale=0.4)


def test_unrelated_catalog_fails():
    cat, _, _ = synthetic_sky(seed=1)
    _, field, _ = synthetic_sky(seed=2)
    with pytest.raises(MatchError):
        match_sky(field, cat, pixscale=0.3)


def test_wcs_sip_order2():
    cat, field, truth = synthetic_sky(n_cat=1500, dist=2.0, pa=77, seed=5)
    r = match_sky(field, cat, pixscale=0.3)
    assert r.order == 2 and _err_arcsec(r, truth, field) < 0.05
    assert list(r.wcs.wcs.ctype) == ["RA---TAN-SIP", "DEC--TAN-SIP"] and r.wcs.sip.a.shape == (3, 3)
    x, y = np.asarray(field["x"]), np.asarray(field["y"])
    ra, dec = r.wcs.all_pix2world(x, y, 1)
    xw, yw = r.wcs.all_world2pix(ra, dec, 1)  # inverse: iterative, no AP/BP
    assert np.max(np.hypot(xw - x, yw - y)) < 1e-4


def test_wcs_sip_order3_and_file(tmp_path):
    cat, field, truth = synthetic_sky(n_cat=3000, radial=1e-3, dist=1.0, pa=200, seed=8, noise_px=0.03)
    r = match_sky(field, cat, pixscale=0.3)
    assert r.order == 3 and r.wcs.sip.a.shape == (4, 4)  # radial distortion is 3rd order
    assert _err_arcsec(r, truth, field) < 0.05
    x, y = np.asarray(field["x"]), np.asarray(field["y"])
    w = load_wcs(save_wcs(tmp_path / "f.wcs", r.wcs))  # text FITS header keeps SIP
    ra, dec = r.wcs.all_pix2world(x, y, 1)
    ra2, dec2 = w.all_pix2world(x, y, 1)
    assert np.max(np.hypot((ra2 - ra) * np.cos(np.radians(dec)), dec2 - dec)) * 3600 < 1e-6


def test_crval_is_field_centre():
    cat, field, truth = synthetic_sky(seed=4)
    r = match_sky(field, cat, pixscale=0.3)
    np.testing.assert_allclose(r.wcs.wcs.crpix, [(field["x"].min() + field["x"].max()) / 2,
                                                 (field["y"].min() + field["y"].max()) / 2])
    ra, dec = truth(*r.wcs.wcs.crpix)
    assert np.hypot((r.wcs.wcs.crval[0] - ra) * np.cos(np.radians(dec)), r.wcs.wcs.crval[1] - dec) * 3600 < 0.02


def test_projection_roundtrip():
    ra0, dec0 = 359.9, 89.0
    ra = np.array([359.95, 0.05, 10.0])
    dec = np.array([89.1, 88.9, 88.5])
    xi, eta = radec2tan(ra, dec, ra0, dec0)
    ra2, dec2 = tan2radec(xi, eta, ra0, dec0)
    np.testing.assert_allclose(np.cos(np.radians(ra2 - ra)), 1, atol=1e-14)
    np.testing.assert_allclose(dec2, dec, atol=1e-10)


def test_epoch_formats():
    cat = Table({"ra": [10.0], "dec": [-20.0], "mag": [12.0]})
    year = [at_epoch(cat, t).meta["epoch"] for t in (2012.5, "2012.78", "2016-01-01", "2012-10-12T01:46:40")]
    assert year[:3] == [2012.5, 2012.78, 2016.0] and year[3] == pytest.approx(2012.78, abs=0.005)


# ------------------------------------------------------------------ real data


def test_fs001_gaia():
    r = match_sky(load_field_file(FS001), load_reference_file(FS001_GAIA), pixscale=0.288, epoch="2012-10-12T01:46:40")
    assert r.n >= 15
    assert r.rms < 0.1  # arcsec
    assert r.scale == pytest.approx(0.288, rel=0.01)
    assert "id_cat" not in r.pairs.colnames and len(set(r.field_idx)) == r.n
    assert np.sqrt(np.mean(r.pairs["dxi"] ** 2 + r.pairs["deta"] ** 2)) == pytest.approx(r.rms, rel=1e-6)
    auto = match_sky(load_field_file(FS001), load_reference_file(FS001_GAIA), epoch=2012.78)  # scale searched
    assert auto.scale == pytest.approx(0.288, rel=0.01) and auto.n == r.n


def test_cli(tmp_path):
    rc = main(["sky", str(FS001), str(FS001_GAIA), "--pixscale", "0.288", "--epoch", "2012-10-12",
               "-o", str(tmp_path / "cli.wcs"), "--pairs", str(tmp_path / "cli.pairs"), "-q"])  # fmt: skip
    assert rc == 0
    assert "CTYPE1  = 'RA---TAN'" in (tmp_path / "cli.wcs").read_text()
    w = load_wcs(tmp_path / "cli.wcs")
    assert np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600 == pytest.approx(0.288, rel=0.01)
    assert len((tmp_path / "cli.pairs").read_text().splitlines()) > 15


# ------------------------------------------------------------------ very few stars


@pytest.mark.parametrize("seed", range(3))
def test_very_few_stars(seed):
    # ~12 catalogue stars in the image
    cat, field, truth = synthetic_sky(n_cat=60, seed=300 + seed, colour=0.5)
    assert len(field) <= 16
    r = match_sky(field, cat, pixscale=0.3)
    assert _err_arcsec(r, truth, field) < 0.3


@pytest.mark.parametrize("n_cat", [30, 60])
def test_unrelated_few_stars_fail(n_cat):
    for s in range(10):
        cat, _, _ = synthetic_sky(n_cat=n_cat, seed=s)
        _, field, _ = synthetic_sky(n_cat=n_cat, seed=3000 + s, pa=s * 7)
        if len(field) < 3:
            continue
        with pytest.raises(MatchError):
            match_sky(field, cat, pixscale=0.3)


# ------------------------------------------------------------------ automatic pixel scale


@pytest.mark.parametrize("pixscale,pa,flip", [(0.06, 200.0, False), (1.8, 123.0, True)])
def test_sky_auto_pixscale(pixscale, pa, flip):
    cat, field, truth = synthetic_sky(
        n_cat=1500, pixscale=pixscale, pa=pa, flip=flip, radius_arcsec=400 * pixscale / 0.3
    )
    r = match_sky(field, cat)
    assert r.scale == pytest.approx(pixscale, rel=1e-3)
    assert r.flipped == flip
    assert _err_arcsec(r, truth, field) < 0.05 * pixscale / 0.3


def test_sky_auto_pixscale_few_stars():
    cat, field, truth = synthetic_sky(n_cat=120, seed=200, colour=0.5)
    r = match_sky(field, cat)
    assert r.scale == pytest.approx(0.3, rel=1e-3)
    assert _err_arcsec(r, truth, field) < 0.1


def test_sky_auto_unrelated_fails():
    cat, _, _ = synthetic_sky(seed=1)
    _, field, _ = synthetic_sky(seed=2)
    with pytest.raises(MatchError):
        match_sky(field, cat)
