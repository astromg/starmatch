"""engine_back.py (the previous engine, no longer used by core.py) and its polynomials."""

from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from starmatch import load_field_file, load_reference_file
from starmatch.engine_back import (
    MatchError,
    Params,
    coo_trans,
    fit_poly,
    n_terms,
    nearest_neighbour,
    poly_exponents,
    pyramid,
    run,
    substitute,
    triangles,
)

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
SOFI_J1 = DATA / "CEP02_081212_1_J.ap"
SOFI_J2 = DATA / "CEP02_081215_1_J.ap"
HAWKI = DATA / "CEP02_151230_K_CHIP3.out"


def run_engine(ref, field, **params):
    """The engine with non-default settings (``Params``); ref, field: tables or (x, y, mag) arrays."""
    ref, field = (t if isinstance(t, Table) else Table(list(t), names=("x", "y", "mag")) for t in (ref, field))
    return run(ref, field, Params(**params))


def synthetic_pair(n=1500, size=1000.0, angle_deg=12.0, scale=1.0, shift=(35.0, -20.0), seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, size, n), rng.uniform(0, size, n)
    m = 12 + np.log10(1 + rng.uniform(0, 1, n) * (10**2.7 - 1)) / 0.3
    a = np.deg2rad(angle_deg)
    fx = (np.cos(a) * x - np.sin(a) * y) / scale + shift[0] + rng.normal(0, noise, n)
    fy = (np.sin(a) * x + np.cos(a) * y) / scale + shift[1] + rng.normal(0, noise, n)
    return (x, y, m), (fx, fy, m + 0.3)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_fit_poly_orders(order):
    rng = np.random.default_rng(order)
    x, y = rng.uniform(0, 4000, 300), rng.uniform(0, 4000, 300)
    exps = poly_exponents(max(order, 2))
    c = np.array([rng.normal() * 100 / 2000.0 ** sum(e) if sum(e) <= order else 0 for e in exps])
    t = coo_trans(x, y, c, c)[0]
    f = fit_poly(x, y, t, order)
    assert len(f) == n_terms(max(order, 2))
    np.testing.assert_allclose(coo_trans(x, y, f, f)[0], t, atol=1e-8)


def test_substitute():
    c = np.random.default_rng(0).normal(size=15)
    q = substitute(c, 3.0, -2.0, 0.5)
    assert coo_trans(1.0, 4.0, q, q)[0] == pytest.approx(coo_trans(3.5, 0.0, c, c)[0], rel=1e-12)


def test_order_settings():
    ref, field = synthetic_pair(n=800, angle_deg=20, seed=3, noise=0.03)
    fx, fy, fm = field
    c = np.array([fx.mean(), fy.mean()])
    r2 = ((fx - c[0]) ** 2 + (fy - c[1]) ** 2) / 1000**2
    field = (c[0] + (fx - c[0]) * (1 + 2e-3 * r2), c[1] + (fy - c[1]) * (1 + 2e-3 * r2), fm)
    assert run_engine(ref, field).order == 3
    assert run_engine(ref, field, max_order=2).order <= 2
    assert run_engine(ref, field, order=4).transform.order == 4


@pytest.mark.parametrize("seed", range(3))
def test_nearest_neighbour_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    n, m, r = rng.integers(1, 2000), rng.integers(1, 1000), rng.uniform(0.3, 5)
    px, py = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    qx, qy = rng.uniform(-8, 108, m), rng.uniform(-8, 108, m)
    i, _ = nearest_neighbour(qx, qy, px, py, r)
    d = np.hypot(qx[:, None] - px[None], qy[:, None] - py[None])
    expected = np.where(d.min(1) <= r, d.argmin(1), -1)
    np.testing.assert_array_equal(i, expected)


def test_triangles_invariants():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 100, 8), rng.uniform(0, 100, 8)
    v1, l1, r1, s1 = triangles(x, y)
    a = np.radians(33)
    x2, y2 = 2 * (np.cos(a) * x - np.sin(a) * y) + 5, 2 * (np.sin(a) * x + np.cos(a) * y) - 7
    v2, l2, r2, s2 = triangles(x2, y2)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_allclose(l2, 2 * l1)
    np.testing.assert_allclose(r2, r1)
    np.testing.assert_array_equal(s2, s1)
    _, _, _, s3 = triangles(x, -y)
    np.testing.assert_array_equal(s3, -s1)


def test_triangles_only_same_as_features():
    ref, fld = load_reference_file(SOFI_J2), load_field_file(HAWKI)
    a = run_engine(ref, fld, pixscale=0.368, method="features")
    b = run_engine(ref, fld, pixscale=0.368, method="triangles")
    np.testing.assert_array_equal(np.sort(a.ref_idx), np.sort(b.ref_idx))
    np.testing.assert_allclose(a.transform.rf_x, b.transform.rf_x)


def test_pyramid_levels():
    ref, fld = load_reference_file(SOFI_J1), load_field_file(SOFI_J2)
    levels = pyramid(ref, fld, Params())
    assert levels == sorted(set(levels)) and len(levels) == 4
    assert 5 < levels[0] < 20
    assert pyramid(ref, fld, Params(nb_use=400)) == [400, 800, 1600]


def test_tiles_small_field():
    ref, fld = load_reference_file(SOFI_J1), load_field_file(SOFI_J2)
    x, y = np.asarray(fld["x"]), np.asarray(fld["y"])
    small = fld[(x >= 561) & (x < 741) & (y >= 391) & (y < 571)]
    with pytest.raises(MatchError):
        run_engine(ref, small, tiles=False)
    assert run_engine(ref, small).n > 20
