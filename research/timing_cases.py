"""Timing of realistic cases with Gaia-like catalogues and simulated images.

The sandbox has no access to VizieR, so the catalogues are synthetic: uniform (Poisson) positions,
luminosity function N(<G) ~ 10^(0.35 G) (measured slope, exp_a), densities typical for Gaia G < 19
(high latitude ~1 star/arcmin^2, low latitude ~12). The download time of a real cone is not included.

Image simulation: Gaia stars of the field -> pixels (random rotation, given pixel scale), depth cut,
non-Gaussian colour terms (K or other band vs G), 10% of stars lost, pointing error of the telescope.

Cases:
  A. zb08-like (0.6"/px, 20' field), coordinates known to ~2', rotation unknown: first solution
     (Gaia download + match), the same field again (catalogue cached), another telescope with unknown
     pixel scale.
  B. HAWK-I-like (0.106"/px, 7.5' field) blind: cost of testing one sky tile (0.5 deg Gaia tile) that
     contains the field and one that does not -> all-sky estimate.
"""

import time

import numpy as np
from astropy.table import Table

from starmatch.core import MatchError, match_sky
from starmatch.core import radec2tan, tan2radec

RNG = np.random.default_rng(7)
FIELDS = {"high latitude": (60.0, -40.0, 1.0), "low latitude": (120.0, -40.0, 12.0)}  # ra, dec, stars/arcmin^2


def query_gaia(ra, dec, radius_arcmin, mag_limit=19, density=1.0):
    """Synthetic Gaia cone (see module docstring); same field -> same stars (seeded by position)."""
    rng = np.random.default_rng(int(ra * 1000 + dec * 7))
    n = rng.poisson(density * np.pi * radius_arcmin**2)
    r = radius_arcmin * 60 * np.sqrt(rng.random(n))
    phi = rng.uniform(0, 2 * np.pi, n)
    ra_s, dec_s = tan2radec(r * np.cos(phi), r * np.sin(phi), ra, dec)
    g = mag_limit + np.log10(rng.random(n)) / 0.35
    return Table({"ra": ra_s, "dec": dec_s, "mag": g})


def simulate(gaia, ra, dec, pixscale, size_arcmin, g_limit):
    """Pixel star list of an image centred on (ra, dec)."""
    xi, eta = radec2tan(gaia["ra"], gaia["dec"], ra, dec)
    xi = -xi  # normal sky parity of an image (east to the left), so flip=False is right
    half = size_arcmin * 30
    m = (np.abs(xi) < half) & (np.abs(eta) < half) & (np.asarray(gaia["mag"]) < g_limit) & (RNG.random(len(xi)) > 0.1)
    a = RNG.uniform(0, 2 * np.pi)
    x = (np.cos(a) * xi[m] - np.sin(a) * eta[m]) / pixscale + 1000
    y = (np.sin(a) * xi[m] + np.cos(a) * eta[m]) / pixscale + 1000
    x, y = x + RNG.normal(0, 0.1, len(x)), y + RNG.normal(0, 0.1, len(x))
    n = len(x)
    mag = np.asarray(gaia["mag"])[m] + RNG.normal(0, 0.15, n) + (RNG.random(n) < 0.25) * RNG.normal(0, 1.0, n)
    return Table({"x": x, "y": y, "mag": mag})


def timed(f, *a, **k):
    t0 = time.perf_counter()
    try:
        r = f(*a, **k)
    except MatchError:
        r = None
    return r, time.perf_counter() - t0


def case_a(name, ra, dec, density):
    print(f"\n--- A. zb08-like, {name}")
    point_ra, point_dec = ra + 2 / 60 / np.cos(np.radians(dec)), dec - 1 / 60  # pointing error ~2'
    gaia = query_gaia(ra, dec, 18, 19, density)  # the sky around the field
    xi, eta = radec2tan(gaia["ra"], gaia["dec"], point_ra, point_dec)
    cone = np.hypot(xi, eta) < 16 * 60  # what is downloaded: 16' cone around the pointing
    gaia_cone = gaia[cone]
    print(f"  Gaia cone 16' around the pointing (2' off): {cone.sum()} stars")
    img = simulate(gaia, ra, dec, 0.6, 20, 19)
    print(f"  image: {len(img)} stars")
    for label, kw in [
        ("known pixscale, rotation unknown", {"pixscale": 0.6}),
        ("same, repeated (catalogue cached)", {"pixscale": 0.6}),
        ("other telescope, pixscale 0.3-1.5", {"pixscale": (0.3, 1.5)}),
        ("pixscale fully unknown (0.05-10)", {"pixscale": None}),
    ]:
        r, t = timed(match_sky, img, gaia_cone, **kw)
        print(f"  {label:36s}: {t * 1000:6.0f} ms  " + (f'{r.n} pairs, rms {r.rms:.3f}"' if r else "FAILED"))


def case_b(name, ra, dec, density):
    print(f"\n--- B. HAWK-I-like blind, {name}")
    gaia = query_gaia(ra, dec, 21, 19, density)  # covers a 0.5 deg tile
    xi, eta = radec2tan(gaia["ra"], gaia["dec"], ra, dec)
    tile = np.nonzero((np.abs(xi) < 900) & (np.abs(eta) < 900))[0]  # 0.5 x 0.5 deg
    tile_cat = gaia[tile]
    off = RNG.uniform(-600, 600, 2) / 3600  # field somewhere inside the tile
    img = simulate(gaia, ra + off[0] / np.cos(np.radians(dec)), dec + off[1], 0.106, 7.5, 20)
    print(f"  tile {len(tile)} Gaia stars, image {len(img)} stars")
    # the other field's tile as an unrelated one
    g2 = query_gaia(ra + 1, dec, 21, 19, density)  # unrelated tile, same density
    xi2, eta2 = radec2tan(g2["ra"], g2["dec"], ra + 1, dec)
    t2 = np.nonzero((np.abs(xi2) < 900) & (np.abs(eta2) < 900))[0]
    wrong = g2[t2]
    for label, cat in (("right tile", tile_cat), ("wrong tile", wrong)):
        r, t = timed(match_sky, img, cat, pixscale=0.106)
        print(f"  {label}: {t * 1000:6.0f} ms  " + (f"{r.n} pairs" if r else "no match"))


if __name__ == "__main__":
    for name, f in FIELDS.items():
        case_a(name, *f)
    for name, f in FIELDS.items():
        case_b(name, *f)
