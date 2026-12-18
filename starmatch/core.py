"""User-facing matching (algorithm: :mod:`.engine`): two pixel star lists (:func:`match`) and a pixel star list
against a sky catalogue (:func:`match_sky`). The result is an astropy WCS with SIP distortion (docs/MODEL.md):
field pixels -> reference pixels (``CTYPE 'X', 'Y'`` or ``'X-SIP', 'Y-SIP'``) or -> RA, Dec (``RA---TAN(-SIP)``).

Pixels follow the FITS/daophot convention (centre of the first pixel = 1): ``wcs.all_pix2world(x, y, 1)``.

Authors: Marek Gorski, Dominika Switlik
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS, Sip

from .engine import StarMatch, fit_field_to_reference

# claude: column names met in practice (first found wins): daophot, photutils, SExtractor, Gaia (VizieR, archive)
COLUMNS = {"id": ["id", "ID", "NUMBER", "Source", "source_id"],
           "x": ["x", "xcentroid", "xcenter", "x_fit", "X_IMAGE"],
           "y": ["y", "ycentroid", "ycenter", "y_fit", "Y_IMAGE"],
           "mag": ["mag", "MAG_AUTO", "Gmag", "phot_g_mean_mag"],
           "ra": ["ra", "RA_ICRS", "RAJ2000", "ALPHA_J2000"],
           "dec": ["dec", "DE_ICRS", "DEJ2000", "DELTA_J2000"],
           "pmra": ["pmra", "pmRA"],
           "pmdec": ["pmdec", "pmDE"]}

DEFAULT_SCALE_RANGE = (0.05, 20.0)  # reference px per field px searched when pixscale is not given
DEFAULT_SKY_SCALE_RANGE = (0.05, 10.0)  # arcsec/px searched when pixscale is not given
GAIA_EPOCH = 2016.0  # Gaia DR3; assumed when the catalogue has no epoch
MAS_PER_DEG = 3.6e6

log = logging.getLogger(__name__)


class MatchError(RuntimeError):
    """No match found."""


@dataclass
class MatchResult:
    """Result of :func:`match` and :func:`match_sky`. ``field_idx[k]``, ``reference_idx[k]``: rows of the k-th pair in
    the input tables; ``pairs``: one row per pair with residuals."""

    wcs: WCS  # field px -> reference px or RA, Dec: wcs.all_pix2world(x, y, 1), back: wcs.all_world2pix(X, Y, 1)
    field_idx: np.ndarray
    reference_idx: np.ndarray
    rms: float  # residual rms [reference px] or [arcsec]
    order: int  # polynomial order (1: linear, no SIP)
    scale: float  # reference px per field px, or arcsec/px
    rotation: float  # deg: field -> reference rotation, or position angle of the +y pixel axis (east of north)
    flipped: bool  # mirror image (sky: east to the right when north is up)
    pairs: Table = field(repr=False)
    engine: StarMatch = field(repr=False)  # inspection: engine.model, engine.loo, ...
    catalog: Table | None = field(default=None, repr=False)  # match_sky: the catalogue at the epoch

    @property
    def n(self) -> int:
        return len(self.field_idx)

    def __repr__(self):
        sky = self.catalog is not None
        unit, s = ('"', '"/px') if sky else (" px", "")
        return (f"MatchResult(n={self.n} stars, rms={self.rms:.3f}{unit}, scale={self.scale:.5f}{s}, "
                f"{'PA' if sky else 'rotation'}={self.rotation:.2f} deg{', flipped' if self.flipped else ''}, "
                f"order={self.order})")


def _stars(t, x, y, mag):
    """Finite x, y, mag as a new table for the engine (it sorts in place); ``row``: row in ``t``."""
    x, y, mag = (np.asarray(t[c], float) for c in (x, y, mag))
    ok = np.nonzero(np.isfinite(x) & np.isfinite(y) & np.isfinite(mag))[0]
    return Table({"x": x[ok], "y": y[ok], "mag": mag[ok], "row": ok})


def _run(sm):
    """Run the engine; MatchError if no match. Pairs as rows of the input tables."""
    try:
        w = sm.run()
    except ValueError as e:  # too few stars
        raise MatchError(str(e)) from e
    if w is None:
        scales = f"{sm.pixscale:g}" if sm.pixscale else f"{sm.scale_range[0]:g}-{sm.scale_range[1]:g}"
        raise MatchError(f"no match found (scale {scales})")
    return np.asarray(sm.field["row"])[sm.field_idx], np.asarray(sm.reference["row"])[sm.reference_idx]


def _scale_range(pixscale, default):
    lo, hi = default if pixscale is None else sorted(map(float, pixscale))
    if not 0 < lo <= hi:
        raise ValueError("pixscale range must be positive: (lo, hi)")
    return lo, hi


# ------------------------------------------------------------------------- pixels


def match(ref, field, pixscale=1.0) -> MatchResult:
    """Match a field star list to a reference star list (both in pixels).

    ``ref``, ``field``: tables with columns x, y, mag (or ``(x, y, mag)`` arrays). ``pixscale``: reference pixels per
    field pixel (e.g. HAWKI/SOFI = 0.368), known to ~5%; ``None``: searched in 0.05-20; ``(lo, hi)``: searched in this
    range. :class:`MatchError` if no match was found.
    """
    ref, fld = (t if isinstance(t, Table) else Table(list(t), names=("x", "y", "mag")) for t in (ref, field))
    for name, t in (("reference", ref), ("field", fld)):
        if not {"x", "y", "mag"} <= set(t.colnames):
            raise ValueError(f"{name}: needs columns x, y, mag (has: {', '.join(t.colnames)})")
    sm = StarMatch(_stars(fld, "x", "y", "mag"), _stars(ref, "x", "y", "mag"))
    if pixscale is None or isinstance(pixscale, (tuple, list)):
        sm.scale_range = _scale_range(pixscale, DEFAULT_SCALE_RANGE)
    else:
        sm.pixscale = float(pixscale)
    j, i = _run(sm)  # field rows, reference rows

    r, f = ref[i], fld[j]
    x, y = sm.wcs.all_pix2world(np.asarray(f["x"], float), np.asarray(f["y"], float), 1)
    cols = {"id_ref": r["id"] if "id" in r.colnames else None, "x_ref": r["x"], "y_ref": r["y"], "mag_ref": r["mag"],
            "id": f["id"] if "id" in f.colnames else None, "x": f["x"], "y": f["y"], "mag": f["mag"],
            "dx": x - r["x"], "dy": y - r["y"]}  # fmt: skip
    pairs = Table({k: v for k, v in cols.items() if v is not None})
    for k in pairs.colnames:
        pairs[k].format = None if k.startswith("id") else ".4f" if "mag" in k else ".3f"

    (a, b), (c, d) = sm.cd
    det = a * d - b * c
    rotation = np.degrees(np.arctan2(c, a) if det < 0 else np.arctan2(c - b, a + d))  # mirrored: the x axis
    rms = float(np.sqrt(np.mean(np.asarray(pairs["dx"]) ** 2 + np.asarray(pairs["dy"]) ** 2)))
    result = MatchResult(sm.wcs, j, i, rms, sm.fit_order, float(np.sqrt(abs(det))), float(rotation), bool(det < 0),
                         pairs, sm)
    log.debug("%s", result)
    return result


# ------------------------------------------------------------------------- sky: tangent plane


def radec2tan(ra, dec, ra0, dec0):
    """Gnomonic (TAN) projection: ``xi`` (east), ``eta`` (north) [arcsec], plane tangent at (ra0, dec0)."""  # claude
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    r  = np.stack([np.cos(d)*np.cos(a),  np.cos(d)*np.sin(a),  np.sin(d)], axis=-1)
    r0 = np.array([np.cos(d0)*np.cos(a0), np.cos(d0)*np.sin(a0), np.sin(d0)])  # claude: tangent point (unit vector)
    e  = np.array([-np.sin(a0), np.cos(a0), 0.0])  # claude: east unit vector at r0
    n  = np.array([-np.sin(d0)*np.cos(a0), -np.sin(d0)*np.sin(a0), np.cos(d0)])  # claude: north unit vector at r0
    cosc = r @ r0  # claude: cos of the distance from r0; ray from the sphere centre onto the tangent plane
    xi, eta = (r @ e) / cosc, (r @ n) / cosc
    return np.degrees(xi)*3600, np.degrees(eta)*3600


def tan2radec(xi, eta, ra0, dec0):
    """Inverse gnomonic projection: ``xi, eta`` [arcsec] -> ``ra, dec`` [deg]."""
    x, y = (np.radians(np.asarray(v, float) / 3600)[..., None] for v in (xi, eta))
    a0, d0 = np.radians(ra0), np.radians(dec0)
    r0 = np.array([np.cos(d0)*np.cos(a0), np.cos(d0)*np.sin(a0), np.sin(d0)])  # tangent point
    e  = np.array([-np.sin(a0), np.cos(a0), 0.0])  # east
    n  = np.array([-np.sin(d0)*np.cos(a0), -np.sin(d0)*np.sin(a0), np.cos(d0)])  # north
    r = r0 + x * e + y * n  # point on the tangent plane
    r /= np.linalg.norm(r, axis=-1, keepdims=True)  # back onto the sphere
    ra = np.degrees(np.arctan2(r[..., 1], r[..., 0])) % 360
    dec = np.degrees(np.arctan2(r[..., 2], np.hypot(r[..., 0], r[..., 1])))  # arctan2: exact near the poles
    return ra, dec


# ------------------------------------------------------------------------- sky: epoch


# mg ok, nie modyfikowac claudem
def at_epoch(catalog: Table, epoch, columns=None) -> Table:
    """Copy moved with proper motions [mas/yr] to ``epoch`` (year or ISO date); stars without pm stay."""  # claude

    c = columns or {"ra": "ra", "dec": "dec", "pmra": "pmra", "pmdec": "pmdec"}

    try:
        epoch = float(epoch)  # 2012.78, "2012.78"
    except (TypeError, ValueError):
        epoch = Time(epoch).decimalyear  # "2012-10-12T01:46:40"
    out = catalog.copy()
    out.meta["epoch"] = epoch

    if c["pmra"] not in catalog.colnames or c["pmdec"] not in catalog.colnames:
        log.warning(f"no proper motion columns: positions not moved to epoch {epoch:.2f}")  # claude
        return out

    pmra, pmdec = (np.asarray(catalog[c[k]], float) for k in ("pmra", "pmdec"))
    if not np.isfinite(pmra).any():
        log.warning(f"no finite proper motions: positions not moved to epoch {epoch:.2f}")  # claude
        return out

    catalog_epoch = catalog.meta.get("epoch")
    if catalog_epoch is None:
        catalog_epoch = GAIA_EPOCH
        log.warning(f"catalogue epoch unknown, {GAIA_EPOCH} (Gaia DR3) assumed")  # claude: f-string

    dt = epoch - catalog_epoch
    ra, dec = np.asarray(catalog[c["ra"]], float), np.asarray(catalog[c["dec"]], float)
    out[c["dec"]] = dec + np.nan_to_num(pmdec) * dt / MAS_PER_DEG
    out[c["ra"]] = (ra + np.nan_to_num(pmra) * dt / MAS_PER_DEG / np.cos(np.radians(dec))) % 360
    out[c["ra"]].unit = out[c["dec"]].unit = "deg"
    return out


# ------------------------------------------------------------------------- sky: matching


def match_sky(field, reference, *, columns = COLUMNS, pixscale=None, epoch=None) -> MatchResult:  # claude: no tol

    if not isinstance(field, Table):
        raise TypeError("field must be an astropy Table")
    # claude: skrocony zapis petli przypisania translatora nazw kolumn
    ft = {k: next((c for c in columns[k] if c in field.colnames), None) for k in ("id", "x", "y", "mag")}
    if None in (ft["x"], ft["y"], ft["mag"]):
        raise ValueError(f"field must have x, y, mag columns (has: {', '.join(field.colnames)})")  # claude

    if not isinstance(reference, Table):
        raise TypeError("reference must be an astropy Table")
    rt = {k: next((c for c in columns[k] if c in reference.colnames), None)  # claude: jak wyzej
          for k in ("id", "ra", "dec", "mag", "pmra", "pmdec")}
    if None in (rt["ra"], rt["dec"], rt["mag"]):
        raise ValueError(f"reference must have ra, dec, mag columns (has: {', '.join(reference.colnames)})")

    # claude: also defined without an epoch (then the reference as it is)
    reference_at_epoch = reference if epoch is None else at_epoch(reference, epoch, columns=rt)

    ra, dec = (np.asarray(reference_at_epoch[rt[k]], float) for k in ("ra", "dec"))  # claude: mag in _stars
    fx, fy = (np.asarray(field[ft[k]], float) for k in ("x", "y"))  # claude

    # claude: to jakis trick z zamiana koatow na wspolrzedne, aby nie bylo problemu z okolicami 360
    a = np.radians(ra)
    ra0, dec0 = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360), float(np.mean(dec))
    # to jest liczenie wspolrzednych na plaszczyznie stycznej
    xi, eta = radec2tan(ra, dec, ra0, dec0)

    # claude: the engine on the tangent plane: reference x = -xi (east to the left as on a usual image), y = eta, in
    # field px when the pixel scale is known; unknown: in arcsec first (scale searched), then again in field px
    fld = _stars(field, ft["x"], ft["y"], ft["mag"])  # claude
    ref = _stars(reference_at_epoch, rt["ra"], rt["dec"], rt["mag"])  # claude: rows with finite ra, dec, mag
    ref["x"], ref["y"] = -xi[ref["row"]], eta[ref["row"]]  # claude: arcsec
    if pixscale is None or isinstance(pixscale, (tuple, list)):  # claude
        sm = StarMatch(fld.copy(), ref.copy())  # claude
        sm.scale_range = _scale_range(pixscale, DEFAULT_SKY_SCALE_RANGE)  # claude
        _run(sm)  # claude
        pixscale = float(np.sqrt(abs(np.linalg.det(sm.cd))))  # claude: found arcsec/px
    ref["x"], ref["y"] = ref["x"] / float(pixscale), ref["y"] / float(pixscale)  # claude: field px
    sm = StarMatch(fld, ref, pixscale=1.0)  # claude: the mirror image is tried by the engine
    j, i = _run(sm)  # claude: field rows, reference rows

    # claude: sky WCS (TAN-SIP), CRPIX at the field centre: CRVAL must be the tangent point, so the tangent point is
    # moved to the sky position of the field centre until the fitted constant (xi, eta at CRPIX) is zero
    xc, yc = sm.crval  # reference (tangent plane) position of the field centre [field px]
    ra_c, dec_c = tan2radec(-xc * pixscale, yc * pixscale, ra0, dec0)
    for _ in range(10):
        xi_c, eta_c = radec2tan(ra[i], dec[i], ra_c, dec_c)
        const, cd, sip_a, sip_b = fit_field_to_reference(fx[j], fy[j], xi_c / 3600, eta_c / 3600, sm.crpix,
                                                         sm.fit_order)  # deg
        ra_c, dec_c = tan2radec(const[0] * 3600, const[1] * 3600, ra_c, dec_c)
        if np.hypot(*const) * 3600 < 1e-7:  # arcsec
            break
    w = WCS(naxis=2)
    w.wcs.crpix, w.wcs.crval, w.wcs.cd = sm.crpix, [float(ra_c), float(dec_c)], cd
    w.wcs.ctype, w.wcs.cunit, w.wcs.radesys = ["RA---TAN", "DEC--TAN"], ["deg", "deg"], "ICRS"
    if sip_a is not None:
        w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        w.sip = Sip(sip_a, sip_b, None, None, sm.crpix)

    # claude: residuals on the tangent plane [arcsec]; pairs keep our column names (both tables have e.g. "mag")
    pra, pdec = w.all_pix2world(fx[j], fy[j], 1)
    pxi, peta = radec2tan(pra, pdec, ra_c, dec_c)
    xi_c, eta_c = radec2tan(ra[i], dec[i], ra_c, dec_c)
    f, c = field[j], reference_at_epoch[i]
    cols = {"id": f[ft["id"]] if ft["id"] else None, "x": f[ft["x"]], "y": f[ft["y"]], "mag": f[ft["mag"]],
            "id_cat": c[rt["id"]] if rt["id"] else None, "ra": c[rt["ra"]], "dec": c[rt["dec"]],
            "mag_cat": c[rt["mag"]], "dxi": xi_c - pxi, "deta": eta_c - peta}  # fmt: skip
    pairs = Table({k: v for k, v in cols.items() if v is not None})
    for k, fmt in {"x": ".3f", "y": ".3f", "mag": ".4f", "ra": ".8f", "dec": ".8f", "mag_cat": ".4f",
                   "dxi": ".4f", "deta": ".4f"}.items():  # fmt: skip
        pairs[k].format = fmt

    # claude: X = xi (east), Y = eta (north) [deg]; usual image (east left): det CD < 0
    rms = float(np.sqrt(np.mean((xi_c - pxi) ** 2 + (eta_c - peta) ** 2)))
    pa = float(np.degrees(np.arctan2(cd[0, 1], cd[1, 1])) % 360)  # position angle of the +y axis
    result = MatchResult(w, j, i, rms, sm.fit_order, float(np.sqrt(abs(np.linalg.det(cd)))) * 3600, pa,
                         bool(np.linalg.det(cd) > 0), pairs, sm, catalog=reference_at_epoch)  # claude
    log.debug("%s", result)  # claude: info -> debug, as match
    return result
