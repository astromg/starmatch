"""Command line interface.

    starmatch sky  FIELD CATALOG [--pixscale 0.288] [--epoch 2012-10-12] # pixels -> RA/Dec, <field>.wcs
    starmatch pix  REFERENCE FIELD [--pixscale 0.368 | auto | 0.2:0.5]    # pixels -> pixels, <field>.wcs
    starmatch catalog RA DEC --radius 15 [--mag 18] [-o field.ecsv]             # cache, else VizieR
    starmatch catalog --fields fields.txt --radius 15                       # fill the cache (offline)

--pixscale: a value (to ~5%), "auto" (search) or a range "lo:hi" to search in. sky: auto by default.
The result is a WCS (text FITS header, SIP distortion): astropy.wcs.WCS(fits.Header.fromtextfile(path)).
--radius [arcmin] is required; a download covers 1.5x the radius, rounded up to 5-120', and is cached.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from .core import MatchError, match, match_sky
from .io import dec2deg, load_field_file, load_reference_file, ra2deg, save_wcs


def _common(p):
    p.add_argument("--pairs", default=None, help="also write the list of matched stars to this file")
    p.add_argument("-q", "--quiet", action="store_true", help="print only errors")


def _pixscale(text: str):
    """``0.368`` -> float, ``auto`` -> None (search), ``0.2:0.5`` -> (0.2, 0.5) (search in range)."""
    if text.lower() == "auto":
        return None
    lo, sep, hi = text.partition(":")
    try:
        if sep:
            rng = (float(lo), float(hi))
            if not 0 < rng[0] <= rng[1]:
                raise ValueError
            return rng
        value = float(text)
        if value <= 0:
            raise ValueError
        return value
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, 'auto' or 'lo:hi', got {text!r}") from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="starmatch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sky", help="astrometry: match a pixel star list to a sky catalogue (e.g. Gaia)")
    s.add_argument("field", help="field star list (daophot, ECSV or text with a header)")
    s.add_argument("catalog", help="sky catalogue with ra, dec, mag [pmra, pmdec] (ECSV, CSV/text with a header)")
    s.add_argument(
        "--pixscale", type=_pixscale, default=None, help="pixel scale [arcsec/px] to ~5%%, or lo:hi (default: auto)"
    )
    s.add_argument("--epoch", default=None, help="epoch of observation (year or ISO date) for proper motions")
    s.add_argument("-o", "--output", default=None, help="output WCS file (default: <field>.wcs)")
    _common(s)

    x = sub.add_parser("pix", help="match two pixel star lists")
    x.add_argument("reference", help="reference star list")
    x.add_argument("field", help="field star list")
    x.add_argument(
        "--pixscale",
        type=_pixscale,
        default=1.0,
        help="reference px per field px (HAWKI/SOFI 0.368), 'auto' or lo:hi (default: 1)",
    )
    x.add_argument("-o", "--output", default=None, help="output WCS file (default: <field>.wcs)")
    _common(x)

    for name in ("catalog", "gaia"):
        g = sub.add_parser(name, help="Gaia DR3 around a position: local cache, otherwise VizieR")
        g.add_argument("ra", nargs="?", help="RA: deg or 08:29:54.5 (hours), 8h29m54.5s (or --fields)")
        g.add_argument("dec", nargs="?", help="Dec: deg or -12:07:58, -12d07m58s")
        g.add_argument("--radius", type=float, help="search radius [arcmin], required")
        g.add_argument("--mag", type=float, help="magnitude limit")
        g.add_argument("--max-stars", type=int, default=50_000, help="brightest stars kept; warning if reached")
        g.add_argument("--fields", help="file with 'ra dec' lines (any format): fill the cache (offline work)")
        g.add_argument("-o", "--output", help="also write the catalogue (ECSV) here")
        g.add_argument("--cache", default="~/.cache/starmatch", help="cache directory (%(default)s)")
        g.add_argument("--no-cache", action="store_true", help="always download, store nothing")
        g.add_argument("--offline", action="store_true", help="cache only, no network")
        g.add_argument("-q", "--quiet", action="store_true")
    return p


def _log_result(log, r, unit):
    if r.engine.loo:
        rms = ", ".join(f"{o}: {v:.3f}" for o, v in r.engine.loo.items())
        log.info("polynomial order %d (leave-one-out rms [%s] %s)", r.order, unit, rms)
    else:
        log.info("polynomial order %d", r.order)


def _run_sky(args, log):
    field, catalog = load_field_file(args.field), load_reference_file(args.catalog)
    r = match_sky(field, catalog, pixscale=args.pixscale, epoch=args.epoch)
    log.info("%s", r)
    log.info("CRVAL (field centre): RA=%.6f Dec=%.6f", *r.wcs.wcs.crval)
    _log_result(log, r, "field px")
    if args.pairs:
        r.pairs.write(args.pairs, format="ascii.commented_header", overwrite=True)
        log.info("pairs saved: %s", args.pairs)
    log.info("saved: %s", save_wcs(args.output or Path(args.field).with_suffix(".wcs"), r.wcs))


def _run_pix(args, log):
    ref, field = load_reference_file(args.reference), load_field_file(args.field)
    r = match(ref, field, pixscale=args.pixscale)
    log.info("%s", r)
    _log_result(log, r, "reference px")
    if args.pairs:
        r.pairs.write(args.pairs, format="ascii.commented_header", overwrite=True)
        log.info("pairs saved: %s", args.pairs)
    log.info("saved: %s", save_wcs(args.output or Path(args.field).with_suffix(".wcs"), r.wcs))


def _run_catalog(args, log):
    from .io import VIZIER_SERVERS, get_reference

    if not args.radius or args.radius <= 0:
        raise SystemExit(f"starmatch {args.command}: --radius [arcmin] is required")
    if args.fields:
        positions = [ln.split()[:2] for ln in open(args.fields) if ln.split() and not ln.startswith("#")]
    elif args.ra is not None and args.dec is not None:
        positions = [(args.ra, args.dec)]
    else:
        raise SystemExit(f"starmatch {args.command}: give RA DEC or --fields")
    if args.output and len(positions) > 1:
        raise SystemExit("-o works with one position, not with --fields")
    failed = 0
    for ra, dec in positions:
        try:
            ra, dec = ra2deg(ra), dec2deg(dec)
        except ValueError as e:
            raise SystemExit(f"starmatch {args.command}: {e}") from None
        try:
            cat = get_reference(ra, dec, args.radius, max_stars=args.max_stars, max_mag=args.mag,
                                servers=[] if args.offline else VIZIER_SERVERS,
                                cache=None if args.no_cache else args.cache)  # fmt: skip
        except (ConnectionError, ValueError) as e:  # offline and not cached: "no VizieR server answered"
            log.error("RA=%.5f Dec=%.5f: %s", ra, dec, e)
            failed += 1
            continue
        log.info("Gaia DR3: %d stars, RA=%.5f Dec=%.5f r=%g'", len(cat), ra, dec, args.radius)
        if args.output:
            cat.write(args.output, format="ascii.ecsv", overwrite=True)
            log.info("saved: %s", args.output)
    if failed:
        raise SystemExit(1)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # "-12:07:58" would be taken for an option: a leading space keeps it a value
    argv = [" " + a if re.match(r"-\d", a) else a for a in argv]
    args = build_parser().parse_args(argv)
    level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(message)s")
    logging.getLogger("starmatch").setLevel(level)
    log = logging.getLogger("starmatch.cli")
    try:
        {"sky": _run_sky, "pix": _run_pix, "catalog": _run_catalog, "gaia": _run_catalog}[args.command](args, log)
    except MatchError as e:
        log.error("starmatch failed: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
