"""StarMatch - coordinate transformation between two star lists, as an astropy WCS with SIP distortion.

>>> from starmatch import match
>>> r = match(load_reference_file("reference.ap"), load_field_file("field.out"), pixscale=0.368)
>>> x_ref, y_ref = r.wcs.all_pix2world(x, y, 1)
"""

from .core import MatchError, MatchResult, at_epoch, match, match_sky
from .io import (
    REF_CATALOG,
    dec2deg,
    get_reference,
    load_daophot_file,
    load_field_file,
    load_reference_file,
    load_wcs,
    query_gaia,
    query_vizier,
    ra2deg,
    save_wcs,
)

__version__ = "0.4.0"

__all__ = [
    "match_sky",
    "get_reference",
    "query_gaia",
    "query_vizier",
    "REF_CATALOG",
    "match",
    "MatchResult",
    "MatchError",
    "load_daophot_file",
    "load_field_file",
    "load_reference_file",
    "load_wcs",
    "save_wcs",
    "ra2deg",
    "dec2deg",
    "at_epoch",
]
