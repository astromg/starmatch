"""Shared helpers for the research scripts: sample pairs and their ground truth.

Ground truth = the transformation found by the normal ``starmatch.match`` on the full lists
(all pairs below are solved with hundreds of matched stars, so it is reliable).
"""

from pathlib import Path

from starmatch import load_field_file, load_reference_file, match
from starmatch.core import nearest_neighbour
from starmatch.engine import stars

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"

# name: (reference, field, pixscale)
PAIRS = {
    "SOFI J-J (3 d)": (DATA / "CEP02_081212_1_J.ap", DATA / "CEP02_081215_1_J.ap", 1.0),
    "SOFI J - HAWKI K": (DATA / "CEP02_081215_1_J.ap", DATA / "CEP02_151230_K_CHIP3.out", 0.368),
    "SMC K-K (5 yr)": (DATA / "SMC24_131127_1_K.out", DATA / "SMC24_181228_1_K.out", 1.0),
}


def load_pair(name):
    """Return ``(ref, field, pixscale, truth)``; ``truth(x, y)`` maps reference -> field pixels."""
    ref_path, fld_path, pixscale = PAIRS[name]
    ref, fld = stars(load_reference_file(ref_path)), stars(load_field_file(fld_path))
    result = match(ref, fld, pixscale)
    return ref, fld, pixscale, result.transform.ref_to_field


def true_partner(ref, fld, truth, tol=2.0):
    """For every reference star: index of its field counterpart within ``tol`` field px, or -1."""
    tx, ty = truth(ref.x, ref.y)
    return nearest_neighbour(tx, ty, fld.x, fld.y, tol)[0]
