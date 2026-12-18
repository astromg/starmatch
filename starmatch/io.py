"""Star files (daophot, field, reference), ``.wcs`` files (text FITS header), reference catalogue download."""

from __future__ import annotations

import logging
import re  # claude
from io import BytesIO  # claude
from pathlib import Path

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import Angle, SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astroquery.exceptions import RemoteServiceError  # claude
from astroquery.vizier import Vizier

log = logging.getLogger(__name__)

DAOPHOT_FILES_EXTENSIONS = [".coo", ".ap", ".als", ".out", ".nst", ".pk"]
CATALOG_RADIUS_STEPS = [5, 10, 15, 20, 30, 45, 60, 90, 120]   # arcmin
# claude: CDS na koncu (awaria od 11.2026), dodany mirror IDIA
VIZIER_SERVERS = ["vizier.cfa.harvard.edu", "vizier.idia.ac.za", "vizier.cds.unistra.fr"]
GAIA_SERVER = "https://gea.esac.esa.int/tap-server/tap/sync"  # claude
REF_CATALOG = {"name": "I/355/gaiadr3", "band": "G", "epoch": 2016.0,
               "columns" : {
                   "id" : "Source",
                   "ra" : "RA_ICRS",
                   "dec" : "DE_ICRS",
                   "mag" : "Gmag",
                   "pmra": "pmRA",
                   "pmdec": "pmDE",
                    }
               }


# --------------------------------------------------------------------------- wcs


def save_wcs(path, wcs: WCS) -> Path:
    """Save a WCS (``match``/``match_sky`` result ``.wcs``) as a text FITS header; SIP kept (``relax=True``)."""
    path = Path(path)
    wcs.to_header(relax=True).totextfile(path, overwrite=True)
    return path


def load_wcs(path) -> WCS:
    """Read a WCS saved by :func:`save_wcs` (or any text FITS header)."""
    return WCS(fits.Header.fromtextfile(path))


# mg ok, nie modyfikowac claudem
def load_reference_file(file,columns = None, daophot_f_ext=DAOPHOT_FILES_EXTENSIONS):
    file_path = Path(file)
    extension = file_path.suffix
    if extension in daophot_f_ext:
        try:
            reference = load_daophot_file(file)
            return reference     # pierwsza zwrotka, daophot
        except ValueError:
            pass
    if columns is None:
        reference = Table.read(file_path, format="ascii", fill_values=[("--", "0"), ("", "0")])
        for k in ("x", "y", "mag", "ra", "dec", "pmra", "pmdec"):
            if k in reference.colnames and hasattr(reference[k], "mask"):
                reference[k] = reference[k].filled(np.nan)  # uzupelnia nan tam gdzie pusty
        return reference    # druga zwrotka, plik z normalnymi naglowkami

    else:
        if {"x", "y", "mag"} <= set(columns) or {"ra", "dec", "mag"} <= set(columns):
            if all(isinstance(v,(int)) for v in columns.values()):
                reference = Table.read(file_path, format="ascii", fill_values=[("--", "0"), ("", "0")])
                for k in columns.keys():
                    reference.rename_column(reference.colnames[columns[k]], k)
                for k in ("x", "y", "mag", "ra", "dec", "pmra", "pmdec"):
                    if k in reference.colnames and hasattr(reference[k], "mask"):
                        reference[k] = reference[k].filled(np.nan)  # uzupelnia nan tam gdzie pusty
                return reference    # trzecia zwrotka, sami podajemy numery kolumn

    raise ValueError(f"{file}: cant load file")


# mg ok - nie modyfikowac claudem
def load_field_file(file,columns = None, daophot_f_ext=DAOPHOT_FILES_EXTENSIONS):

    file_path = Path(file)
    extension = file_path.suffix
    if extension in daophot_f_ext:
        try:
            field = load_daophot_file(file)
            return field     # pierwsza zwrotka, daophot
        except ValueError:
            pass
    if columns is None:
        field = Table.read(file_path, format="ascii")
        for k in ("x", "y", "mag"):
            if k in field.colnames and hasattr(field[k], "mask"):
                field[k] = field[k].filled(np.nan)  # uzupelnia nan tam gdzie pusty
        return field    # druga zwrotka, plik z normalnymi naglowkami

    else:
        if all(k in columns.keys() for k in ("x","y","mag")):
            if all(isinstance(v,(int)) for v in columns.values()):
                field = Table.read(file_path, format="ascii")
                for k in columns.keys():
                    field.rename_column(field.colnames[columns[k]], k)
                for k in ("x", "y", "mag"):
                    if k in field.colnames and hasattr(field[k], "mask"):
                        field[k] = field[k].filled(np.nan)  # uzupelnia nan tam gdzie pusty
                return field    # trzecia zwrotka, sami podajemy numery kolumn

    raise ValueError(f"{file}: cant load file")





# mg ok - nie modyfikowac claudem
def load_daophot_file(file, daophot_f_ext=DAOPHOT_FILES_EXTENSIONS):
    file_path = Path(file)
    extension = file_path.suffix
    if extension in daophot_f_ext:
        with open(file, encoding="utf-8") as daophot_file:
            lines = [ln for ln in daophot_file if ln.strip()]
            if lines and lines[0].split()[:1] == ["NL"]:
                header = dict(zip(lines[0].split(), lines[1].split(), strict=False))  # claude: strict=False as before
                rows = [ln.split() for ln in lines[2:] if ln.strip()] # czy tu jest dobry index?

                if header["NL"] == "2":       # ap files
                    data = np.array(list(zip(*rows[0::2], strict=False)), dtype=float)  # claude: strict=False
                    errors = np.array(list(zip(*rows[1::2], strict=False)), dtype=float)  # claude: strict=False
                    asp_table = Table({"id": data[0], "x": data[1], "y": data[2], "mag": data[3], "mag_err": errors[3]})
                    n_ap = len(data) - 3
                    for i in range(n_ap):
                        k_name = f'mag{i+1}'
                        asp_table[k_name] = data[i+3]
                        k_name = f'mag_err{i+1}'
                        asp_table[k_name] = errors[i+3]
                else:
                    data = np.array(list(zip(*rows, strict=False)), dtype=float)  # claude: strict=False
                    if extension == ".coo":
                        asp_table = Table({"id": data[0], "x": data[1], "y": data[2], "mag": data[3],
                                           "sharp": data[4], "round": data[5]})
                    else:
                        asp_table = Table({"id": data[0], "x": data[1], "y": data[2], "mag": data[3],
                                           "mag_err": data[4], "sky": data[5], "chi": data[7], "sharp": data[8]})

                asp_table["id"] = asp_table["id"].astype(int)

                for k_name in asp_table.keys():
                    if "mag_err" in k_name:
                        mk = asp_table[k_name] > 9.
                        asp_table[k_name][mk] = np.nan
                    elif "mag" in k_name:
                        mk = asp_table[k_name] > 99.
                        asp_table[k_name][mk] = np.nan

                return asp_table
            else:
                raise ValueError(f"{file}: not recognised as a daophot file (no NL header)")
    else:
        raise ValueError(f"{file}: not recognised as a daophot file ({extension})")


# mg ok - nie modyfikowac claudem
def get_reference(ra,dec,radius, reference_catalog = REF_CATALOG, max_stars = 50000, max_mag = None,
                  servers = VIZIER_SERVERS, timeout=60, cache="~/.cache/starmatch/"):

    save_cache = None
    download_radius = next((s for s in CATALOG_RADIUS_STEPS if s >= radius * 1.5), radius * 1.5)

    ra = ra2deg(ra)
    dec = dec2deg(dec)

    if cache is not None:
        cache_dir = Path(cache).expanduser() / reference_catalog["name"].replace("/", "_")
        save_cache = True
        # claude: tylko pliki z nazwa ra..._dec..._r... (inne pliki w katalogu sa pomijane)
        files = [f for f in cache_dir.glob("*.ecsv") if re.fullmatch(r"ra\d+\.\d+_dec[+-]\d+\.\d+_r\d+\.\d+", f.stem)]
        names = [f.stem.split("_") for f in files]
        f_ra = np.array([float(n[0][2:]) for n in names])
        f_dec = np.array([float(n[1][3:]) for n in names])
        f_r = np.array([float(n[2][1:]) for n in names])
        dist = SkyCoord(ra, dec, unit="deg").separation(
            SkyCoord(f_ra, f_dec, unit="deg")).arcmin
        for i in np.flatnonzero(dist + radius <= f_r + 0.01):
            catalog = load_reference_file(files[i])
            if catalog.meta.get("max_mag") == max_mag and catalog.meta.get("max_stars") == max_stars:
                log.info(f"reference from cache: {files[i]}")
                sep = SkyCoord(catalog["ra"], catalog["dec"], unit="deg").separation(  # claude: ruff
                    SkyCoord(ra, dec, unit="deg")).arcmin
                catalog = catalog[sep <= radius]
                return catalog  # wczytuje z cacha jak jest

    try:  # claude: zaden VizieR nie odpowiada - archiwum ESA (tylko Gaia DR3; servers=[] = bez sieci)
        reference = query_vizier(ra, dec, download_radius, reference_catalog = reference_catalog, max_stars = max_stars,
                                 max_mag = max_mag, servers = servers, timeout=timeout)
    except ConnectionError:
        if not servers or reference_catalog != REF_CATALOG:
            raise
        log.warning("no VizieR server answered, trying the ESA Gaia archive")
        reference = query_gaia(ra, dec, download_radius, max_stars = max_stars, max_mag = max_mag, timeout=timeout)

    if save_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"ra{ra:09.5f}_dec{dec:+09.5f}_r{download_radius:.1f}.ecsv"
        reference.meta.update({"ra": ra, "dec": dec, "radius": download_radius,  # claude: ruff, za dluga linia
                               "max_mag": max_mag, "max_stars": max_stars})
        reference.write(cache_file, format="ascii.ecsv", overwrite=True)
        log.info(f"reference saved: {cache_file}")

    sep = SkyCoord(reference["ra"], reference["dec"], unit="deg").separation(SkyCoord(ra, dec, unit="deg")).arcmin
    catalog = reference[sep <= radius]
    return catalog

# mg ok - nie modyfikowac claudem
def query_vizier(ra,dec,radius, reference_catalog = REF_CATALOG, max_stars = 50000, max_mag = None,
                 servers = VIZIER_SERVERS, timeout=60):

    columns = reference_catalog["columns"]

    q_columns = [("+" + v if k == "mag" else v) for k, v in columns.items()]
    q_filters = {}
    if max_mag is not None: # bo moze byc max_mag = 0
        q_filters[columns["mag"]] = f"<{max_mag}"

    result = None  # claude: None = zaden serwer nie odpowiedzial
    for server in servers:
        try:
            vizier = Vizier(columns=q_columns, column_filters=q_filters, row_limit=int(max_stars),
                            vizier_server=server, timeout=timeout)
            result = vizier.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius * u.arcmin,
                                         catalog=reference_catalog["name"], cache=False)
            if len(result) > 0:  # claude: pusty wynik - probuje nastepny serwer
                log.info(f"{server}: {len(result[0])} stars")  # claude: skad przyszly dane
                break
            log.warning(f"{server}: no stars")  # claude
        except requests.exceptions.RequestException as e:
            log.warning(f"{server}: {e}")
        # claude: serwer zglasza blad bazy; FileNotFoundError = blad astroquery przy cache=False (kasuje brakujacy plik)
        except (RemoteServiceError, FileNotFoundError):
            log.warning(f"{server}: server error (database not available?)")
    else:
        if result is None:  # claude
            raise ConnectionError("no VizieR server answered.")
        # claude: serwer odpowiedzial, ale pusto (np. bardzo maly promien)
        raise ValueError(f"no stars from {reference_catalog['name']} at ({ra}, {dec}), r={radius}'")

    # czytanie katalogu
    catalog = result[0]
    catalog.rename_columns(list(columns.values()), list(columns.keys()))
    for k in ("ra", "dec", "mag", "pmra", "pmdec"):
        if k in catalog.colnames and hasattr(catalog[k], "mask"):
            catalog[k] = catalog[k].filled(np.nan)

    catalog.meta["epoch"] = reference_catalog["epoch"]

    if len(catalog) >= max_stars:
        log.warning(f"limit of {max_stars} stars reached: catalogue not complete.")

    return catalog


# claude: cala funkcja
def query_gaia(ra, dec, radius, max_stars=50000, max_mag=None, timeout=60):
    """Gaia DR3 from the ESA archive (TAP); the same table as ``query_vizier``. ra, dec [deg], radius [arcmin]."""
    mag_limit = "" if max_mag is None else f"AND phot_g_mean_mag < {max_mag}"
    query = f"""SELECT TOP {int(max_stars)} source_id AS id, ra, dec, phot_g_mean_mag AS mag, pmra, pmdec
                FROM gaiadr3.gaia_source
                WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra}, {dec}, {radius / 60})) {mag_limit}
                ORDER BY mag"""
    try:
        response = requests.post(GAIA_SERVER, timeout=timeout, data={
            "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query})
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise ConnectionError(f"ESA Gaia archive: {e}") from e

    catalog = Table.read(BytesIO(response.content), format="votable")
    if len(catalog) == 0:
        raise ValueError(f"no stars from the ESA Gaia archive at ({ra}, {dec}), r={radius}'")
    for k in ("ra", "dec", "mag", "pmra", "pmdec"):
        if hasattr(catalog[k], "mask"):
            catalog[k] = catalog[k].filled(np.nan)

    log.info(f"ESA Gaia archive: {len(catalog)} stars")
    catalog.meta = {"epoch": REF_CATALOG["epoch"]}
    if len(catalog) >= max_stars:
        log.warning(f"limit of {max_stars} stars reached: catalogue not complete.")
    return catalog


# mg ok - nie modyfikowac claudem
def ra2deg(ra) -> float:
    ra_init = ra
    try:
        ra = float(ra)
    except (TypeError, ValueError):
        ra = Angle(ra, unit=u.hourangle).degree
    if not 0 <= ra <= 360:
        raise ValueError(f"{ra_init} is not a valid ra")
    return ra

# mg ok - nie modyfikowac claudem
def dec2deg(dec) -> float:
    dec_init = dec
    try:
        dec = float(dec)
    except (TypeError, ValueError):
        dec = Angle(dec, unit=u.degree).degree
    if not -90 <= dec <= 90:
        raise ValueError(f"{dec_init} is not a valid dec")
    return dec
