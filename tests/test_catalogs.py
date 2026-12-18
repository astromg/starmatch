"""Sky catalogues: get_reference (VizieR through astroquery, cache), ECSV files, epoch, CLI ``catalog``."""

import io

import numpy as np
import pytest
import requests
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astroquery.utils import TableList
from astroquery.vizier import VizierClass

from starmatch import at_epoch, dec2deg, get_reference, load_reference_file, query_gaia, query_vizier, ra2deg
from starmatch.cli import main
from starmatch.io import REF_CATALOG

RA0, DEC0 = 73.06542, -70.24203


def angular_distance(ra1, dec1, ra2, dec2):
    """[deg]"""
    return SkyCoord(ra1, dec1, unit="deg").separation(SkyCoord(ra2, dec2, unit="deg")).deg


def _sky(n=4000, radius_deg=1.0, seed=1):
    rng = np.random.default_rng(seed)
    r = radius_deg * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    dec = DEC0 + r * np.sin(phi)
    ra = RA0 + r * np.cos(phi) / np.cos(np.radians(dec))
    mag = rng.uniform(10, 21, n)
    pm = rng.normal(0, 5, (2, n))
    pm[:, ::7] = np.nan  # some stars without proper motion
    return ra, dec, mag, pm


class FakeVizier:
    """Replaces astroquery ``Vizier.query_region``: a cone of a synthetic sky with VizieR column names,
    ``row_limit`` brightest (``+Gmag``), ``column_filters`` ``{"Gmag": "<m"}``; ``down``/``empty``: server names."""

    def __init__(self, monkeypatch, down=(), empty=()):
        self.ra, self.dec, self.mag, self.pm = _sky()
        self.queries, self.down, self.empty = [], set(down), set(empty)
        fake = self

        def query_region(viz, coord, radius, catalog, cache=True):
            return fake(viz, coord, radius, catalog, cache)

        monkeypatch.setattr(VizierClass, "query_region", query_region)

    def __call__(self, viz, coord, radius, catalog, cache):
        assert cache is False and catalog == "I/355/gaiadr3" and "+Gmag" in viz.columns
        server = viz.VIZIER_SERVER
        if server in self.down:
            raise requests.exceptions.ConnectionError(f"{server} down")
        if server == "broken":  # astroquery with cache=False, when VizieR reports a database error
            raise FileNotFoundError("cache file")
        self.queries.append((server, float(radius.to("arcmin").value)))
        if server in self.empty:
            return TableList([])
        keep = angular_distance(self.ra, self.dec, coord.ra.deg, coord.dec.deg) <= radius.to("deg").value
        if "Gmag" in viz.column_filters:
            keep &= self.mag < float(viz.column_filters["Gmag"].lstrip("<"))
        idx = np.flatnonzero(keep)
        idx = idx[np.argsort(self.mag[idx])][: viz.ROW_LIMIT]
        pm = np.ma.masked_invalid(self.pm[:, idx])
        t = Table({"Source": idx, "RA_ICRS": self.ra[idx], "DE_ICRS": self.dec[idx], "Gmag": self.mag[idx],
                   "pmRA": pm[0], "pmDE": pm[1]}, masked=True)  # fmt: skip
        return TableList([("I/355/gaiadr3", t)])

    def count(self, ra, dec, radius_arcmin, mag_limit=None):
        keep = angular_distance(self.ra, self.dec, ra, dec) * 60 <= radius_arcmin
        if mag_limit is not None:
            keep &= self.mag < mag_limit
        return int(keep.sum())


# ----------------------------------------------------------------------- ECSV, star tables


def _cat(**kw):
    meta = {k: kw.pop(k) for k in ("epoch", "source", "band") if k in kw}
    return _with_meta(kw, meta)


def _with_meta(cols, meta):
    return Table(cols, meta=meta)


def test_ecsv_round_trip_keeps_metadata_and_missing_pm(tmp_path):
    ra, dec, mag, pm = _sky(50)
    cat = _cat(ra=ra, dec=dec, mag=mag, pmra=pm[0], pmdec=pm[1], id=np.arange(50), epoch=2016.0, source="gaia-dr3",
               band="G")  # fmt: skip
    extra = {"cone": [RA0, DEC0, 15.0], "truncated": False, "complete_to": None, "note": "it's"}
    cat.meta.update(extra)
    p = tmp_path / "c.ecsv"
    cat.write(p, format="ascii.ecsv")
    assert p.read_text().startswith("# %ECSV 1.0")
    c = load_reference_file(p)
    assert dict(c.meta) == {"epoch": 2016.0, "source": "gaia-dr3", "band": "G", **extra}
    np.testing.assert_allclose(c["pmra"], cat["pmra"], atol=1e-4)  # nan where missing
    assert np.isnan(c["pmra"][0]) and list(c["id"][:3]) == [0, 1, 2]


def test_at_epoch_unknown_epoch_and_missing_pm(caplog):
    cat = _cat(ra=[10.0, 10.0], dec=[-20.0, -20.0], mag=[12, 13], pmra=[100.0, np.nan], pmdec=[0.0, np.nan])
    with caplog.at_level("WARNING", logger="starmatch"):
        moved = at_epoch(cat, 2026.0)
    assert "epoch unknown, 2016.0" in caplog.text
    assert moved["ra"][0] > 10.0 and moved["ra"][1] == 10.0 and moved.meta["epoch"] == 2026.0
    assert cat["ra"][0] == 10.0 and "epoch" not in cat.meta  # a copy
    no_pm = _cat(ra=[10.0], dec=[-20.0], mag=[12])
    assert at_epoch(no_pm, 2026)["ra"][0] == 10.0


# ----------------------------------------------------------------------- get_reference


def test_query_vizier_renames_and_sets_epoch(monkeypatch):
    fake = FakeVizier(monkeypatch)
    cat = query_vizier(RA0, DEC0, 10, servers=["a"])
    assert cat.colnames == ["id", "ra", "dec", "mag", "pmra", "pmdec"] and cat.meta["epoch"] == 2016.0
    assert len(cat) == fake.count(RA0, DEC0, 10) and np.all(np.diff(cat["mag"]) >= 0)
    assert np.isnan(np.asarray(cat["pmra"])).any() and not np.ma.is_masked(cat["pmra"])  # missing pm -> nan
    assert np.all(query_vizier(RA0, DEC0, 10, max_mag=15, servers=["a"])["mag"] < 15)


def test_query_vizier_servers_in_turn(monkeypatch, caplog):
    fake = FakeVizier(monkeypatch, down={"down"}, empty={"empty"})
    with caplog.at_level("INFO", logger="starmatch"):
        cat = query_vizier(RA0, DEC0, 5, servers=["down", "broken", "empty", "up"])
    assert len(cat) > 0 and [q[0] for q in fake.queries] == ["empty", "up"]
    assert f"up: {len(cat)} stars" in caplog.text and "broken: server error" in caplog.text
    assert "down: down down" in caplog.text and "empty: no stars" in caplog.text
    with pytest.raises(ConnectionError, match="no VizieR server answered"):
        query_vizier(RA0, DEC0, 5, servers=["down"])
    with pytest.raises(ValueError, match="no stars"):
        query_vizier(RA0, DEC0, 5, servers=["empty"])


def test_max_stars_keeps_brightest_and_warns(monkeypatch, caplog):
    FakeVizier(monkeypatch)
    full = query_vizier(RA0, DEC0, 10, servers=["a"])
    with caplog.at_level("WARNING", logger="starmatch"):
        few = query_vizier(RA0, DEC0, 10, max_stars=20, servers=["a"])
    assert list(few["id"]) == list(full["id"][:20]) and "limit of 20 stars reached" in caplog.text


def test_get_reference_cache_serves_smaller_and_shifted_fields(monkeypatch, tmp_path):
    fake = FakeVizier(monkeypatch)
    cache = tmp_path / "cache"
    cat = get_reference(RA0, DEC0, 5, servers=["a"], cache=cache)  # downloads 10' (5' * 1.5 rounded up)
    files = list((cache / "I_355_gaiadr3").glob("*.ecsv"))
    assert len(files) == 1 and files[0].name == "ra073.06542_dec-70.24203_r10.0.ecsv" and fake.queries[-1][1] == 10
    assert len(cat) == fake.count(RA0, DEC0, 5)  # cut to the requested radius
    for ra, dec, r in ((RA0, DEC0, 5), (RA0, DEC0, 10), ("04:52:15.70", "-70:14:31.3", 7), (RA0, DEC0 + 3 / 60, 5)):
        c = get_reference(ra, dec, r, servers=[], cache=cache)  # no network: from the cache
        assert len(c) == fake.count(ra2deg(ra), dec2deg(dec), r), (ra, dec, r)
    assert len(fake.queries) == 1
    with pytest.raises(ConnectionError):  # not covered: 3' + 10' > 10'
        get_reference(RA0, DEC0 + 3 / 60, 10, servers=[], cache=cache)


def test_get_reference_cut_matches_direct_query(monkeypatch, tmp_path):
    fake = FakeVizier(monkeypatch)
    get_reference(RA0, DEC0, 10, servers=["a"], cache=tmp_path)  # downloads 15'
    ra, dec = RA0, DEC0 + 3 / 60
    c = get_reference(ra, dec, 7, servers=[], cache=tmp_path)
    assert len(c) == fake.count(ra, dec, 7) and len(fake.queries) == 1


def test_get_reference_other_settings_replace_the_file_and_foreign_files_ignored(monkeypatch, tmp_path):
    fake = FakeVizier(monkeypatch)
    d = tmp_path / "I_355_gaiadr3"
    d.mkdir()
    (d / "notes.ecsv").write_text("not a cache file")
    (d / "ra1_dec2.ecsv").write_text("")
    get_reference(RA0, DEC0, 5, servers=["a"], cache=tmp_path)
    bright = get_reference(RA0, DEC0, 5, max_mag=15, servers=["a"], cache=tmp_path)  # other max_mag: download
    assert len(fake.queries) == 2 and np.all(bright["mag"] < 15)
    assert load_reference_file(d / "ra073.06542_dec-70.24203_r10.0.ecsv").meta["max_mag"] == 15
    get_reference(RA0, DEC0, 5, max_mag=15, servers=[], cache=tmp_path)  # now cached
    cat = get_reference(RA0, DEC0, 5, servers=["a"], cache=None)  # no cache: download, nothing written
    assert len(fake.queries) == 3 and len(cat) == fake.count(RA0, DEC0, 5)


def test_get_reference_falls_back_to_esa(monkeypatch, tmp_path):
    FakeVizier(monkeypatch, down={"down"})
    queries = []

    def post(url, data, timeout):
        queries.append(data["QUERY"])
        t = Table({"id": [1, 2], "ra": [RA0, RA0], "dec": [DEC0, DEC0 + 0.01], "mag": [12.0, 13.0],
                   "pmra": np.ma.masked_invalid([1.0, np.nan]), "pmdec": np.ma.masked_invalid([2.0, np.nan])})
        buf = io.BytesIO()
        t.write(buf, format="votable")
        r = requests.Response()
        r.status_code, r._content = status, buf.getvalue()
        return r

    monkeypatch.setattr(requests, "post", post)
    status = 200
    cat = get_reference(RA0, DEC0, 5, max_mag=15, servers=["down"], cache=tmp_path)
    assert cat.colnames == ["id", "ra", "dec", "mag", "pmra", "pmdec"] and cat.meta["epoch"] == 2016.0
    assert len(cat) == 2 and np.isnan(cat["pmra"][1]) and "phot_g_mean_mag < 15" in queries[0]
    assert len(get_reference(RA0, DEC0, 5, max_mag=15, servers=[], cache=tmp_path)) == 2  # cached
    with pytest.raises(ConnectionError, match="no VizieR"):  # servers=[]: never the network
        get_reference(RA0, DEC0, 5, servers=[], cache=None)
    with pytest.raises(ConnectionError, match="no VizieR"):  # another catalogue: not in the ESA archive
        get_reference(RA0, DEC0, 5, servers=["down"], cache=None, reference_catalog={**REF_CATALOG, "band": "x"})
    assert len(queries) == 1
    status = 429
    with pytest.raises(ConnectionError, match="ESA Gaia archive: 429"):
        query_gaia(RA0, DEC0, 5)


# ----------------------------------------------------------------------- CLI


def test_radec():
    from starmatch import dec2deg, ra2deg

    ras = ("08:29:54.5", "08 29 54.5", "8h29m54.5s", "127d28m37.5s", 127.4770833333, "127.4770833333")
    decs = ("-12:07:58", "-12 07 58", "-12d07m58s", "-12°07′58″", -12.1327777778, "-12.1327777778")
    for ra, dec in zip(ras, decs):  # text without h/d: RA in hours; a number: degrees
        assert (ra2deg(ra), dec2deg(dec)) == pytest.approx((127.4770833333, -12.1327777778), abs=1e-9)
    assert dec2deg("-00:30:00") == -0.5
    for bad in ("95:00:00", "-91"):
        with pytest.raises(ValueError, match="not a valid dec"):
            dec2deg(bad)
    for bad in ("-1", "25:00:00", "abc"):
        with pytest.raises(ValueError):
            ra2deg(bad)


def test_cli_catalog(monkeypatch, tmp_path):
    fake = FakeVizier(monkeypatch)
    monkeypatch.setattr("starmatch.io.VIZIER_SERVERS", ["a"])
    cache, out = str(tmp_path / "cache"), tmp_path / "field.ecsv"
    assert main(["catalog", str(RA0), str(DEC0), "--radius", "6", "--cache", cache, "-o", str(out), "-q"]) == 0
    assert load_reference_file(out).meta["epoch"] == 2016.0 and len(fake.queries) == 1
    assert main(["gaia", "04:52:15.701", "-70:14:31.31", "--radius", "5", "--cache", cache, "--offline", "-q"]) == 0
    fields = tmp_path / "fields.txt"
    fields.write_text(f"# ra dec\n4h52m15.7s -70d14m31s\n{RA0 + 1} {DEC0}\n")
    assert main(["catalog", "--fields", str(fields), "--radius", "5", "--cache", cache, "-q"]) == 0
    assert len(fake.queries) == 2  # the first field was already cached
    with pytest.raises(SystemExit, match="--radius"):
        main(["catalog", str(RA0), str(DEC0)])
    with pytest.raises(SystemExit):  # offline and not cached
        main(["catalog", str(RA0 + 5), str(DEC0), "--radius", "5", "--cache", cache, "--offline", "-q"])
