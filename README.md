# StarMatch

**Marek Gorski and Dominika Switlik**

Fast astrometry of star lists (e.g. daophot photometry) against a sky catalogue such as **Gaia**:
pixels ↔ RA/Dec, with a FITS WCS header as output. As an option, it can also compute the transformation
between two instrumental (pixel) star lists. Dependencies: numpy, astropy and astroquery.

```python
from starmatch import get_reference, load_field_file, match_sky, save_wcs

field = load_field_file("FS001_121011_1_J.ap")
gaia = get_reference("00:33:55.8", "-12:08:21", radius=5)                   # cache, otherwise VizieR
r = match_sky(field, gaia, epoch="2012-10-12T01:46:40")                       # pixel scale found
r                                  # MatchResult(n=19 stars, rms=0.066", scale=0.28799"/px, PA=269.97 deg, order=1)
ra, dec = r.wcs.all_pix2world(x, y, 1)        # astropy WCS (RA---TAN or RA---TAN-SIP); 1: FITS pixels
x, y = r.wcs.all_world2pix(ra, dec, 1)
save_wcs("FS001_121011_1_J.wcs", r.wcs)       # text FITS header
```

```python
from starmatch import load_field_file, load_reference_file, match   # option: two pixel lists

ref, field = load_reference_file("reference.ap"), load_field_file("field.out")
r = match(ref, field, pixscale=0.368)   # HAWKI field, SOFI reference
r = match(ref, field, pixscale=None)    # pixel scale ratio unknown: search for it
x_ref, y_ref = r.wcs.all_pix2world(x, y, 1)   # field px -> reference px (WCS 'X-SIP', 'Y-SIP')
```

## Installation

Requires Python ≥ 3.10, numpy, astropy and astroquery.

```console
git clone https://github.com/astromg/starmatch.git
cd starmatch
pip install .                 # library + `starmatch` command (numpy, astropy, astroquery)
pip install -e ".[notebook]"  # + jupyter, matplotlib (example notebook)
pip install -e ".[dev]"       # + pytest, ruff
```

## Command line

```console
# 1. Gaia DR3 around the image (RA, Dec of its centre): local cache, otherwise VizieR
starmatch catalog 00:33:55.8 -12:08:21 --radius 5 -o gaia.ecsv
# 2. astrometry; the epoch (e.g. DATE-OBS of the image) moves the stars with their proper motions
starmatch sky image.ap gaia.ecsv --epoch 2012-10-12T01:46:40 -o image.wcs --pairs image.pairs
starmatch sky image.ap gaia.ecsv --pixscale 0.288 ...    # known pixel scale: faster

# option: two pixel lists
starmatch pix reference.ap field.out --pixscale 0.368 -o field.wcs
starmatch pix reference.ap field.out --pixscale auto      # or a range: --pixscale 0.2:0.5
```

| `sky` option | meaning |
|---|---|
| `--pixscale` | pixel scale [arcsec/px] to about ±5%; `lo:hi` searches in a range; default `auto` (0.05–10″/px) |
| `--epoch` | epoch of the observation (year or ISO date) |
| `-o` | the solution, a WCS as a text FITS header (default: `<field>.wcs`) |
| `--pairs` | list of matched stars (`r.pairs`): `id x y mag id_cat ra dec mag_cat dxi deta` |

| `catalog` option | meaning |
|---|---|
| `--radius` | search radius [arcmin], **required**; a download covers 1.5× it, rounded up to 5/10/15/20/30/45/60/90/120′ |
| `--mag` | magnitude limit (default: none) |
| `--max-stars` | at most this many stars, the brightest (default 50 000); **a warning** if the limit is reached |
| `--fields` | file with `ra dec` per line: fill the cache for several fields (offline work) |
| `--cache` | cache directory (default `~/.cache/starmatch`); `--no-cache`: always download, store nothing |
| `--offline` | cache only, never the network |
| `-o` | also write the catalogue (ECSV) to this file |

Gaia DR3 only; `starmatch gaia ...` is the same as `starmatch catalog ...`.

The `pix` sub-command takes the same options as `sky`. There `--pixscale` is the pixel scale ratio
reference px per field px (default 1; `auto` or `lo:hi` searches for it, `auto` in 0.05–20), the output is a `.wcs` file
(field px → reference px),
and the parity is found automatically, as in `sky`.

## Library

The example notebook
[`examples/notebooks/starmatch_examples.ipynb`](examples/notebooks/starmatch_examples.ipynb) has
plots. Part A covers astrometry and part B covers two pixel lists; part C shows more cases.

### Astrometry: `match_sky(field, catalog, *, pixscale=None, epoch=None)`

- **`field`**: a pixel star table with `x, y, mag` (`load_field_file`, see [Star lists](#star-lists-table))
  or `(x, y, mag)` arrays. Coordinates follow the FITS/daophot convention: the centre of the first pixel is 1.
- **`catalog`**: a sky catalogue table with `ra, dec, mag` (optionally `pmra, pmdec`):
  `get_reference(ra, dec, radius)` returns Gaia DR3 from the cache or VizieR, `load_reference_file(path)` from a file; see
  [Catalogues and cache](#catalogues-and-cache).
- **`epoch`**: positions are moved with proper motions from the catalogue epoch (Gaia DR3: 2016.0)
  to the epoch of the observation. `pmra` is μα·cos δ in mas/yr. Stars without a proper motion stay
  where they are. A plain text file has no epoch: 2016.0 is then assumed, with a warning
  (set `catalog.meta["epoch"]` to change it).
- Values from the image (pointing, `DATE-OBS`, pixel scale) are read by the user, e.g. with
  `astropy.io.fits.getheader`, and passed to the functions.

### Star lists: `Table`

Star lists are astropy `Table`s: a pixel list has columns `x, y, mag`, a sky catalogue `ra, dec, mag`
(optionally `pmra, pmdec`); other columns (`id`, `mag_err`, …) are kept, a missing value is `nan`.
Any source works: make a `Table` with these columns. Files are read by:

- **`load_field_file(path, columns=None)`** – the field:
  - daophot (`.ap`, `.als`, `.out`, `.coo`, `.nst`, `.pk`; read by `load_daophot_file`): `.ap` gives
    `mag`, `mag_err` from the first aperture plus every aperture as `mag1, mag_err1, …`; `.als`, `.out`,
    `.nst`, `.pk` also `sky`, `chi`, `sharp`; `.coo` `sharp`, `round`; magnitude 99.999 and error > 9 → `nan`;
  - any other file through astropy (`Table.read(path, format="ascii")`): ECSV, CSV or text with a header
    `x y mag` (also commented, `# x y mag`);
  - a file without a header (astropy names the columns `col1, col2, …`): give the column numbers, from 0:
    `load_field_file("stars.txt", columns={"x": 1, "y": 2, "mag": 4})`;
- **`load_reference_file(path, columns=None)`** – the reference: the same, with `x, y, mag` (pixels) or
  `ra, dec, mag` (+ `pmra, pmdec`, sky), e.g. `columns={"ra": 0, "dec": 1, "mag": 2}`; `--` and empty
  fields become `nan`; ECSV keeps its metadata (`epoch` of the catalogue).

`at_epoch(cat, epoch)` gives a copy moved with proper motions (`match_sky(epoch=...)` does it itself); write a
table with `cat.write(path, format="ascii.ecsv")`.

### Two pixel lists: `match(ref, field, pixscale=1)`

`ref`, `field`: tables with `x, y, mag` or `(x, y, mag)` arrays. `pixscale`: reference pixels per field pixel (HAWKI
field, SOFI reference: 0.368), to about ±5 %; `None` searches in 0.05–20, `(lo, hi)` in a range.

### The result: `MatchResult`

Both functions return a `MatchResult`; the transformation is an astropy `WCS` with SIP distortion
([docs/MODEL.md](docs/MODEL.md): what every keyword means):

| attribute | meaning |
|---|---|
| `wcs` | field pixels → reference pixels (`match`: `CTYPE 'X', 'Y'`, with distortion `'X-SIP', 'Y-SIP'`) or → RA, Dec (`match_sky`: `RA---TAN`, `RA---TAN-SIP`); `wcs.all_pix2world(x, y, 1)`, back `wcs.all_world2pix(X, Y, 1)` (iterative); `1`: FITS pixels |
| `n`, `rms`, `order` | number of pairs, residual rms [reference px or arcsec], polynomial order (1–4; 1: no SIP) |
| `scale`, `rotation`, `flipped` | reference px per field px or arcsec/px; rotation field → reference (`match`) or position angle of the +y axis, east of north (`match_sky`) [deg]; mirror image |
| `pairs` | astropy `Table`, one row per pair. `match`: `id_ref, x_ref, y_ref, mag_ref, id, x, y, mag, dx, dy` (fit − reference [reference px]); `match_sky`: `id, x, y, mag, id_cat, ra, dec, mag_cat, dxi, deta` (catalogue − fit [arcsec]); `id` columns only if the inputs have them |
| `field_idx`, `reference_idx` | row numbers of the matched stars in the input tables |
| `catalog` | `match_sky`: the catalogue moved to the epoch of the observation |
| `engine` | the `engine.StarMatch` object: `engine.loo` (leave-one-out rms of every tried order), `engine.model`, … |

In `match_sky` `CRPIX` is the centre of the field and `CRVAL` its RA, Dec (the tangent point).
Save the solution with `save_wcs(path, r.wcs)` (a text FITS header, SIP kept), read it with `load_wcs(path)` or
`astropy.wcs.WCS(astropy.io.fits.Header.fromtextfile(path))`; save the pairs with
`r.pairs.write(path, format="ascii.commented_header")`. The inverse polynomials `AP`, `BP` are not written for now
(astropy does not need them).

Both functions raise `MatchError` if no match is found. The most common cause is a wrong `pixscale`.

### Settings for unusual data

The defaults suit ordinary fields. Change them only when you know the data are unusual – for ordinary fields the
settings below give nothing and cost time (measurements: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

```python
from starmatch.engine import StarMatch

sm = StarMatch(field, reference, pixscale=0.368)
sm.scan_field = True              # field centres from windows, not only the 20 brightest stars
sm.pattern_scale = [1, 2, 4]      # finer local patterns: radius 1/8 of the field side
wcs = sm.run()                    # astropy WCS (field px -> reference px) or None
```

- **Small overlap of field and reference** (≲ 25 % of the field, e.g. a field at the reference edge): the brightest
  field stars then lie mostly outside the reference. `scan_field = True` with `pattern_scale = [1, 2, 4]` finds
  20 of 20 synthetic cases at 20 % overlap (default 17) and 17 of 20 at 10 % (default 7); for ≈10 % also
  `[1, 2, 4, 6]` (19 of 20). Use it with a good pixel scale: with a pixel scale off by more than `scale_tol` (5 %)
  these settings give more wrong models.
- Do not use only fine scales (e.g. `[4, 6]`): with few stars they find nothing.
- Pixel scale known only to more than ≈5 %: a larger `scale_tol`, or `pixscale=None` (searched).
- **Mirrored field**: found automatically. If the parity is known, `StarMatch(field, reference, mirror=False)` (or
  `True`) tries only that one.

`run()` finds a first model (consensus: `sm.model`, `x_ref = p*(mirror*x) - q*y + x0`, `y_ref = q*(mirror*x) + p*y + y0`,
`mirror` 1 or -1), then refines it on all stars (`refine`: nearest-neighbour pairs, polynomial order by leave-one-out, 3σ
clipping, until the pairs stop changing) and returns the WCS. Settings of the refinement: `order` (None: automatic),
`max_order` (4), `n_refine_iter` (4), `clip` (3), `min_r` (0.3 field px), `min_pairs` (6). Results: `sm.crpix`,
`sm.crval`, `sm.cd`, `sm.a`, `sm.b` (SIP), `sm.fit_order`, `sm.loo`, `sm.rms`, the pairs in `sm.field_idx`,
`sm.reference_idx`. All star numbers are rows of `sm.field` and `sm.reference`, which `run()` sorts by magnitude
(`match` and `match_sky` give rows of the input tables). To look inside after `run()` (the last pixel scale tried):

- `sm.scale`, `sm.candidates[mirror]`: that pixel scale and the candidate pairs `{field star: {"reference", "pattern_scale"}}`;
- `sm.matches`: the matched patterns, before the consensus: `mirror`, `pattern_scale`, `score`, `pairs` (centre, axis star,
  the rest), `field` and `reference` (the two patterns);
- `sm.field_patterns[pattern_scale]`, `sm.reference_patterns[pattern_scale]`: all patterns `{central star: pattern}`.


## Catalogues and cache

```python
from starmatch import get_reference, match_sky

cat = get_reference(73.06542, -70.24203, radius=7.5)            # Gaia DR3, arcmin; cache, otherwise VizieR
cat = get_reference("04:52:15.7", "-70:14:31", radius=7.5)        # the same: RA/Dec in any format
cat = get_reference(ra, dec, 5, max_mag=16)                       # magnitude limit
cat = get_reference(ra, dec, 5, cache=None)                       # no cache: download, store nothing
cat = get_reference(ra, dec, 5, servers=[])                       # cache only, never the network
r = match_sky(load_field_file("image.ap"), cat, epoch="2012-10-12T01:46:40")
```

- **RA/Dec** (`get_reference`, `starmatch catalog`) may be degrees or text:
  `08:29:54.5` / `08 29 54.5` (hours), `8h29m54.5s`, `127d28m37s`, `-12:07:58`, `-12°07′58″`.
  A number is always degrees; RA sexagesimal without `h`/`d` is hours (`ra2deg(ra)`, `dec2deg(dec)`).
- **Download**: astroquery `Vizier.query_region` on the VizieR table of `reference_catalog` (default
  `REF_CATALOG`: Gaia DR3, `I/355/gaiadr3`, epoch 2016.0), columns renamed to `id, ra, dec, mag, pmra, pmdec`,
  `meta["epoch"]` set. Another catalogue is a dictionary of the same form (`name`, `band`, `epoch`,
  `columns` {our name: VizieR column}) passed as `reference_catalog=`. `query_vizier(ra, dec, radius)`
  downloads without the cache. astroquery's own cache is not used.
- **Servers** (`servers=`, default `VIZIER_SERVERS`: the CfA and IDIA mirrors, then CDS Strasbourg, down since
  November 2026) are tried in turn; a server that is down or answers with no stars gives a warning and the next
  one is asked. If none answers, Gaia DR3 comes from the **ESA archive**: `query_gaia(ra, dec, radius)`, the same
  columns (not for another `reference_catalog`, nor with `servers=[]`).
- **At most `max_stars` stars** (default 50 000) are downloaded, the brightest first, so a limit never
  cuts away part of the field; a warning if it is reached.
- **The cache holds cones**, one directory per catalogue: `~/.cache/starmatch/I_355_gaiadr3/
  ra073.06542_dec-70.24203_r15.0.ecsv`. A download covers 1.5× the radius, rounded up to 5, 10, 15, 20,
  30, 45, 60, 90 or 120′; every later query whose cone lies inside a cached one (with the same `max_mag`
  and `max_stars`) is served from it and cut to the requested radius. Other settings for the same field
  replace the file. Other files in the directory are ignored.
- **Files are ECSV** (astropy's text table format) with the epoch, cone, `max_mag` and `max_stars` in the
  header; `load_reference_file(path)` reads them. A missing proper motion is `nan`, not 0.

## How it works

The **engine** is `starmatch/engine.py`. It matches two star lists in pixels and returns an astropy WCS (SIP);
`match` uses it directly, `match_sky` first moves the catalogue to the epoch and projects it onto the tangent plane
(TAN), so that the engine sees pixels, then fits the sky WCS (TAN-SIP, tangent point at the field centre) on the
engine's pairs. In short:

1. **Star patterns.** A star is described by its 8 brightest neighbours within a circle, in the frame of an axis to
   its brightest neighbour (projections on the axis and on the normal, in axis lengths). A pattern does not depend on
   shift, rotation or scale; a mirror image changes one sign. Circles from half the field side down to 1/6 of it; both
   lists cut to the same number of stars per unit area, i.e. about the same magnitude limit whatever the band.

   ![reference](./docs/img/A1.png "reference") ![field](./docs/img/B1.png "field")

2. **Candidates.** Each field pattern is compared with the reference patterns of the right scale; an element agrees if
   both projections match within 3 % of the axis, allowing one swapped or missing neighbour. Two or three agreeing
   elements make the stars of the two patterns candidate pairs.
3. **Consensus.** Every two candidates give a similarity model (shift, rotation, scale); models of the wrong scale
   are dropped; the model most candidates agree with wins. Correct candidates all give the same model, wrong ones
   random models. Both parities are tried in one pass.
4. **Refinement.** All stars are paired with their nearest neighbour under the model, a SIP polynomial of order 1–4
   (chosen by leave-one-out validation) is fitted with 3σ clipping, and this repeats until the pairs stop changing.
   At least 6 pairs are needed, otherwise `MatchError`.

An unknown pixel scale is searched over a grid of scales (steps of 1.2×). Details, settings and their reasons:
[docs/ALGORITHM.md](docs/ALGORITHM.md); measurements: [docs/BENCHMARKS.md](docs/BENCHMARKS.md); step by step with
plots: [engine_step_by_step.ipynb](examples/notebooks/engine_step_by_step.ipynb). The history of the code, the older
engines and how this one was written by the authors with Claude (Claude Code): [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

**Speed** (laptop): 17 ms (SOFI ↔ HAWK-I, 443 pairs), 29 ms (two SOFI images, 859 pairs), 62 ms (SMC K ↔ K, 1422
pairs); an unknown pixel scale 50–500 ms.

### Units and conventions

- `rms` is the 2D rms, √(mean(dx² + dy²)), in reference pixels (`match`) or arcsec (`match_sky`).
- Pixels follow the FITS/daophot convention (the centre of the first pixel is 1): `wcs.all_pix2world(x, y, 1)`.
- `MatchResult.rotation` (`match_sky`) is the position angle of the +y pixel axis, east of north (0 = north up).
  `flipped=False` is the usual orientation as seen from the ground: east is counter-clockwise from
  north, i.e. east is left when north is up.

### Limits (measured)

- The pixel scale must be known to about ±5 %, or searched (`pixscale=None`).
- Synthetic fields (20 cases × 23 scenarios, known scale): 423 of 460 solved, no wrong model; not solved: overlap
  ≤ 10 % of the field (see [Settings for unusual data](#settings-for-unusual-data)), a pixel scale more than 5 % off,
  some fields with ≈12 stars. Real data (crops, few stars, partial overlap, Gaia-like references): 305 of 340, no
  wrong model. No false match on unrelated fields in any test since the refinement was added.
- Few stars: from ≈15 stars nearly always; 8–12 stars mostly with a known scale, often not with an unknown one.
- Slow: a small field in a large dense reference (minutes), an unknown scale with thousands of stars.

## Tests

```console
pip install -e ".[dev]"
pytest
```

90 tests (~15 s) cover:
- **the engine:** `field_to_reference` against astropy, exact fits of order 1–4, pair finding against brute force,
  the leave-one-out choice (radial distortion → 3rd order, < 30 pairs → linear);
- **two pixel lists:** synthetic transformations, unrelated fields (must fail), the 3 real pairs in `examples/data/`
  (orders 2, 3, 4; also mirrored), a small field, the automatic pixel scale;
- **astrometry:** synthetic sky images (all orientations and both parities, proper motions, distortion, few stars,
  unrelated catalogues), FS001 against Gaia (compared with the 2024 prototype: all 15 of its pairs found, plus 4
  more), the sky WCS against astropy;
- **catalogues:** ECSV files, VizieR queries and errors (simulated server), the star limit, the cone cache, offline
  mode;
- **files and CLI:** daophot readers, `.wcs` round trip, the command line;
- `tests/test_engine_back.py`: the previous engine (removed with it).

## Repository layout

```
starmatch/         engine.py (the algorithm), core.py (match, match_sky, TAN projection), io.py (star files, .wcs,
                   get_reference), cli.py
tests/             pytest
examples/data/     daophot files: FS001 (+ Gaia catalogue), FS114, SOFI J/K pairs, HAWKI chip 3
examples/notebooks/starmatch_examples.ipynb    usage: astrometry, pixel lists, more cases
examples/notebooks/engine_step_by_step.ipynb   the engine step by step, with plots
docs/              ALGORITHM.md (the engine), MODEL.md (the WCS/SIP model), BENCHMARKS.md (measurements),
                   DEVELOPMENT.md (history, older engines, engine comparison), ROADMAP.md (open work); img/
research/          benchmark and experiment scripts behind docs/BENCHMARKS.md and docs/DEVELOPMENT.md
```

## Changes

### 0.4.0 (2026-12-18)
Since 0.3.0 the engine, the result and most of the API changed; how and why: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

- **New engine** `starmatch/engine.py` (patterns oriented on the brightest neighbour, consensus, refinement with SIP
  order 1–4 by leave-one-out, both parities in one pass, unknown pixel scale). `match` and `match_sky` take only
  `pixscale` (and `epoch`); unusual data: settings of `engine.StarMatch`.
- **The result is an astropy WCS** with SIP distortion ([docs/MODEL.md](docs/MODEL.md)): `match` field px → reference
  px (`'X-SIP'`), `match_sky` → RA, Dec (`RA---TAN-SIP`, `CRPIX` at the field centre). One `MatchResult` for both
  (`wcs, n, rms, order, scale, rotation, flipped, pairs, field_idx, reference_idx, engine`; `match_sky`: `catalog`).
  Files: `save_wcs`/`load_wcs` (text FITS header); CLI `-o` writes `<field>.wcs`.
- **Star lists are astropy `Table`s**; files are read by `load_field_file`, `load_reference_file`
  (`load_daophot_file`: all `.ap` apertures, `sky`, `chi`, `sharp`); `match`/`match_sky` take tables, not paths.
- **`get_reference(ra, dec, radius)`**: Gaia DR3 through astroquery (VizieR mirrors, then the ESA archive), a cache
  of cones (ECSV) in one directory; RA/Dec in any format (`ra2deg`, `dec2deg`). astropy and astroquery are required.
- CLI: `starmatch sky`, `starmatch pix`, `starmatch catalog`.
- **Removed:** `.xytr`/`.radec` files and `XYTransform`/`SkyTransform`, `SkyMatchResult`, engine options of
  `match`/`match_sky`/CLI (`tol`, `nb_use`, `order`, `method`, `flip`, …), `read_fits_header`/`--fits` (read the
  header with astropy and pass the values), `load_catalog`, `get_catalog`, the legacy `StarMatch` class and readers,
  `transform.py`, the FitsView examples and the `gui` extra (starmatch will be used from FitsView itself).
  `engine_back.py` (the previous engine) and `starmatch_lib.py` (the 2023 original) are still in the package; they
  go after 0.4.0.

### 0.3.0
- **Astrometry against Gaia** (`match_sky`, `starmatch sky`). This ports the 2024 prototype to the
  new engine and adds:
  - proper TAN projection;
  - proper motions with the cos δ factor;
  - automatic parity;
  - FITS WCS output (TAN / TAN-SIP with inverse);
  - Gaia download (`starmatch gaia`);
  - `read_fits_header`.
- `axis_stars`: the feature axis can be one of several brightest neighbours. This replaces
  `max_asterism_rotation` from the prototype.
- Automatic `starratio` from the covered areas: small images in large catalogues now match
  reliably.
- **Triangles for few stars** (`method`): with ~12 image stars the success rate rose from 60% to
  98%. The significance test now uses leave-one-out residuals and a chance level limited to the
  field area.
- Linear transformation for fewer than 30 pairs (`order`). `flip` for mirrored pixel lists.

### 0.2.0
- Deterministic **consensus** instead of random triangles, **refinement** on all stars, and a
  significance test.
- `match()` with `MatchResult`, ~5× faster, ~7× more accurate.

### 0.1.0
- Installable package, CLI, notebook, tests. Bug fixes: magnitudes sorted as text in the CLI, and
  the wrong star in the second triangle pass.

## ToDo

See [docs/ROADMAP.md](docs/ROADMAP.md).
