# StarMatch – roadmap

Open work, in order of expected gain (updated 2026-12-18). Done items and their history: [DEVELOPMENT.md](DEVELOPMENT.md).

## Usage

1. **Astrometry of an image in one call** – the biggest gain in everyday use: pixel scale, RA/Dec and DATE-OBS from
   the FITS header → Gaia (`get_reference`, cached) → `match_sky` → the WCS written into the image header. The
   library itself takes values, not headers: this belongs to the caller (e.g.
   FitsView) or a thin helper; instrument pixel scales when the header has none (SOFI, HAWKI, OCM telescopes).
2. **Magnitudes in the verification:** reject pairs with an outlying magnitude difference (dense fields) and report
   the photometric zero point against Gaia with its scatter.
3. **Loaders:** column names (not only numbers) in `columns`; keep `NX`, `NY` of daophot files; filter by
   `chi`/`sharp` before matching (the brightest SMC24 star has chi = 23); write `.mch` for DAOMASTER/ALLFRAME.
4. **WCS:** the inverse SIP polynomials `AP`, `BP` (fitted on a grid) if a program needs them; astropy does not.

## Engine

From [BENCHMARKS.md](BENCHMARKS.md#open):

- unknown pixel scale: speed (patterns recomputed for every scale), memory of `star_patterns` with thousands of
  stars (a full centres × stars matrix; neighbours from the 3 × 3 cells around a centre), `min_model` with 8–12 stars;
- a small field in a large dense reference with a known scale: minutes;
- bright spurious objects among the `n_field` brightest field stars;
- the axis lost at the field edge: several axes per reference centre; elements shifted by more than one: comparison
  without order;
- a significance test again if many hypotheses are tried at once (blind search over a large sky area, tiles).

## Fit

- Weights from the photometric position errors (`.ap` files have them) and a robust estimator (Huber) instead of hard
  3σ clipping.
- Covariance of the coefficients → positional uncertainty across the field.
- Joint solution of many exposures (like SCAMP) – mosaics, time series; only if needed.

## astropy / ecosystem

- Input: photutils tables (`xcentroid`, `ycentroid`, `flux` → mag), `SkyCoord` as the catalogue, `Time` as the epoch.
- Diagnostics: a plot of the matched stars and residuals (matplotlib optional).

## Still to verify on real data

- Dense fields (CEP02 in the LMC, SMC24) and HAWKI against Gaia:
  `starmatch catalog 73.06542 -70.24203 --radius 5 --mag 20 -o CEP02_gaia.ecsv`,
  `starmatch catalog 10.08842 -73.45550 --radius 5 --mag 20 -o SMC24_gaia.ecsv`.
- A real globular cluster (saturated giants in the core were not simulated).

## Before any publication

The components are known: local oriented star patterns (grid algorithm, Padgett & Kreutz-Delgado 1997, star
trackers), triangles (Groth 1986; Valdes et al. 1995 / FOCAS; DAOMATCH; astroalign), consensus / geometric voting
(RANSAC), quads + geometric hashing (astrometry.net, Lang et al. 2010). The combination – patterns oriented on the
*brightest* neighbour with a ±1 tolerance in the brightness order, depth matched by star density, the known scale used
to prune models, both parities in one pass – is sensible and probably uncommon. A technical / instrument paper with a
benchmark against astroalign, twirl and astrometry.net fits better than a claim of a new algorithm. Do a literature
check first.
