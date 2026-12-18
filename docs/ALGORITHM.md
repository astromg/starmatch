# The starmatch engine (`starmatch/engine.py`)

The engine matches two star lists in pixels and returns an astropy WCS. The rest of the package only feeds it and
uses its output:

| module | role |
|---|---|
| `engine.py` | **the algorithm** (this document): two star lists `(x, y, mag)` + approximate pixel scale → pairs + WCS |
| `core.py` | `match()`; `match_sky()`: moves the catalogue to the epoch (`at_epoch`), projects it onto the tangent plane (`radec2tan`), runs the engine, fits the sky WCS (TAN-SIP) on its pairs |
| `io.py`, `cli.py` | star files, `.wcs` files, `get_reference` (Gaia from VizieR, cache), command line |

The measurements behind every setting are in [BENCHMARKS.md](BENCHMARKS.md), the transformation model in
[MODEL.md](MODEL.md), the history and the older engines in [DEVELOPMENT.md](DEVELOPMENT.md). Step by step with plots:
[engine_step_by_step.ipynb](../examples/notebooks/engine_step_by_step.ipynb).

## Input and output

```python
from starmatch.engine import StarMatch

sm = StarMatch(field, reference, pixscale=0.368)   # Tables with x, y, mag; reference px per field px; None: searched
wcs = sm.run()                                     # astropy WCS: field px -> reference px, or None
```

- **Free:** shift, rotation, parity. The lists may differ in depth, band, zero point and coverage.
- **Pixel scale:** known to about ±5 % (`scale_tol`), or searched (`pixscale=None`).
- `run()` sorts both tables by magnitude **in place**; all star numbers (`sm.field_idx`, `sm.reference_idx`,
  patterns, candidates) are rows of the sorted `sm.field`, `sm.reference`. `match` and `match_sky` pass copies and
  give rows of the input tables.

## Steps

For each pixel scale tried (the given one, or a grid):

```
find_candidates (patterns of both lists, compared) → consensus (both parities) → refine → WCS
```

### 1. Star patterns

A **pattern** describes a star (the centre) by its neighbours inside a circle, in brightness order: the axis goes to
the brightest neighbour and sets the orientation and the unit of length; each of the next 8 neighbours becomes two
numbers, its projection on the axis (`axis0`) and on the normal (`axis1`), divided by the axis length. A pattern does
not depend on shift, rotation or scale; a mirror image changes only the sign of `axis1`. Why the brightest neighbour:
the top of the brightness order is stable whatever the band or depth ([DEVELOPMENT.md](DEVELOPMENT.md#what-the-statistical-study-found-still-valid-for-enginepy)).

- **Circle radius:** the field half side divided by `pattern_scale` (`[1, 2, 3]`): patterns from the whole field down.
- **Depth:** for each pattern scale both lists are cut to the brightest stars that put about `n_circle` (30) field
  stars in a circle (at least `n_field`, 20), the reference to the same number of stars per unit area. The same
  density of the brightest stars means about the same magnitude limit, whatever the band or the exposure.
- **Field centres:** the `n_field` (20) brightest stars (`scan_field = False`); or windows like the reference
  (`scan_field = True`, for small overlaps).
- **Reference centres** (`scan_reference`, automatic): with ≤ 30 stars the `k_reference · n_field · area ratio`
  brightest; with more, the `asterism_in_window` (5) brightest stars of windows every circle radius, so the whole
  reference is covered.

### 2. Candidates

Each field pattern is compared with every reference pattern whose axis length agrees with the pixel scale
(±`scale_tol`). Element k agrees if both projections differ by less than `tol` (0.03) from element k, k+1 or k−1 of
the other pattern – a neighbour may be missing or swapped in brightness. The best reference pattern is accepted if at
least `min_score` elements agree (automatic: 2 with ≤ 25 field stars, else 3). Its centres, axis stars and agreeing
elements become **candidate pairs**, separately for each parity (`mirror` 1 and −1). The search stops when one parity
has more than `min_candidates` (10) candidates.

### 3. Consensus

Every two candidate pairs give a similarity model `x_ref = p·(m·x) − q·y + x0`, `y_ref = q·(m·x) + p·y + y0`
(`hypot(p, q)` = scale, `atan2(q, p)` = rotation, `m` = parity). Models whose scale is outside ±`scale_tol` are
dropped; each counts the candidates it predicts within `pixel_tol` (2 field px); the model with most votes wins and is
refitted on its candidates (≥ 3, or `min_model` with an unknown scale). Both parities are tried, more pairs win
(`sm.model`).

### 4. Refinement

The model becomes a WCS in the SIP form ([MODEL.md](MODEL.md)): `CRPIX` at the field centre, `CD` from `p, q, m`,
`CRVAL` the model at `CRPIX`. Then, at least `n_refine_iter` (4) times and until the pairs stop changing:

1. all field stars → reference (`field_to_reference`), one-to-one nearest-neighbour pairs within the radius
   (`match_star_pairs`);
2. the polynomial order by leave-one-out (`choose_order`): the exact leave-one-out residuals `e/(1−h)` give the rms
   each order would have on stars not used in its fit; the lowest order within 2 % of the best wins, with at least 5
   pairs per coefficient (order 2: 30 pairs, 3: 50, 4: 75; at most `max_order`, 4);
3. fit (`fit_field_to_reference`, linear least squares), pairs beyond `clip` (3) × rms dropped, fit again;
4. radius = `clip` × rms, at least `min_r` (0.3 field px), at most the start radius `pixel_tol` in the larger of the
   two pixels.

At least `min_pairs` (6) pairs are needed, otherwise the model is rejected (with an unknown scale the next scale is
tried). `run()` then returns the WCS: `CTYPE 'X', 'Y'` for order 1, `'X-SIP', 'Y-SIP'` with `A`, `B` for order ≥ 2.

There is **no significance test**: one was written and measured, and gave no false match with or without it in 630
trials; the chance models of the consensus (3–4 pairs) fail in the refinement ([BENCHMARKS.md](BENCHMARKS.md)).

### Unknown pixel scale

`pixscale=None`: scales every `scale_step` (1.2×) over `scale_range` (0.2–5; `match`: 0.05–20), starting from 1; the
scale tolerance covers the step (±`scale_step`^½ − 1 + `scale_tol`); the first scale whose model has at least
`min_model` (6) pairs and passes the refinement wins. `match_sky` first runs in arcsec (scale range 0.05–10″/px),
then again with the reference in field pixels at the found scale.

## Settings

The defaults suit ordinary fields; change them only for unusual data ([README](../README.md#settings-for-unusual-data)).

| setting | default | meaning |
|---|---|---|
| `pixscale` | – | reference px per field px; `None`: searched over `scale_range` every `scale_step` |
| `mirror` | None | None: both parities; False: not mirrored; True: mirrored |
| `pattern_scale` | [1, 2, 3] | pattern circle = field half side / these values |
| `n_field` | 20 | brightest field stars used as centres; also the minimum depth |
| `n_circle` | 30 | depth: field stars in a pattern circle |
| `scan_field` | False | field centres from windows (small overlaps) instead of the brightest stars |
| `scan_reference` | None | reference centres: None automatic (> 30 stars: windows), True windows, False brightest |
| `asterism_in_window` | 5 | brightest stars of a window that get a pattern |
| `k_reference` | 2 | brightest mode: reference centres = `k_reference · n_field · area ratio` |
| `tol` | 0.03 | agreement of a pattern element (in axis lengths) |
| `min_score` | None | agreeing elements for a candidate; None: 2 with ≤ 25 field stars, else 3 |
| `min_candidates` | 10 | stop the search at this many candidates |
| `scale_tol` | 0.05 | tolerance of the pixel scale |
| `pixel_tol` | 2 | consensus tolerance and start radius of the refinement [field px] |
| `scale_range`, `scale_step`, `min_model` | (0.2, 5), 1.2, 6 | unknown pixel scale |
| `order`, `max_order` | None, 4 | polynomial order; None: leave-one-out up to `max_order` |
| `n_refine_iter`, `clip`, `min_r`, `min_pairs` | 4, 3.0, 0.3, 6 | refinement |

## After `run()`

- `sm.wcs`, `sm.crpix`, `sm.crval`, `sm.cd`, `sm.a`, `sm.b`, `sm.fit_order`, `sm.loo` (leave-one-out rms per order),
  `sm.rms`, `sm.field_idx`, `sm.reference_idx`;
- `sm.model`: the consensus model (`p, q, x0, y0, mirror`, its candidates);
- for the last pixel scale tried: `sm.scale`, `sm.candidates[mirror]` (`{field star: {"reference", "pattern_scale"}}`),
  `sm.matches` (the matched patterns: `mirror`, `pattern_scale`, `score`, `pairs`, both patterns),
  `sm.field_patterns[pattern_scale]`, `sm.reference_patterns[pattern_scale]` (`{centre: pattern}`).

## Limits (measured)

- Synthetic (20 cases × 23 scenarios, known scale, `research/compare_engines.py`): 423 of 460 solved, no wrong
  model, no false model on 60 unrelated fields; unknown scale 216 of 230. Not solved: overlap ≤ 10 % (use `scan_field`), pixel scale more than 5 % off (use `pixscale=None`
  or a larger `scale_tol`), some fields with ≈12 stars.
- Real data (SOFI, HAWKI, SMC, FS001–Gaia; crops, few stars, partial overlap, Gaia-like): 305 of 340, no wrong
  model; the losses are mostly overlaps of 10–25 % and 12 stars against a shallow reference.
- Few stars: from ≈15 stars nearly always; 8–12 stars mostly, with an unknown scale often not (`min_model` 6).
- Speed: 5–30 ms typical with a known scale; an unknown scale 50–500 ms, a failure tries every scale. Slow cases:
  a small field in a large dense reference (minutes), an unknown scale with thousands of stars (memory of
  `star_patterns`).
- Bright spurious objects among the 20 brightest field stars can prevent a match.
