# How starmatch was developed

The history of the code, the three engines it went through, and how the current one was written – by the authors
with Claude (Claude Code, Anthropic's coding assistant). The older engines are not in the package any more; this
document is what remains of them. To run them, check out commit `3fc4fe8` (version 0.4.0, branch `developement`):
`git checkout 3fc4fe8`, then `starmatch/starmatch_lib.py`, `starmatch/engine_back.py` and
`research/compare_engines.py` are there.

What the current engine does and why its settings are what they are: [ALGORITHM.md](ALGORITHM.md),
[BENCHMARKS.md](BENCHMARKS.md), [MODEL.md](MODEL.md).

## Timeline

| when | what | who |
|---|---|---|
| 2022-12 – 2023-01 | `starmatch_lib.py`: the original engine (local features, random triangles, polynomial of order 2), `starmatch_cl.py`, FitsView viewers | Marek Gorski, Dominika Switlik |
| 2024 | a prototype of astrometry against Gaia on top of it (FS001) | the authors |
| 2026-11-25 | 0.1–0.3 in one go: an installable package, tests, CLI; the engine rewritten (consensus instead of random triangles, refinement on all stars, significance test), astrometry against Gaia (`match_sky`, TAN, proper motions, FITS WCS) ported from the authors' 2024 prototype, triangles for few stars | code by Claude; the direction (RA/Dec as the main use, ergonomics and speed over universality) and the triangles for few stars from the authors |
| 2026-11-26 | polynomial order 1–4 by leave-one-out, automatic pixel scale | code by Claude, items chosen by the authors |
| 2026-12-01 – 12-03 | branch `research/statistics`: statistics of the method for a possible paper; scale pyramid, reference tiles; the engine moved to its own module (later `engine_back.py`) | the study, the pyramid and the brightness paths proposed by the authors; code, experiments and tiles by Claude |
| 2026-12-03 – 12-09 | star lists as astropy `Table`s; Gaia download and cache rewritten by the authors as `get_reference` (astroquery), small explicit loaders (`load_field_file`, `load_reference_file`) | the authors, Claude reviewing |
| 2026-12-10 | `starmatch_lib.py` restored from git as the base of a new engine; the current engine renamed `engine_back.py` | |
| 2026-12-11 – 12-16 | `engine.py`: the new engine, written by the authors step by step (patterns, consensus, unknown scale, mirror); benchmarks in `research/` | the authors, Claude explaining and measuring |
| 2026-12-18 | refinement in `engine.py` (SIP model, leave-one-out order), the result is an astropy WCS; `core.py` switched to `engine.py`; `.xytr`/`.radec` replaced by FITS WCS text files | refinement by the authors, the connection to the package by Claude |

## The original engine (`starmatch_lib.py`, 2023)

One class, `StarMatch`, with the lists set as attributes (`sm.ref_xr = ...`) and `go()`:

1. **projectionMatch.** Both lists sorted by magnitude; the `nb_use` (200) brightest reference stars and
   `nb_use · fieldStarsRatio` field stars (the ratio given by the user, e.g. HAWKI/SOFI 0.58). Feature radius from the
   density: about `nbStarsRadius` (10) neighbours. For the brightest 25 % of the stars a *local feature*: the
   neighbours in brightness order, projected on the direction to the brightest neighbour and on its normal, divided by
   its distance (`find_projection`). Every reference feature is compared with every field feature
   (`check_starlist`): element k agrees if both projections differ by less than `starlist_error` (0.05) from element
   k, k+1 or k−1 of the other feature, weighted by n − k; the best field feature above `min_score` (0.3) gives a
   candidate pair.
2. **trianglesMatch.** Every candidate with two random other candidates forms a triangle in both lists; equal angles
   (within 0.01 rad) confirm it. The rejected ones get a second chance against confirmed pairs.
3. **findtrans.** A polynomial of order 2 (6 coefficients) in both directions by least squares on the confirmed pairs.

Everything later kept the core idea: **a star described by its neighbours in the frame of its brightest neighbour,
with a ±1 tolerance in the brightness order.** That is what makes the method work with a different band, depth and
zero point.

What was missing or wrong (found when the code was packaged and when it was restored in December 2026): no
verification (a model is returned whatever the candidates); unseeded `random`, so two runs can differ; with fewer than
`nb_use` stars the "USING ALL STARS" branch slices with a float and crashes; the second triangle pass mixes indices
(`field_match_x[i1]` instead of the failed list); isolated stars (no neighbour) score 1; `findtrans` checks the number
of input stars, not of pairs; `numpy.float` and `numpy.matrix` (removed or deprecated in today's numpy); the pixel
scale and the star ratio have to be given by hand; no mirror.

## `engine_back.py` (Claude with the authors, November – December 2026)

Coded by Claude from the original, first as a complete pipeline in one go (0.1–0.3), then extended during the
statistical study (branch `research/statistics`). The authors set the direction and proposed several of its parts
(below). The steps:

```
          ┌──────────── scale pyramid: 10 → 40 → 160 → 640 field stars ────────────┐
 lists →  │ 1 selection → 2 features → 3 candidates → 4 consensus → 5 refine + test │ → 7 final fit
          └───────────────────────────────┬─────────────────────────────────────────┘
                                          │ nothing accepted
                                 6 triangles (few stars)
                                          │ nothing accepted, field < 1/8 of the reference
                                 0 reference tiles (steps 1–6 per tile, stricter test)
```

1. **Selection:** the same number of brightest stars per unit area in both lists (equal depth whatever the band).
2. **Features** as in the original (up to 32 neighbours), for 25 % of the stars (at least 100); the radius from the
   density (≈10 neighbours). **Scale pyramid:** first 10 field stars (features over the whole image), then 4× more
   stars and 2× smaller features until something is accepted.
3. **Candidates:** the weighted score of the original (> 0.3, tolerance 0.05); each reference feature takes its best
   field feature.
4. **Consensus** (replaces the random triangles): every two candidates give a similarity model; models whose scale
   differs from `pixscale` by more than 3 % are dropped; the model most candidates agree with (within 3 px) wins.
5. **Refinement and significance test:** nearest-neighbour pairs of all stars, polynomial fit, 3σ clipping, until the
   pairs stop changing; accepted only if the close pairs (leave-one-out residuals < `tol`/3) exceed the chance level
   (the solution shifted by 10·`tol` in 8 directions): ≥ 6 pairs and 5σ.
6. **Triangles** of the 25 brightest field stars, if no pyramid level is accepted.
0. **Reference tiles** (side 2×, step 1× the field) for a field smaller than 1/8 of the reference, with a stricter
   test (≥ 10 pairs, 7σ).
7. **Final fit:** order 1–4 by leave-one-out (the lowest within 2 % of the best, ≥ 5 pairs per coefficient), both
   directions. Unknown pixel scale: steps 2–4 on hypotheses every 1.2×, scale tolerance ±12.5 %. Mirror: a second run
   on the mirrored reference.

### What the statistical study found (still valid for `engine.py`)

These measurements (December 2026, `research/exp_*.py`, `calib_weights.py`, `benchmark.py`) are the reasons behind
the pattern design that `engine.py` kept:

- **Why the brightest neighbour as the axis.** With a luminosity function N(<m) ∝ 10^(αm) the gap between the i-th
  and (i+1)-th brightest neighbour is on average 1/(i·α·ln 10) mag, independent of depth and of the number of
  neighbours: the top of the brightness order is stable, the bottom is noise. Measured: the brightest neighbour is the
  same star in 95–96 % of cases in the same band and in 78 % for J vs K (theory 93–98 %; colour differences are not
  Gaussian).
- **Alternatives rejected:** the nearest neighbour as the axis (purer candidates but fewer, and it depends on depth);
  the nearest *brighter* star (scale-free, fewer correct candidates); brightness paths (errors multiply along the
  path; only trees with alternatives and gap-tolerant comparison come close, at a much higher complexity).
- **Agreement statistics:** a pattern element agrees in ≈80 % of true pairs and in ≈1 % of random ones, nearly
  independently of its rank, so 3–4 agreeing elements already exclude chance. Weights from the likelihood ratio,
  sequence alignment (weighted longest common subsequence), two axes and a Poisson chance level all came within ±2 %
  of the plain rule (640–650 of 780 hard cases).
- **Neighbours per pattern:** 5–10 best (171 and 170 of 210 hard cases), 20 → 164, 40 → 150; large patterns break at
  the field edge (overlap 10 %: 70 % → 17 %).
- **Equal depth by equal density:** a reference 4× and 10× shallower than the field (Gaia against deep K) does not
  change the number of correct candidates.
- **Synthetic globular cluster** (Plummer, 20 000–60 000 stars, seeing-dependent blends): 24 of 24 solved – the
  intermediate zone gives enough candidates. A real cluster was never tested.

### Earlier comparison with astroalign (0.3, November 2026)

| | starmatch 0.3 | astroalign 2.6 |
|---|---|---|
| solved (17 synthetic scenarios × 10 + real pairs) | 170 / 170 | 139 / 170 |
| typical error | 0.02–0.1 px | 0.05–0.2 px |
| time | 10–35 ms | ≈100 ms (up to 1.2 s) |
| false matches (60 unrelated fields) | 0 | 0 |

astroalign fails with a different pixel scale and a small field in a large reference, and with distortion
(similarity only); its advantage is that it needs no pixel scale. A comparison with twirl was not finished (numba
did not install).

## `engine.py` (the authors with Claude, December 2026)

Written from `starmatch_lib.py` in its shape (a `StarMatch` class, the authors' names, settings as attributes) but
with the verification of `engine_back`. How it differs from `engine_back.py`:

| | `engine_back.py` | `engine.py` |
|---|---|---|
| organisation | functions, a `Params` dataclass, 13 module constants | a `StarMatch` class, settings as attributes |
| stars used | scale pyramid 10 → 640 field stars | the 20 brightest field stars as centres; depth per pattern scale (≈30 stars per circle) |
| pattern radius | from the density, one per level | the field half side / 1, 2, 3 (`pattern_scale`) |
| reference centres | 25 % of the stars, at least 100 | ≤ 30 stars: the brightest; more: the 5 brightest of windows every radius (automatic) |
| pattern | up to 32 neighbours | 8 neighbours |
| comparison | weighted score > 0.3, tolerance 0.05 | count of agreeing elements ≥ 2 (≤ 25 stars) or 3, tolerance 0.03; axis-length ratio checked first |
| direction | each reference feature takes its best field feature | each field pattern takes its best reference pattern; stops at 10 candidates |
| candidate pairs | the two centres | the centres, the axis stars and every agreeing neighbour |
| mirror | a second run if the first fails | both parities in one pass (sign of `axis1`), more pairs win |
| unknown scale | grid ×1.2, tolerance ±12.5 %, stricter acceptance | the same grid, first hypothesis with ≥ 6 agreeing candidates |
| refinement | polynomial in our own term order, significance test | SIP (astropy WCS), no significance test (it decided nothing) |
| fallbacks | triangles, reference tiles | none (not needed in the benchmarks; tiles may come back for blind search) |
| result | `MatchResult` with two polynomials | an astropy WCS |
| code lines (without blank and comment lines) | 668 | 379 |

### How it was written

`engine_back.py`: Claude wrote the code, top-down, with every stage it expected to need, in dense vectorised numpy
(3-D broadcasting, sampling, chunks) and with many settings; measurements came afterwards and mostly tuned the
settings. The authors steered it and proposed several parts:

- RA/Dec against Gaia as the main use, porting their 2024 prototype; ergonomics and speed over universality ("we
  usually know the pixel scale");
- triangles as the fallback for few stars (2026-11-25);
- the statistical study itself, on the rule that every change be a single, understandable solution justified by a
  concrete statistic (2026-12-01);
- the **scale pyramid**: start from patterns over the whole image and go down, with the pattern scale shrinking
  with the level (2026-12-01);
- **brightness paths** (from the brightest star down, with halving radii) – tested and rejected, see above;
- the concern that a HAWK-I image is matched against a much shallower Gaia, so the method may not assume equal depth
  (→ the nearest neighbour rejected as the axis, equal depth by equal density checked);
- the globular cluster question (→ the synthetic cluster test) and the zb08 timing scenarios;
- the engine kept apart from the helpers and described step by step; on 2026-12-10 the authors found the code
  unreadable and had it simplified to their style (Tables, plain numbers instead of complex ones, no diagnostics
  dicts), the `flip` and `ra0`/`dec0` arguments removed.

`engine.py`: the authors wrote every function. Claude said what to type and where, explained, reviewed after each
change ("zobacz") and measured; edits by Claude, when asked, are marked `# claude` in the code. New ideas were tried
in `research/` first and moved into the engine only after a benchmark. The refinement was written the same way
(2026-12-18): the authors chose the model (SIP from the start, files as FITS WCS headers, `CRPIX` at the field
centre) after Claude had explained what the WCS and SIP values are, then typed the steps one by one.

What the authors insisted on, and why:

- **Understanding every line.** Constructs the authors did not follow were replaced, not accepted: the 3-D comparison
  of all field features at once became one field pattern against all reference patterns (2-D); a `meshgrid` of window
  offsets was rejected as "too much contrivance"; `-1` / `nan` padding, `np.flatnonzero` and broadcasting were
  explained on small examples first. The code is the authors' to maintain and to describe in a paper.
- **No new dependency.** A KD-tree from scipy (as fast as anything tried) was refused; numpy only.
- **Consistency with what exists.** The vectorised `star_patterns` returns a list of dicts like `star_pattern`; old
  functions stayed until the new ones were proven identical.
- **Settings the user does not have to remember.** The reference mode and `min_score` follow from the number of
  stars, overridable by hand.
- **Fair measurements.** Total and mean time, not only the median; times compared only where both engines succeed;
  no tuning for pathological cases.
- **Simple ideas over clever ones.** With several stars per window the authors saw that windows every half radius are
  no longer needed: windows every radius made the engine twice as fast with the same results – a gain the analysis
  had not suggested.
- **Checking claims, removing what does not earn its place.** When Claude said that summing three agreement masks
  counts some elements twice, the authors asked whether it matters: 23 of 37 970 elements, no decision changed. The
  significance test of `engine_back` was rewritten for `engine.py`, measured – no false match with or without it in
  630 trials – and removed. The χ² / F-test for the polynomial order was considered and leave-one-out kept.

### Who did what

For `engine.py` the algorithm, the key ideas and the decisions were the authors' – the largest gains came from
several stars per window, windows every radius, field windows for small overlaps and checking both parities in one
pass. For `engine_back.py` the code was Claude's and part of the ideas the authors' (above). Claude's part:
benchmarks and diagnostics, checking that every rewrite left the results unchanged, finding bugs, explaining numpy
and astropy WCS, connecting the engine to the package, and the documentation.

Claude was wrong at times, and the measurements or the authors' doubts caught it: a dropped condition in the first
vectorised comparison (10 of 520 cases differed); an expected speed-up that did not come (the scale filter had to go
before the comparison); the conclusion that field windows do not help, from a badly set-up test (too few stars per
window, too coarse scales); a pair radius in the smaller of two pixel scales, which cut the HAWKI → SOFI pairs at 1σ
of their errors.

### Working conventions (for whoever continues)

- Step by step: one change, the authors look ("zobacz"), then the next; a plan first, then work after "rób".
- Functions the authors wrote are theirs: Claude edits them only when asked, marking every change `# claude`; a
  function marked `# mg ok - nie modyfikowac claudem` is finished.
- Compact, readable numpy; no scipy; short comments in the code, explanations in `docs/`.
- The authors make every commit; Claude never commits or stashes.
- A result that contradicts intuition: check the test set-up before accepting it.

## The three engines on the same cases (2026-12-18)

`research/compare_engines.py`: each engine end to end, as it would be used; a known pixel scale (and an unknown
one for the two newer engines).
`lib` = `starmatch_lib.py` (`pixscale`, `fieldStarsRatio` = field / reference area, defaults otherwise; it has no
verification, so any model it returns counts); `back` = `engine_back.run` with the mirror tried as the old
`core.match` did; `engine` = `engine.StarMatch(...).run()`. A model is correct if the true pairs lie (median) within
2 + 3·pixscale reference px of it; *error* is that median for the correct models (reference px).

**Synthetic, known pixel scale** (20 cases per scenario, research/synthetic.py; cell: correct / wrong / no model; error [reference px]; median time; `*`: crashes included in "no model"):

| scenario | `starmatch_lib` (2023) | `engine_back` | `engine.py` |
|---|---|---|---|
| 1 few stars | 0 / 0 / 20*; -; 0 ms | 17 / 0 / 3; 0.41; 9 ms | 19 / 0 / 1; 0.44; 6 ms |
| 2 normal density | 17 / 3 / 0; 0.69; 103 ms | 20 / 0 / 0; 0.51; 15 ms | 20 / 0 / 0; 0.51; 16 ms |
| 3 many stars | 18 / 1 / 1; 0.75; 127 ms | 20 / 0 / 0; 0.69; 58 ms | 20 / 0 / 0; 0.69; 63 ms |
| 4 few, ref 10x | 0 / 0 / 20*; -; 0 ms | 12 / 0 / 8; 0.48; 41 ms | 17 / 0 / 3; 0.47; 10 ms |
| 5 normal, ref 10x | 4 / 8 / 8; 0.96; 49 ms | 20 / 0 / 0; 0.47; 14 ms | 20 / 0 / 0; 0.47; 15 ms |
| 6 many, ref 10x | 2 / 9 / 9; 1.00; 97 ms | 20 / 0 / 0; 0.58; 68 ms | 20 / 0 / 0; 0.58; 81 ms |
| 7 cluster in field | 20 / 0 / 0; 0.67; 109 ms | 20 / 0 / 0; 0.48; 16 ms | 20 / 0 / 0; 0.48; 14 ms |
| 8 cluster outside field | 0 / 0 / 20; -; 172 ms | 15 / 0 / 5; 0.50; 28 ms | 20 / 0 / 0; 0.52; 17 ms |
| 9 coverage 50% | 5 / 4 / 11; 1.43; 104 ms | 20 / 0 / 0; 0.57; 15 ms | 20 / 0 / 0; 0.55; 16 ms |
| 10 coverage 25% | 0 / 1 / 19; -; 102 ms | 20 / 0 / 0; 0.54; 21 ms | 20 / 0 / 0; 0.51; 28 ms |
| 11 coverage 10% | 0 / 0 / 20; -; 100 ms | 8 / 0 / 12; 0.56; 351 ms | 7 / 0 / 13; 0.45; 23 ms |
| 12 shallow ref -3 mag | 0 / 0 / 20*; -; 1 ms | 20 / 0 / 0; 0.53; 9 ms | 20 / 0 / 0; 0.51; 8 ms |
| 13 deep ref +2 mag | 19 / 1 / 0; 0.41; 108 ms | 20 / 0 / 0; 0.34; 16 ms | 20 / 0 / 0; 0.34; 16 ms |
| 14 other band | 15 / 3 / 2; 0.64; 107 ms | 20 / 0 / 0; 0.51; 14 ms | 20 / 0 / 0; 0.51; 16 ms |
| 15 saturated | 18 / 2 / 0; 1.07; 107 ms | 20 / 0 / 0; 0.54; 15 ms | 20 / 0 / 0; 0.54; 16 ms |
| 16 false detections 10% | 3 / 1 / 16; 0.78; 106 ms | 20 / 0 / 0; 0.59; 16 ms | 20 / 0 / 0; 0.59; 21 ms |
| 17 pixscale 1% off | 19 / 1 / 0; 0.67; 101 ms | 20 / 0 / 0; 0.49; 13 ms | 20 / 0 / 0; 0.49; 13 ms |
| 18 pixscale 3% off | 18 / 0 / 2; 0.65; 112 ms | 20 / 0 / 0; 0.51; 15 ms | 20 / 0 / 0; 0.51; 14 ms |
| 19 pixscale 6% off | 17 / 3 / 0; 0.64; 96 ms | 1 / 0 / 19; 0.44; 398 ms | 0 / 0 / 20; -; 23 ms |
| 20 distortion 0.5% | 17 / 3 / 0; 1.00; 101 ms | 20 / 0 / 0; 0.52; 15 ms | 20 / 0 / 0; 0.52; 14 ms |
| 21 holes 20% | 12 / 4 / 4; 1.24; 109 ms | 20 / 0 / 0; 0.53; 15 ms | 20 / 0 / 0; 0.54; 17 ms |
| 22 elongated 1:4 | 17 / 1 / 2; 0.71; 106 ms | 20 / 0 / 0; 0.55; 17 ms | 20 / 0 / 0; 0.56; 17 ms |
| 23a unrelated, few | 0 false, 20 crash; 1 ms | 0 false; 95 ms | 0 false; 7 ms |
| 23b unrelated, normal | 0 false; 123 ms | 0 false; 536 ms | 0 false; 29 ms |
| 23c unrelated, many | 0 false; 127 ms | 0 false; 629 ms | 0 false; 25 ms |
| 24 mirror | 0 / 0 / 20; -; 104 ms | 20 / 0 / 0; 0.53; 123 ms | 20 / 0 / 0; 0.53; 12 ms |
| **all related** | **221 / 45 / 194*; 0.74; 102 ms** | **413 / 0 / 47; 0.52; 16 ms** | **423 / 0 / 37; 0.51; 16 ms** |

Totals: `starmatch_lib` 42.3 s (mean 92 ms per case), `engine_back` 28.7 s (62 ms), `engine.py` 9.9 s (22 ms).

**Real data, known pixel scale** (SOFI J–J, SOFI J – HAWK-I K, SMC K–K, FS001 J – Gaia G only in "full"; 10 trials per pair, random rotation; truth from the full `engine.py` solution; research/real_data.py scenarios):

| scenario | `starmatch_lib` (2023) | `engine_back` | `engine.py` |
|---|---|---|---|
| full | 30 / 0 / 10*; 0.24; 36 ms | 40 / 0 / 0; 0.16; 28 ms | 40 / 0 / 0; 0.16; 28 ms |
| crop 1/16 | 0 / 1 / 29; -; 33 ms | 30 / 0 / 0; 0.17; 19 ms | 30 / 0 / 0; 0.17; 33 ms |
| crop 1/36 | 0 / 1 / 29; -; 37 ms | 30 / 0 / 0; 0.16; 853 ms | 30 / 0 / 0; 0.16; 69 ms |
| 15 stars | 0 / 0 / 30*; -; 29 ms | 30 / 0 / 0; 0.09; 11 ms | 30 / 0 / 0; 0.09; 13 ms |
| 10 stars | 0 / 0 / 30*; -; 1 ms | 29 / 0 / 1; 0.09; 13 ms | 28 / 0 / 2; 0.09; 57 ms |
| 8 stars | 0 / 0 / 30*; -; 1 ms | 23 / 0 / 7; 0.08; 41 ms | 29 / 0 / 1; 0.09; 75 ms |
| overlap 50% | 25 / 3 / 2; 0.30; 33 ms | 30 / 0 / 0; 0.18; 16 ms | 30 / 0 / 0; 0.18; 14 ms |
| overlap 25% | 8 / 7 / 15; 0.16; 32 ms | 30 / 0 / 0; 0.15; 15 ms | 26 / 0 / 4; 0.16; 14 ms |
| overlap 10% | 0 / 0 / 30; -; 32 ms | 23 / 0 / 7; 0.19; 23 ms | 9 / 0 / 21; 0.21; 8 ms |
| Gaia-like | 27 / 3 / 0; 0.21; 34 ms | 30 / 0 / 0; 0.13; 16 ms | 30 / 0 / 0; 0.13; 17 ms |
| Gaia-like 12 stars | 0 / 1 / 29*; -; 1 ms | 26 / 0 / 4; 0.13; 10 ms | 23 / 0 / 7; 0.11; 15 ms |
| **all** | **90 / 16 / 234*; 0.24; 32 ms** | **321 / 0 / 19; 0.14; 17 ms** | **305 / 0 / 35; 0.14; 22 ms** |
| unrelated (130 cases) | 0 false, 41 crash; 29 ms | 0 false; 1287 ms | 0 false; 53 ms |

**Synthetic, unknown pixel scale** (10 cases per scenario; `starmatch_lib` cannot search the scale):

| scenario | `engine_back` | `engine.py` |
|---|---|---|
| 1 few stars | 5 / 0 / 5; 0.37; 325 ms | 8 / 0 / 2; 0.38; 69 ms |
| 2 normal density | 10 / 0 / 0; 0.51; 189 ms | 10 / 0 / 0; 0.51; 152 ms |
| 3 many stars | 10 / 0 / 0; 0.71; 424 ms | 10 / 0 / 0; 0.71; 261 ms |
| 4 few, ref 10x | 1 / 0 / 9; 0.25; 456 ms | 5 / 0 / 5; 0.52; 72 ms |
| 5 normal, ref 10x | 10 / 0 / 0; 0.47; 180 ms | 10 / 0 / 0; 0.47; 180 ms |
| 6 many, ref 10x | 10 / 0 / 0; 0.57; 210 ms | 10 / 0 / 0; 0.57; 223 ms |
| 7 cluster in field | 10 / 0 / 0; 0.47; 265 ms | 10 / 0 / 0; 0.47; 90 ms |
| 8 cluster outside field | 1 / 0 / 9; 0.46; 6215 ms | 10 / 0 / 0; 0.52; 83 ms |
| 9 coverage 50% | 10 / 0 / 0; 0.49; 106 ms | 10 / 0 / 0; 0.48; 99 ms |
| 10 coverage 25% | 4 / 0 / 6; 0.53; 2804 ms | 9 / 0 / 1; 0.52; 196 ms |
| 11 coverage 10% | 0 / 0 / 10; -; 4139 ms | 4 / 0 / 6; 0.53; 551 ms |
| 12 shallow ref -3 mag | 10 / 0 / 0; 0.54; 70 ms | 10 / 0 / 0; 0.54; 74 ms |
| 13 deep ref +2 mag | 10 / 0 / 0; 0.30; 191 ms | 10 / 0 / 0; 0.30; 169 ms |
| 14 other band | 10 / 0 / 0; 0.48; 178 ms | 10 / 0 / 0; 0.47; 141 ms |
| 15 saturated | 10 / 0 / 0; 0.54; 226 ms | 10 / 0 / 0; 0.54; 239 ms |
| 16 false detections 10% | 10 / 0 / 0; 0.58; 159 ms | 10 / 0 / 0; 0.58; 140 ms |
| 17 pixscale 1% off | 10 / 0 / 0; 0.53; 129 ms | 10 / 0 / 0; 0.53; 114 ms |
| 18 pixscale 3% off | 10 / 0 / 0; 0.51; 131 ms | 10 / 0 / 0; 0.51; 106 ms |
| 19 pixscale 6% off | 10 / 0 / 0; 0.53; 106 ms | 10 / 0 / 0; 0.53; 80 ms |
| 20 distortion 0.5% | 10 / 0 / 0; 0.53; 100 ms | 10 / 0 / 0; 0.52; 86 ms |
| 21 holes 20% | 10 / 0 / 0; 0.50; 96 ms | 10 / 0 / 0; 0.51; 91 ms |
| 22 elongated 1:4 | 10 / 0 / 0; 0.54; 102 ms | 10 / 0 / 0; 0.53; 55 ms |
| 23a unrelated, few | 0 false; 376 ms | 0 false; 83 ms |
| 23b unrelated, normal | 0 false; 2133 ms | 0 false; 244 ms |
| 23c unrelated, many | 0 false; 8196 ms | 0 false; 850 ms |
| 24 mirror | 10 / 0 / 0; 0.58; 79 ms | 10 / 0 / 0; 0.59; 74 ms |
| **all related** | **191 / 0 / 39; 0.52; 164 ms** | **216 / 0 / 14; 0.51; 111 ms** |

Totals: `engine_back` 173.1 s (mean 752 ms per case), `engine.py` 48.9 s (213 ms).

In short:

- **No wrong or false model from the two verified engines** in 1 030 related and 220 unrelated cases. The 2023 code
  has no verification: 61 wrong models on related fields; on unrelated fields its triangles confirm nothing, so no
  false model there either.
- **Accuracy:** `engine_back` and `engine.py` the same (the same refinement idea: all stars, clipping, leave-one-out
  order); `starmatch_lib` 1.5–2× larger errors (order 2 fitted on the feature pairs only).
- **What the 2023 code could not do:** fewer stars than `nb_use` (200) in a list – a crash (float slice index); a
  reference much larger than the field or a partial overlap (the same number of brightest stars in both lists);
  mirrored fields; an unknown scale. It has no scale filter, so a pixel scale 6 % off does not stop it (17 of 20).
- **`engine.py` against `engine_back`, synthetic:** 423 against 413 of 460 – better with few stars (19 / 17, with a
  10× reference 17 / 12) and with a cluster outside the field (20 / 15); the same median time, 3× less in total,
  because failures are cheap (unrelated fields 7–29 ms against 95–629 ms: `engine_back` then tries triangles and tiles).
  With an unknown scale 216 against 191 of 230, 3.5× faster.
- **Real data: `engine_back` is better**, 321 against 305 of 340 – partial overlaps (10 %: 23 against 9; 25 %: 30
  against 26) and 12 stars against a Gaia-like reference (26 against 23); `engine.py` is better with 8 stars (29
  against 23). `engine_back` pays with time: a crop of 1/36 853 ms against 69 ms (tiles), rejecting an unrelated field
  1.3 s against 53 ms. Small overlaps are what `scan_field` is for ([README](../README.md#settings-for-unusual-data));
  it is not a default because it costs time on ordinary fields.

## What changed in the package on the way

- **Results:** two polynomials in our own term order and own text files (`.xytr`, `.radec`) → an astropy WCS (SIP)
  and FITS header text files (`.wcs`). Any FITS software reads them.
- **Star lists:** six Python lists → own `Catalog` classes → astropy `Table`s (2026-12-03).
- **Loading:** one `load_catalog` that recognised every format (hard to read) → small explicit loaders written by the
  authors (2026-12-09).
- **Gaia:** an own TAP client, a catalogue registry and a multi-directory cache → `get_reference` on astroquery, one
  cache directory of cones (2026-12-09, the authors).
- **Settings:** many options in `match` and the CLI → none; unusual data are handled through the engine object.
- **Removed on the way:** FITS header reading (`read_fits_header`: the library takes values, reading headers is the
  caller's job), the FitsView examples (starmatch will be used from FitsView itself), `engine_back.py` and
  `starmatch_lib.py` (after this document).
