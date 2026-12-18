# `engine.py` – benchmarks and the choice of settings (2026-12-12 – 12-18)

Measurements behind the default settings of the engine ([ALGORITHM.md](ALGORITHM.md)), mostly with a known pixel
scale. The comparison with the older engines (`starmatch_lib.py`, `engine_back.py`, both removed) and astroalign is in
[DEVELOPMENT.md](DEVELOPMENT.md); "back 1–4" below is `engine_back`'s first model, kept where it was the reference
of a decision.

## Set-up

- **Data** – `research/synthetic.py`: a simulated sky (luminosity function log N ∝ 0.3 m), a reference and a field
  observed from it. Every case has a random rotation, shift and pixel scale (log-uniform 0.2–2), position noise
  0.1 px (bright) to 1 px (faint), magnitude noise 0.05–0.3 mag, a random field zero point. Defaults: 200 field
  stars, reference area 4× the field (side 2×), field inside the reference. Fixed seeds, so every configuration
  sees the same cases.
- **Scenarios** – 1–3 few (≈12) / normal (≈200) / many (≈3000) stars, 4–6 the same with reference area 10×,
  7 cluster in the field, 8 cluster in the reference outside the field, 9–11 coverage 50 / 25 / 10 %, 12 shallow
  reference (−3 mag), 13 deep reference (+2 mag), 14 other band, 15 saturated stars, 16 10 % false detections,
  17–19 pixel scale 1 / 3 / 6 % off, 20 distortion 0.5 %, 21 holes 20 %, 22 elongated field 1:4, 23a–c unrelated
  fields (few / normal / many), 24 mirror.
- **Verdict** – a model is correct if the true pairs lie (median) within 2 + 3·pixscale reference px of it; a model
  on an unrelated field is false.
- **Engine** – benchmark-only variants in `research/engine_variants.py` (`VariantMatch`, same algorithm as
  `engine.py`, settings as attributes); until 2026-12-18 the first model only (no refinement).
- **Time** – single process, ms per case. Some earlier runs were disturbed by other programs (memory); only
  `star_count.py` was run on a quiet machine, with the better of two runs of every case.

## One parameter at a time (`research/sweep.py`, 20 cases × 22 related scenarios = 440)

Typical values: `pattern_scale [0.5, 1, 2, 3]`, `min_candidates 10`, `n_field 20`, `n_feature 8`, `tol 0.03`,
`scale_tol 0.05`, `min_score 3`, `k_reference 3`. No configuration gave a false model on the unrelated fields (0/60).

| change | windows: correct / wrong | brightest: correct / wrong | where it matters |
|---|---|---|---|
| typical values | 388 / 0 | 401 / 0 | brightest better with few stars (scen. 1: 15 → 19, 4: 8 → 15) |
| `pattern_scale [1, 2, 4]` | 393 / 0 | 405 / 0 | coverage 10 %: 7 → 11 |
| `pattern_scale [0.5, 1, 2, 4, 8]` | 395 / 0 | 406 / 0 | same; slower |
| `pattern_scale` + density scale | 398 / 0 | 406 / 0 | few stars, ref 10×; windows up to 3.8 s |
| `pattern_scale [1, 2, 3]` | 386 / 0 | 400 / 0 | slightly worse with few stars |
| `min_score 2` | 395 / 0 | 406 / 1 | few stars (scen. 4: 8 → 13, 15 → 18) |
| `min_score 4` | 378 / 1 | 391 / 0 | worse everywhere |
| `n_field 10` | 375 / 0 | 387 / 0 | false detections 20 → 13, low coverage |
| `n_field 40` | 389 / 0 | 404 / 1 | ≈2× slower |
| `min_candidates 6` | 387 / 1 | 400 / 1 | faster, but wrong models |
| `min_candidates 20` | 388 / 0 | 401 / 0 | slower, no gain |
| `k_reference 2` / `5` (brightest) | – | 401 / 0 | only time: 2 is faster |
| `n_feature 6 / 12 / 20`, `tol 0.02 / 0.05`, `scale_tol 0.03` | 388–389 | 400–402 | no effect |
| shift weights ±2, position weights, both with n = 20 | 383–388 | 397–400 | no gain, position weights slightly worse |

Weighting the agreements in a feature (by shift or by position, even with 20 stars) does not help: the plain count
of agreeing elements with ±1 order tolerance stays.

## Reference mode and `min_score` versus the number of stars (`research/star_count.py`)

Correct models of 20 (no wrong models in any cell); in brackets the total time of the 20 cases. The star counts are
nominal; the detected field stars spread around them (nominal 30: 23–52, 40: 31–54).

| field stars, ref area | brightest, `min_score 2` | brightest, 3 | windows, 2 | windows, 3 |
|---|---|---|---|---|
| 12, 4× | **18** (0.1 s) | 14 (0.1 s) | 16 (0.2 s) | 12 (0.2 s) |
| 12, 10× | **18** (0.3 s) | 14 (0.3 s) | 17 (0.5 s) | 11 (0.5 s) |
| 25, 4× | **20** (0.1 s) | 20 (0.2 s) | 19 (0.1 s) | 18 (0.1 s) |
| 25, 10× | **20** (0.4 s) | 18 (0.5 s) | 19 (0.3 s) | 17 (0.3 s) |
| 30, 4× / 10× | 20 / 20 (0.2 / 0.5 s) | 20 / 20 | 19 / 20 (0.1 / 0.3 s) | 19 / 20 |
| 40 – 200 | 20 (0.3–2.0 s) | 20 | 20 (0.1–0.4 s) | 20 (0.1–0.4 s) |
| 3000, 10× | 20 (16.3 s) | 20 (11.7 s) | 20 (2.7 s) | 20 (2.7 s) |

False models on unrelated fields (50 cases, 20 for 3000 stars):

| field stars | brightest, `min_score 2` | brightest, 3 | windows, 2 | windows, 3 |
|---|---|---|---|---|
| 12 – 30 | 0 | 0 | 0 | 0 |
| 40 – 3000 | 1–6 per cell | 0 | 0–3 per cell | 0 |

- `min_score 2` helps only below ≈25 stars, and is safe only there: from 40 stars it lets chance agreements of
  2 elements through.
- Brightest mode wins with few stars (more correct models; also cheaper when it fails: 12 stars, ref 10×, unrelated
  fields 0.7 s against 3.4 s for windows). From ≈40 stars both find everything and windows are 2–6× faster.
- The mean time differs from the median mainly in brightest mode with a large reference: 3000 stars, ref 10×,
  mean 813 ms, median 580 ms. Failing costs the most there: 31 s for 20 unrelated fields against 7 s for windows.
- A shallow reference (−3 mag, 200 field stars) is easy in every mode, so the rule uses the field count only.

## Depth selection (2026-12-13)

Profile before it (windows mode): 50–70 % of the time in the window loop of `scan_patterns` (every window
measures all reference stars), 25 % in `star_pattern`, comparison of features ≤ 8 %. A feature uses only the 8
brightest neighbours, so fainter stars are not needed: for each pattern scale both lists are cut to the brightest
stars giving about `n_circle` (30) field stars in a feature circle, the reference to the same depth (field stars ×
area ratio). Same results (154/154 correct, 0 wrong, 10 cases × 19 scenarios), time 10.1 → 6.8 s; many stars with
reference 10×: 155 → 20 ms per case. `n_circle` 20 / 30 / 50 gave the same results; 30 leaves a margin at the field
edges. No gain with ≈200 stars (nothing to cut): the time there is in the many windows of the finest scales.

## `pattern_scale` lists (`research/feature_scale_sweep.py`, 2026-12-13)

Current engine (automatic mode, depth selection), 20 cases × 22 related (440) and 3 unrelated scenarios (60).

| `pattern_scale` | correct | wrong | false | median / mean ms | total s: related / unrelated |
|---|---|---|---|---|---|
| **`[0.5, 1, 2, 4]`** | **410** | 0 | 0 | 8.9 / 16.0 | 6.6 / 1.4 |
| `[0.5, 1, 2, 4, 8]` | 410 | 0 | 0 | 8.7 / 34.0 | 9.9 / 7.1 |
| `[1, 2, 4, 8]` | 410 | 0 | 0 | 7.9 / 32.1 | 8.8 / 7.3 |
| `[1, 1.5, 2.2, 3.4, 5, 7.6]` | 411 | 0 | 0 | 9.5 / 35.1 | 9.4 / 8.1 |
| `[0.7, 1, 1.5, 3, 9]` | 403 | 1 | 0 | 11.8 / 37.4 | 9.7 / 9.0 |
| `[0.7, 1.4, 2.8, 5.6, 11]` | 406 | 0 | 0 | 11.6 / 55.5 | 12.0 / 15.7 |
| `[0.5, 1, 2, 4, 8, 16]` | 410 | 0 | 0 | 8.8 / 107.2 | 18.3 / 35.3 |

- Scale 4 is what helps a small overlap (coverage 10 %: 7 → 11); 8 adds nothing.
- The finest scale sets the cost of a failure (every scale is tried): unrelated field with many stars 33 ms with
  4, ≈260 ms with 8, 1.4 s with 16; the same for a wrong pixel scale.

## Shallow reference and global depth (2026-12-13)

Shallow reference (−3 mag): with 200 field stars the windows mode found no candidate in 4 of 50 cases, the
brightest mode solves all. The reference mode is therefore chosen from the smaller of the field stars and the
reference stars on the field area (only scenario 12 changes: 29 → 30 of 30).

Global field depth (at most N brightest field stars, the reference to the same depth), on top of the depth per
pattern scale, 20 cases × 25 scenarios: N = 128 loses 6 cases (coverage 25 %: 20 → 17; at scale 4 a feature circle
holds ≈6 stars), N = 256 and `n_circle` 20 / 15 give the same results as now with time differences within the
noise (≈5–20 %). Not added: the depth per pattern scale already does this.

## Unknown pixel scale (`research/final_compare.py`, 2026-12-13)

First model only, 20 cases × 25 scenarios (no mirror).

| | known | unknown |
|---|---|---|
| correct (of 440) | 410 | 415 |
| wrong / false (of 60) | 0 / 0 | 0 / 0 |
| median / mean ms | 7.7 / 13.4 | 102 / 444 |
| total s: related / unrelated | 5.3 / 1.4 | 94 / 128 |

- Unknown scale finds the "pixel scale 6 % off" cases (20 against 1), otherwise a little less than known scale:
  few stars 16 / 14 against 20 / 18 (ref 2× / 10×), coverage 25 % 17 against 20.
- Time is the weak point: every hypothesis (19) recomputes the reference and field features, and a failed case runs
  them all (unrelated field with many stars 2.7 s).

## Where the true feature pair is lost (`research/feature_diagnostic.py`, 2026-12-15)

For every field centre (the `n_field` brightest field stars) with a true counterpart in the reference depth, at
every pattern scale, known pixel scale, 20 cases × 22 related scenarios, one star per window (the engine of the
morning of 2026-12-15; `research/feature_diagnostic_results.txt` now holds a run of the current engine):

| pattern scale | centre | axis | (axis in top 3) | reference axis outside the field | score, same axis | wins | correct / case |
|---|---|---|---|---|---|---|---|
| 0.5 | 15 % | 37 % | 70 % | 56 % | 26 % | 99 % | 0.4 |
| 1 | 25 % | 56 % | 86 % | 36 % | 55 % | 100 % | 1.5 |
| 2 | 60 % | 72 % | 91 % | 19 % | 68 % | 100 % | 4.8 |
| 4 | 93 % | 78 % | 90 % | 9 % | 69 % | 100 % | 8.4 |

- centre: the counterpart has a reference feature; axis: both features have the same axis star (the brightest
  neighbour); score: with the same axis, agreeing elements ≥ `min_score`; wins: the true reference feature is the
  best one. The product of the first three gives the correct features per case.
- At the coarse scales most field centres have no reference feature: the field takes its 20 brightest stars, the
  windows only the brightest star of each window.
- The axis is lost mostly at the field edge (the brightest reference neighbour lies outside the field), rarely by a
  different brightness order (≈4 %; other band 9–15 %, saturated stars 30 % at the coarse scales). Several axes per
  reference centre (the 3 brightest neighbours) would recover most of it.
- The true pair nearly always wins and wrong candidates are ≈0 per case: there is room for more features.

## Several stars per window (`research/window_k.py`, 2026-12-15)

The k brightest stars of every window get a reference feature (windows mode only), known pixel scale, 20 cases per
scenario, all scenarios but the mirror:

| | k = 1 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|
| correct / wrong / false | 411 / 0 / 0 | 411 / 0 / 0 | 411 / 0 / 0 | 411 / 0 / 0 |
| median ms | 20.0 | 9.1 | 7.3 | 9.2 |
| mean ms | 27.9 | 17.5 | 19.4 | 29.2 |
| total s, related fields | 12.4 | 6.2 | 6.4 | 8.7 |
| total s, unrelated fields | 1.6 | 2.6 | 3.3 | 5.9 |
| centre with a feature, scale 1 / 2 | 25 / 60 % | 60 / 97 % | 88 / 99 % | 98 / 100 % |
| correct features per case, scale 1 / 2 | 1.5 / 4.9 | 3.2 / 8.2 | 4.5 / 8.3 | 4.9 / 8.3 |
| reference features per case, scale 1 | 24 | 57 | 94 | 148 |

- The same cases are solved (known scale is near its ceiling), but on a coarser pattern scale: related fields twice
  as fast (reference 10×: 35 → 8 ms, many stars ref 10×: 48 → 9 ms, other band 30 → 8 ms).
- Unrelated fields cost more (all scales with more features; many stars: 41 → 82 → 210 ms for k = 5, 20).
- Still no wrong candidates. k = 5 gives the best total (8.8 s against 14.0 s for k = 1).
- Times under load (k = 1 median 20 ms here, ≈7 ms on a quiet machine); all k in the same run.

Same run, the features and the comparison computed for many centres at once (`star_patterns`,
`match_patterns`; candidates and models identical on 520 + 52 cases): known scale 8.1 → 6.6 s for 520 cases,
unknown scale 20.9 → 15.9 s for 52. The scale filter goes before the comparison (it removes most pairs cheaply).
The window loop of `scan_patterns` is now the largest cost.

## `engine.py` against its 2026-12-13 version (`research/benchmark_final.py`, 2026-12-15)

20 cases per scenario, all scenarios but the mirror; every case in `research/benchmark_{known,unknown}_cases.csv`
(time, pattern scale of the candidates, scale hypotheses tried). `engine.py` with `pattern_scale [0.5, 1, 2, 4]`,
5 stars per window, windows every radius; "previous" is the 2026-12-13 engine (1 star per window, windows every
half radius, features star by star).

| | `engine.py` | previous |
|---|---|---|
| known scale: correct / wrong / false | 411 / 0 / 0 | 410 / 0 / 0 |
| known scale, related fields: total s / median ms | 4.9 / 6.7 | 6.2 / 8.2 |
| known scale, unrelated fields: total s | 3.1 | 3.3 |
| unknown scale: correct / wrong / false | 416 / 0 / 0 | 415 / 0 / 0 |
| unknown scale, related fields: total s / median ms | 198 / 77 | 97 / 99 |
| unknown scale, unrelated fields: total s | 250 | 125 |

- Known scale: solved on a coarser pattern scale than before (scale 1: 158 cases against 86), median −20 %.
- Unknown scale: the median is lower, the total higher because of a few cases with thousands of stars (many
  stars, ref 10×: one case 116 s against 12 s). `star_patterns` builds the full centres × stars matrix; with the
  extreme scale hypotheses the reference depth has tens of thousands of stars (memory). Open: neighbours from the
  3 × 3 cells around the centre only.

## Pattern scales of the default (`research/feature_scale_now.py`, 2026-12-15)

Known scale, 20 cases per scenario, related fields: correct, total s, median ms (two runs, noise ≈10 %).

| `pattern_scale` | correct | total s / median ms | unrelated, total s | lost against `[0.5, 1, 2, 4]` |
|---|---|---|---|---|
| `[0.5, 1, 2, 4]` | 411 | 4.8–5.1 / 6.4–6.9 | 2.7–3.3 | – |
| `[1, 2, 4]` | 411 | 4.4 / 5.0 | 2.6 | – |
| `[1, 2, 3]` | 406 | 3.5 / 5.1 | 1.4 | coverage 10 % (−4), pixscale 6 % off (−1) |
| `[0.5, 1, 2, 3]` | 406 | 3.9 / 5.9 | 1.6 | the same |
| `[0.5, 1, 3]` | 405 | 5.6 / 11.7 | 1.6 | coverage 10 %, shallow ref |
| `[0.5, 1, 2.5]` | 400 | 4.2 / 8.9 | 1.2 | coverage 25 % and 10 %, elongated |
| `[0.5, 1, 2]` | 390 | 3.1 / 6.3 | 1.0 | coverage 25 % and 10 %, elongated |

Scale 0.5 solved nothing that 1 does not. Chosen: `[1, 2, 3]` – it loses only cases of very small overlap and a
pixel scale outside `scale_tol`, which need other settings anyway (below); unrelated fields twice as fast. Only fine
scales fail with few stars: `[4, 6]` 0 of 20 "few stars", `[3, 4, 6]` 4 of 20.

## Small overlap: field windows and fine scales (`research/scan_field.py`, 2026-12-15)

With a small overlap most of the `n_field` brightest field stars lie outside the reference: at 10 % coverage 2.6 of
the 20 field centres have a counterpart, on every pattern scale. `scan_field` takes the field centres from windows
like the reference (the `asterism_in_window` brightest stars of every window); the number of useful centres then
grows with the pattern scale (coverage 10 %: 0.6, 2.5, 5.4, 10.1, 15.6 at scales 1, 2, 3, 4, 6; coverage 20 %: up
to 35). On the coarse scales there are few windows (scale 1: one window, the field), so the windows only work with
fine scales. Pattern scale 4 has radius 1/8 of the field side – it fits in a 20 % overlap.

Known scale, 20 cases (coverage 20 %: the scenario of coverage 25 % with 0.2): correct (wrong), median ms.

| `pattern_scale` | 20 % | 20 %, `scan_field` | 10 % | 10 %, `scan_field` |
|---|---|---|---|---|
| `[1, 2, 3]` | 17 (0) 20 | 20 (0) 20 | 7 (0) 49 | 10 (0) 49 |
| `[1, 2, 4]` | 18 (0) 29 | 20 (0) 31 | 11 (0) 61 | 17 (0) 72 |
| `[4]` | 18 (0) 19 | 20 (0) 19 | 11 (0) 42 | 17 (0) 41 |
| `[4, 6]` | 19 (0) 48 | 20 (0) 20 | 11 (0) 128 | 19 (0) 87 |
| `[1, 2, 4, 6]` | 19 (0) 31 | 20 (0) 30 | 11 (0) 134 | 19 (0) 98 |

All scenarios, 20 cases each (`research/scan_field_all_results.txt`, times under load):

| | `[1, 2, 3]` | + `scan_field` | `[1, 2, 4]` + `scan_field` | `[1, 2, 4, 6]` + `scan_field` |
|---|---|---|---|---|
| related: correct (wrong) | 406 (0) | 410 (1) | 422 (3) | 425 (8) |
| related: total s / median ms | 5.6 / 7.6 | 5.2 / 8.8 | 6.4 / 9.9 | 7.9 / 9.5 |
| unrelated: total s | 1.8 | 2.1 | 3.8 | 12.9 |

- **These are settings for small overlaps, not defaults.** Outside small coverage `scan_field` changes nothing in
  the results (few stars: 1–3 ms slower, few stars with ref 10×: 19 → 18), the finer scales make unrelated fields
  2–7× slower.
- All wrong models are "pixscale 6 % off" (pixel scale outside `scale_tol`): with many centres on fine scales a
  locally fitting wrong model is found. Use these settings with a good pixel scale; a significance test is needed
  before they can be trusted blindly.
- The first test (`research/field_windows.py`: 1–3 stars per window, scales up to 3) showed no gain – the gain needs
  5 stars per window and scale 4 or finer.

## Mirrored fields (`research/mirror.py`, 2026-12-16)

x → −x keeps the neighbours and the axis of a pattern and only changes the sign of `axis1`. Every field pattern is
therefore compared twice (`mirror` 1 and −1), the candidates are kept per parity, `consensus` runs for both and the
model with more pairs wins. Setting `mirror`: None (default) = both, False = not mirrored, True = mirrored.

Every scenario as it is and mirrored, 20 cases each: correct / wrong / no model, mean ms.

| | normal | mirrored |
|---|---|---|
| known scale, 22 related scenarios | 406 / 0 / 34, 19 ms | 406 / 0 / 34, 20 ms |
| known scale, unrelated | 0 / 0 / 60, 18 ms | 0 / 0 / 60, 17 ms |
| unknown scale, 7 related scenarios | 136 / 0 / 4, 96 ms | 136 / 0 / 4, 96 ms |
| unknown scale, unrelated | 0 / 0 / 40, 273 ms | 0 / 0 / 40, 274 ms |

Alternatives tried with the same results on normal fields (prototypes, not kept):

- **a second attempt only if the first finds nothing**: 3 wrong models on 440 mirrored fields – the first attempt can
  find a chance model of 3 pairs. Hence both parities are compared and more pairs win;
- **the second attempt after all scales** (unknown scale): mirrored fields with a true scale near 1 took 482 ms
  (mean) against 21 ms with the attempt inside the scale loop;
- **two attempts on every scale**: the patterns are computed twice; the single pass is faster (mirrored, known scale: 30 →
  8 ms; unknown: 159 → 92 ms).

## Real data (`research/real_data.py`, 2026-12-16)

SOFI J–J, SOFI J – HAWKI K and SMC K–K (800–2500 stars), FS001 J – Gaia G (27 and 83 stars, full lists only); truth from
the full `engine_back` solution. Default settings, known scale, 20 trials per pair (random rotation, random part of
the field): correct of 60 (Gaia: 20), no wrong model in any of the 1360 cases.

| | normal | mirrored |
|---|---|---|
| full lists | 60 | 60 |
| FS001 – Gaia | 20 | 20 |
| crop 1/16 / 1/36 of the field | 60 / 59 | 60 / 59 |
| 15 / 10 / 8 stars | 59 / 58 / 57 | 59 / 57 / 55 |
| overlap 50 / 25 / 10 % | 60 / 56 / 19 | 60 / 57 / 19 |
| Gaia-like (shallow, incomplete, colour noise) | 60 | 60 |
| Gaia-like, 12 stars | 50 | 49 |
| all | 618 of 680 | 615 of 680 |

- Median times 3–15 ms for full lists and 50 % overlap, 6–100 ms for crops and few stars.
- The gaps: 10 % overlap (a strip; `scan_field`, above) and 12 stars against a shallow HAWKI-like reference (13 of 20).
- **Unknown scale** (5 trials per pair): 138 of 170 correct, normal and mirrored alike, no wrong model, 0 false on 80
  unrelated. Lost: 8–12 stars (`min_model` 6 pairs is too many for them) and the 10 % overlap. Full lists 2–5 ms for
  scale 1, ≈50 ms for HAWKI, 100 ms for Gaia; HAWKI crops up to 1.4 s (median).
- **Unrelated fields: 4 false models of 1140** (separate run), the same 4 with `mirror=False`: trying both parities
  added none. All have 8–15 field stars (`min_score` 2) and 3–4 pairs; correct models can also have 4 pairs (14 of
  ≈300), so a larger `min_model` alone would lose real solutions. With few stars a significance test is needed.

## Refinement and the significance test (2026-12-18)

`StarMatch.refine` (SIP model, `docs/MODEL.md`): nearest-neighbour pairs of all stars, polynomial order by
leave-one-out, 3σ clipping, until the pairs stop changing. Same order and pairs as `engine_back`:

| pair | order | pairs | rms [reference px] | time of `run()` |
|---|---|---|---|---|
| SOFI J–J | 2 | 859 | 0.333 | 29 ms |
| SOFI J – HAWKI K | 3 | 443 | 0.249 | 17 ms |
| SMC K–K | 4 | 1422 | 0.231 | 62 ms |

Small fields (8–15 brightest stars of a 300 px window, known scale): 201 correct, 21 no solution, 0 wrong.

**No significance test.** The test of `engine_back` (close leave-one-out pairs against the chance level of the
shifted solution) was written and measured, then removed: it decided nothing. False matches with and without it:

| trial | without test | with test |
|---|---|---|
| unrelated real fields, known scale | 0 / 374 | 0 / 374 |
| unrelated, unknown scale | 0 / 96 | 0 / 96 |
| random fields (8–40 stars), dense random reference (5000 per 10⁶ px²) | 0 / 80 | 0 / 80 |
| the same, very dense reference (15 000 per 10⁶ px²) | 0 / 80 | 0 / 80 |

The 4 false models of the consensus alone (above: 3–4 pairs) fail in refine: at least `min_pairs` (6) nearest-neighbour
pairs within the radius are required. The test cost 3 of 324 correct small fields. It may be needed again with many
hypotheses at once (blind search over a large sky area, tiles).

The radius is `pixel_tol` in the larger pixels of the two lists (`pixel_tol * max(scale, 1)` reference px): with
`pixel_tol * scale` the HAWKI → SOFI pairs (scale 0.368) had a radius of 1σ of their errors.

Slow: a known scale, a 300 px field in a 2000 px reference of 20 000 stars took minutes per attempt (not measured
further).

## Decisions

Automatic settings, overridable by the user (`scan_reference`: None = automatic, True = windows, False =
brightest; `min_score`):

| stars | reference | `min_score` |
|---|---|---|
| ≤ 25 | brightest | 2 |
| 26 – 30 | brightest | 3 |
| > 30 | windows | 3 |

The reference choice uses the smaller of the field stars and the reference stars on the field area (shallow reference),
`min_score` the field stars only (`len(field)`, detected stars).

Fixed (no effect or worse when changed): `n_field 20`, `min_candidates 10`, `n_feature 8`, `tol 0.03`,
`scale_tol 0.05`, plain count comparison, `n_circle 30`. `k_reference 2` is as good as 3 and faster.
`pattern_scale [1, 2, 3]`. `asterism_in_window 5` (windows mode: the 5 brightest stars of every window get
a feature; windows every radius). `scan_field False` (the `n_field` brightest field stars), `scan_reference None`
(automatic, table above). `mirror None` (both parities).

When to change the settings by hand (for the user documentation):

- **small overlap of field and reference (≲ 25 % of the field)** → `scan_field True` and `pattern_scale [1, 2, 4]`
  (coverage 20 %: 20 of 20, 10 %: 17 of 20; default 17 and 7), for ≈10 % also `[1, 2, 4, 6]` (19 of 20). Only with
  a good pixel scale, and not for ordinary fields: no gain there, slower, more wrong models when the pixel scale is
  off;
- pixel scale known only to more than ≈5 % → larger `scale_tol` (or unknown pixel scale);
- very few stars and no match → `min_score 2` also above 25 stars, at a higher risk of a false model;
- parity known → `mirror` False or True: half of the comparisons;
- force a reference mode when the automatic choice is slow (brightest with a large dense reference).

## Open

- Unknown pixel scale: speed (reuse features between hypotheses), `min_model` with few stars.
- Speed: the window loop of `scan_patterns` (a vectorised window choice is tested: same results).
- Axis lost at the field edge: several axes per reference centre; elements shifted by more than one: comparison
  without order (`research/feature_diagnostic.py` shows the gain).
- Small field in a large dense reference with a known scale: minutes per attempt (refinement section).
- Bright spurious objects: when most of the `n_field` brightest field stars are spurious (synthetic case of
  `starmatch_examples.ipynb` B7 with 100 spurious objects evenly over 12–21 mag: 19 of the 20 brightest), no match;
  `n_field 60` helps in part, `scan_field` not. The old engine found it (pyramid levels with more stars,
  [DEVELOPMENT.md](DEVELOPMENT.md)).

## Running

```
python research/sweep.py 20          # one parameter at a time   → research/synthetic_sweep_results.txt
python research/sweep_density.py 20  # scenarios 1–6 with median times and engine_back
python research/star_count.py 20     # mode × min_score × star count → research/star_count_results.txt
python research/feature_scale_sweep.py 20  # pattern_scale lists and engine_back → research/feature_scale_results.txt
python research/synthetic.py 20 all "back 1-4"   # engine_back steps 1–4
python research/feature_diagnostic.py 20  # where the true feature pair is lost → research/feature_diagnostic_results.txt
python research/window_k.py 20          # several stars per window → research/window_k_results.txt
python research/benchmark_final.py 20 [unknown]  # engine.py, its previous version, engine_back → research/benchmark_*
python research/feature_scale_now.py 20  # pattern_scale lists → research/feature_scale_now_results.txt
python research/scan_field.py 20         # field windows and fine scales, small overlap → research/scan_field_results.txt
python research/mirror.py 20             # every scenario normal and mirrored → research/mirror_results.txt
python research/real_data.py 20 [unknown]  # SOFI, HAWKI, SMC, Gaia → research/real_data_{known,unknown}.txt
python research/compare_engines.py 20 [synthetic|real|unknown]  # starmatch_lib, engine_back, engine.py → docs/DEVELOPMENT.md
```
