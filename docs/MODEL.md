# The transformation model: WCS with SIP

The result of `engine.StarMatch.run()` is an `astropy.wcs.WCS` with SIP distortion (Simple Imaging
Polynomial, a standard extension of FITS WCS). Field pixels go to reference pixels (`CTYPE 'X-SIP'`,
`'Y-SIP'`, a linear WCS) or to the sky (`'RA---TAN-SIP'`, `'DEC--TAN-SIP'`). The same keywords are saved
as a text FITS header, readable by astropy, SWarp, SExtractor, ds9…

## From a field pixel to the reference

```
(x, y)    field pixel (FITS: centre of the first pixel = 1)
   │  1. CRPIX         shift to the reference point (here: the field centre)
(u, v)  = (x - CRPIX1, y - CRPIX2)
   │  2. SIP A, B      distortion, in field pixels
(u', v') = (u + f(u, v), v + g(u, v))
   │  3. CD            scale, rotation, mirror, shear (2x2 matrix)
(X, Y)  = CD · (u', v')
   │  4. CRVAL, CTYPE  shift (X-SIP) or tangent projection (TAN)
reference pixel = CRVAL + (X, Y)     or     (RA, Dec) = TAN⁻¹(X, Y) around CRVAL
```

| keywords | meaning |
|---|---|
| `CRPIX1`, `CRPIX2` | reference point on the field; chosen (field centre), not fitted |
| `A_ORDER`, `A_p_q`, `B_ORDER`, `B_p_q` | `f = Σ A_p_q u^p v^q`, `g = Σ B_p_q u^p v^q`, only 2 ≤ p+q ≤ order; astropy: `w.sip.a[p, q]` |
| `CD1_1`, `CD1_2`, `CD2_1`, `CD2_2` | `X = CD1_1·u' + CD1_2·v'`, `Y = CD2_1·u' + CD2_2·v'`; reference px (or deg) per field px |
| `CRVAL1`, `CRVAL2` | the reference pixel (or RA, Dec of the tangent point) at `CRPIX` |
| `AP_p_q`, `BP_p_q` | inverse polynomial, from `(U, V) = CD⁻¹·(X, Y)` back to `(u, v)`; optional, not written for now (astropy's `all_world2pix` inverts `A`, `B` by iteration) |

Notes:
- SIP has no terms of order 0 and 1: a constant would move `CRPIX`, linear terms would repeat `CD`.
- The distortion is in detector pixels, before scale and rotation: the same `A`, `B` fit every image of the
  same camera.
- Coefficients per axis: order 2 → 3, order 3 → 7, order 4 → 12. Radial distortion (barrel / pincushion)
  is order 3: `u·(u² + v²)`, i.e. `A_3_0 = A_1_2`, `B_0_3 = B_2_1`.
- `CD` may also be written as `PC_i_j` and `CDELT_i` (`CD_i_j = CDELT_i·PC_i_j`), as astropy's
  `to_header()` does; `to_header()` drops SIP without `relax=True`.
- Scale `√|det CD|`, mirror `det CD < 0`.

## Start model: from consensus to SIP

Consensus (`StarMatch.consensus`) gives a similarity model, `m` = ±1 the mirror:

```
x_ref = p·(m·x) − q·y + x0
y_ref = q·(m·x) + p·y + y0
```

As a matrix: `(x_ref, y_ref) = CD · (x, y) + (x0, y0)` with

```
CD = | p·m   −q |
     | q·m    p |
```

With `CRPIX` at the field centre, `(x, y) = CRPIX + (u, v)`, so
`(x_ref, y_ref) = CD · (u, v) + CD · CRPIX + (x0, y0)`; the constant is the reference pixel at `CRPIX`:

```
CRVAL = CD · CRPIX + (x0, y0)
```

`A`, `B` are empty (order 1) until the refinement fits them.
