"""The matching engine (the authors' rewrite of starmatch_lib.py, the 2023 StarMatch): two pixel star lists -> pairs
and an astropy WCS with SIP distortion, field px -> reference px (docs/MODEL.md; measurements: docs/BENCHMARKS.md).

``StarMatch(field, reference, pixscale).run()``, for each pixel scale tried (the known one, or a grid over
``scale_range``): find_candidates (star patterns of both lists: brightest_patterns / scan_patterns, match_patterns)
-> consensus (both parities, the model most candidates agree with) -> refine (nearest-neighbour pairs, polynomial
order by leave-one-out, 3 sigma clipping, until the pairs stop changing) -> WCS (CRPIX at the field centre).

Authors: Marek Gorski, Dominika Switlik
"""

import logging

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS, Sip

log = logging.getLogger(__name__)



class StarMatch:  # claude: no ()

    def __init__(self, field: Table, reference: Table, pixscale: float | None = None, mirror = None):
        self.field = field
        self.reference = reference
        self.pixscale = pixscale

        self.mirror = mirror

        self.asterism_in_window = 5

        self.scan_field = False  # claude: field centres: True - windows (as the reference), False - n_field brightest
        self.scan_reference = None  # claude: reference centres: True - windows, False - the brightest, None - automatic

        self.pattern_scale = [1, 2, 3]
        self.min_candidates = 10
        self.tol = 0.03
        self.pixel_tol = 2
        self.n_field = 20

        self.n_circle = 30

        self.scale_tol = 0.05

        self.k_reference = 2  # brightest reference: reference stars = k * n_field * area ratio  # claude: 3 -> 2
        self.min_score = None  # claude: agreeing pattern elements needed for a candidate; None: automatic

        self.scale_range = (0.2, 5)  # unknown pixscale: reference px per field px searched in this range
        self.scale_step = 1.2  # unknown pixscale: step of the scale hypotheses
        self.min_model = 6  # unknown pixscale: agreeing pairs needed to accept a hypothesis

        # do refine
        self.n_refine_iter = 4

        self.order = None  # rzad wielomianu: None = automatycznie (leave-one-out)
        self.max_order = 4  # automatyczny rzad: najwyzej tyle

        self.clip = 3.0  # refine: obciecie par na clip * rms
        self.min_r = 0.3  # refine: najmniejszy promien szukania par [px pola]
        self.min_pairs = 6  # refine: najmniej par


        # self.mirror_list=()

    def run(self):

        self.model = None

        self.field.sort("mag")
        self.reference.sort("mag")

        if len(self.field) < 3:
            raise ValueError(f"not enough field stars ({len(self.field)}) for solution")
        if len(self.reference) < 3:
            raise ValueError(f"not enough reference stars ({len(self.reference)}) for solution")

        # claude: automatic settings from the number of field stars (docs/BENCHMARKS.md), unless set by the user
        n_stars = len(self.field)  # claude
        self.score = self.min_score or (2 if n_stars <= 25 else 3)  # claude

        self.radius0 = max(np.ptp(self.field["x"]), np.ptp(self.field["y"])) / 2
        self.field_area = np.ptp(self.field["x"]) * np.ptp(self.field["y"])  # claude: field px, once
        reference_area = np.ptp(self.reference["x"]) * np.ptp(self.reference["y"])  # claude: once


        if self.pixscale is None:   # unknown: scales every scale_step over scale_range
            n = int(np.ceil(np.log(self.scale_range[1] / self.scale_range[0]) / np.log(self.scale_step)))
            scales = self.scale_range[0] * self.scale_step ** np.arange(0, n + 1)
            scales = scales[np.argsort(np.abs(np.log(scales)))] # sortuja tak aby wartosc 1 byla pierwsza
            scale_tol = self.scale_step ** 0.5 - 1 + self.scale_tol  # the true scale can lie between two scales
            min_model = self.min_model
        else:
            scales = [self.pixscale]
            scale_tol = self.scale_tol
            min_model = 3

        self.mirror_list = {None: (1, -1), False: (1,), True: (-1,)}[self.mirror] # ladne

        for scale in scales:

            self.scale = scale

            self.reference_radius0 = self.radius0 * self.scale

            self.scale_lo = scale * (1 - scale_tol)
            self.scale_hi = scale * (1 + scale_tol)

            self.area_ratio = reference_area / (self.field_area * scale ** 2)  # claude: field area in reference px
            self.n_reference = int(self.k_reference * self.n_field * max(self.area_ratio, 1))  # claude: area_ratio

            # claude: reference windows above 30 stars (field stars, or reference stars on the field area if fewer)
            n_stars = min(len(self.field), len(self.reference) / self.area_ratio)  # claude
            scan_reference = n_stars > 30 if self.scan_reference is None else self.scan_reference  # claude

            self.candidates = {mirror: {} for mirror in self.mirror_list}
            # claude: for inspection after run(): all patterns {pattern_scale: {star: pattern}}, matched patterns
            self.field_patterns, self.reference_patterns, self.matches = {}, {}, []
            self.find_candidates(scan_reference)  # claude: scan_reference, no fx, fy

            for mirror in self.mirror_list:
                model = self.consensus(mirror)
                if model is not None and len(model["field_idx"]) >= min_model:
                    if self.model is None or len(model["field_idx"]) > len(self.model["field_idx"]):
                        self.model = model  # wiecej par wygrywa

            if self.model is not None:
                if self.refine():   # jako refine powtierdza model to koniec
                    break
                self.model = None   # jak nie, to iterujemy nasteopne skale

        if self.model is None:
            return None

        self.wcs = WCS(naxis=2)
        self.wcs.wcs.crpix, self.wcs.wcs.crval, self.wcs.wcs.cd = self.crpix, self.crval, self.cd
        self.wcs.wcs.ctype = ["X", "Y"]  # liniowy: piksele pola -> piksele referencji
        if self.a is not None:
            self.wcs.wcs.ctype = ["X-SIP", "Y-SIP"]
            self.wcs.sip = Sip(self.a, self.b, None, None, self.crpix)  # bez odwrotnosci AP, BP
        return self.wcs

    def find_candidates(self, scan_reference):  # claude: scan_reference; fx, fy not needed
        for fs in self.pattern_scale:

            # depth: about n_circle field stars in a pattern circle, the reference down to the same depth
            n_f = int(self.n_circle * self.field_area / (np.pi * (self.radius0 / fs) ** 2))  # claude: field_area
            n_f = max(n_f, self.n_field)
            n_r = max(int(n_f * self.area_ratio), 3)

            reference = self.reference[:n_r]

            if scan_reference:  # claude: chosen in run()
                r_sfl = self.scan_patterns(reference, self.reference_radius0 / fs, n=8)
            else:
                r_sfl = self.brightest_patterns(reference, self.reference_radius0 / fs, self.n_reference, n=8)

            if not r_sfl:
                continue

            r_idx = list(r_sfl.keys())  # numery gwiazd referencji, w kolejnosci cech
            r_patterns = list(r_sfl.values())
            r_length = np.array([rf["axis_length"] for rf in r_patterns])  # dlugosci osi

            r_ax0 = np.array([rf["axis0"] for rf in r_patterns])  # (R, 8), raz na skale
            r_ax1 = np.array([rf["axis1"] for rf in r_patterns])

            # claude: field centres: windows (scan_field) or the n_field brightest stars
            if self.scan_field:
                f_sfl = self.scan_patterns(self.field[:n_f], self.radius0 / fs, n=8)
            else:
                f_sfl = self.brightest_patterns(self.field[:n_f], self.radius0 / fs, self.n_field, n=8)
            self.field_patterns[fs] = f_sfl  # claude
            self.reference_patterns[fs] = r_sfl  # claude
            for fi in sorted(f_sfl):  # najjasniejsze gwiazdy fielda po kolei  # claude: f_sfl
                ff = f_sfl[fi]
                if ff["axis_length"] == 0:  # brak sasiadow
                    continue

                ratio = r_length / ff["axis_length"]
                good = np.flatnonzero((r_length > 0) & (ratio >= self.scale_lo) & (ratio <= self.scale_hi))
                if len(good) == 0:
                    continue

                # porownanie tylko z dobrymi cechami
                for mirror in self.mirror_list:
                    score, match = match_patterns(ff, r_ax0[good], r_ax1[good], err=self.tol, mirror=mirror)

                    k = np.argmax(score)  # najlepsza cecha referencji (przy remisie pierwsza, jak dotad)
                    if score[k] >= self.score:
                        ri_max = r_idx[good[k]]  # good[k]: numer tej cechy w calej liscie
                        rf = r_patterns[good[k]]
                        pairs = [(fi, ri_max), (ff["idx"][0], rf["idx"][0])]  # tych dwoch gwiazd nie ma w match
                        pairs += [(ff["idx"][i + 1], rf["idx"][j + 1]) for i, j in enumerate(match[k]) if j >= 0]
                        self.matches.append({"mirror": mirror, "pattern_scale": fs, "score": score[k],  # claude
                                             "pairs": pairs, "field": ff, "reference": rf})
                        for f_star, r_star in pairs:
                            self.candidates[mirror][f_star] = {"reference": r_star, "pattern_scale": fs}

                if max(len(c) for c in self.candidates.values()) > self.min_candidates:
                    break
            if max(len(c) for c in self.candidates.values()) > self.min_candidates:
                break

    def brightest_patterns(self, stars, radius, n_stars, n=8):
        x, y = np.asarray(stars["x"]), np.asarray(stars["y"])
        centers_idx = np.arange(min(n_stars, len(x)))
        return dict(zip(centers_idx, star_patterns(x, y, centers_idx, radius, n=n), strict=True))  # claude: strict

    def consensus(self, mirror=1):
        candidates = self.candidates[mirror]
        if len(candidates) < 3:
            return None

        fi = np.sort(list(candidates.keys()))
        ri = np.array([candidates[i]["reference"] for i in fi])
        fx, fy = mirror * np.asarray(self.field["x"])[fi], np.asarray(self.field["y"])[fi]
        rx, ry = np.asarray(self.reference["x"])[ri], np.asarray(self.reference["y"])[ri]
        tol = self.pixel_tol * self.scale

        # model from every two candidates k, m: field vector k->m goes to reference vector k->m
        k, m = np.triu_indices(len(fi), 1)
        dfx, dfy = fx[m] - fx[k], fy[m] - fy[k]
        drx, dry = rx[m] - rx[k], ry[m] - ry[k]
        norm = dfx ** 2 + dfy ** 2
        p = (dfx * drx + dfy * dry) / norm  # s * cos(theta)
        q = (dfx * dry - dfy * drx) / norm  # s * sin(theta)
        x0 = rx[k] - (p * fx[k] - q * fy[k])
        y0 = ry[k] - (q * fx[k] + p * fy[k])

        scale = (p ** 2 + q ** 2) ** 0.5
        good = (scale >= self.scale_lo) & (scale <= self.scale_hi)
        p, q, x0, y0 = p[good], q[good], x0[good], y0[good]
        if len(p) == 0:
            return None

        # vote: every model (rows) on every candidate (columns)
        res_x = p[:, None] * fx - q[:, None] * fy + x0[:, None] - rx
        res_y = q[:, None] * fx + p[:, None] * fy + y0[:, None] - ry
        votes = ((res_x ** 2 + res_y ** 2) ** 0.5 < tol).sum(axis=1)  # agreeing candidates of each model
        best = np.argmax(votes)  # model with most votes

        res_x = p[best] * fx - q[best] * fy + x0[best] - rx
        res_y = q[best] * fx + p[best] * fy + y0[best] - ry
        agree = (res_x ** 2 + res_y ** 2) ** 0.5 < tol
        if agree.sum() < 3:
            return None
        p, q, x0, y0 = self.fit_similarity(fx[agree], fy[agree], rx[agree], ry[agree])  # final fit
        return {"p": p, "q": q, "x0": x0, "y0": y0, "field_idx": fi[agree], "reference_idx": ri[agree],
                "mirror": mirror}  # claude: line split

    def refine(self):
        x, y = np.asarray(self.field["x"]), np.asarray(self.field["y"])
        xr, yr = np.asarray(self.reference["x"]), np.asarray(self.reference["y"])
        p, q, m = self.model["p"], self.model["q"], self.model["mirror"]

        self.crpix = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])  # srodek pola
        self.cd = np.array([[p * m, -q], [q * m, p]])  # skala, rotacja, lustro
        self.crval = self.cd @ self.crpix + [self.model["x0"], self.model["y0"]]  # model w punkcie crpix
        self.a = self.b = None  # rzad 1: bez dystorsji

        self.r0 = r = self.pixel_tol * max(self.scale, 1) # promien par [px referencji]: pixel_tol w pikselach
        previous = None
        for it in range(self.n_refine_iter + 6):  # co najmniej n_refine_iter razy, potem az pary przestana sie zmieniac
            X, Y = field_to_reference(x, y, self.crpix, self.crval, self.cd, self.a, self.b)
            i, j, d = match_star_pairs(X, Y, xr, yr, r)
            if it >= self.n_refine_iter and np.array_equal(i, previous[0]) and np.array_equal(j, previous[1]):
                break  # te same pary co poprzednio: model jest juz z nich dopasowany
            previous = i, j
            if len(i) < self.min_pairs:
                return False

            self.fit_order, self.loo = (self.order, {}) if self.order else choose_order(x[i], y[i], xr[j], yr[j],
                                                                                        self.crpix, self.max_order)
            crval, cd, a, b = fit_field_to_reference(x[i], y[i], xr[j], yr[j], self.crpix, self.fit_order)
            X, Y = field_to_reference(x[i], y[i], self.crpix, crval, cd, a, b)
            res = np.hypot(X - xr[j], Y - yr[j])
            rms = np.sqrt(np.mean(res ** 2))
            keep = res < self.clip * rms  # obciecie na 3 sigma
            i, j = i[keep], j[keep]
            if len(i) < self.min_pairs:
                return False

            self.fit_order, self.loo = (self.order, {}) if self.order else choose_order(x[i], y[i], xr[j], yr[j],
                                                                                        self.crpix, self.max_order)
            self.crval, self.cd, self.a, self.b = fit_field_to_reference(x[i], y[i], xr[j], yr[j], self.crpix,
                                                                         self.fit_order)
            self.field_idx, self.reference_idx = i, j
            r = min(self.r0, max(self.clip * rms, self.min_r * self.scale))  # nowy promien z dopasowania

        X, Y = field_to_reference(x[self.field_idx], y[self.field_idx], self.crpix, self.crval, self.cd, self.a, self.b)
        self.rms = np.sqrt(np.mean((X - xr[self.reference_idx]) ** 2 + (Y - yr[self.reference_idx]) ** 2))
        return True  # claude: significance_test removed

    def fit_similarity(self, x, y, xr, yr):  # claude: least squares x_ref = p*x - q*y + x0, y_ref = q*x + p*y + y0
        xc, yc = x - x.mean(), y - y.mean()
        xrc, yrc = xr - xr.mean(), yr - yr.mean()
        norm = (xc ** 2 + yc ** 2).sum()
        p = (xc * xrc + yc * yrc).sum() / norm  # s * cos(theta)
        q = (xc * yrc - yc * xrc).sum() / norm  # s * sin(theta)
        x0 = xr.mean() - (p * x.mean() - q * y.mean())  # claude: x0, y0 as in consensus
        y0 = yr.mean() - (q * x.mean() + p * y.mean())  # claude
        return p, q, x0, y0  # claude


    def scan_patterns(self, stars, radius, n=8):
        x, y = np.asarray(stars["x"]), np.asarray(stars["y"])  # speed

        idx = np.arange(len(x))
        centers_idx = []
        xs = ys = radius
        for xc in np.arange(x.min()+xs, x.max(), xs):
            for yc in np.arange(y.min()+ys, y.max(), ys):
                dx = x - xc
                dy = y - yc
                rr = (dx ** 2 + dy ** 2) ** 0.5
                maska = rr < radius
                for i in idx[maska][:self.asterism_in_window]:
                    if i not in centers_idx:
                        centers_idx.append(i)

        centers_idx = np.array(centers_idx, dtype=int)
        lf = star_patterns(x, y, centers_idx, radius, n=n)
        return dict(zip(centers_idx, lf, strict=True))  # claude: strict


def star_patterns(xl, yl, centers_idx, radius, n=8):

    # macierz - rzedy: srodki asteryzmow, kolumny: odleglosci od srodka
    dx = xl[None, :] - xl[centers_idx, None]
    dy = yl[None, :] - yl[centers_idx, None]
    rr = (dx ** 2 + dy ** 2) ** 0.5  # macierz
    inside = (rr > 0) & (rr < radius) # odcina tez 0 - czyli sama gwiazde

    # tworzy macierz, wiersze to srodki asteryzmow, kolumny to ideksy gwiazd asteryzmu
    # wypelniona -1
    idx = np.full((len(centers_idx), n + 1), -1)  # -1 - not in radius
    for k in range(len(centers_idx)):
        mk_inside_pattern = inside[k]
        astrm_stars_idx = np.flatnonzero(mk_inside_pattern)[:n+1]  # bool -> indx
        idx[k, : len(astrm_stars_idx)] = astrm_stars_idx
    ok = idx >= 0

    # wspolrzedne wzgledem centrum asteryzmu w ukladzie pola
    fdx = np.where(ok, xl[idx] - xl[centers_idx, None], np.nan)
    fdy = np.where(ok, yl[idx] - yl[centers_idx, None], np.nan)

    kx, ky = fdx[:, :1], fdy[:, :1]  # zdefiniowanie osi
    kr = (kx ** 2 + ky ** 2) ** 0.5  # dlugosc osi

    kx0 = kx / kr
    ky0 = ky / kr

    axis0 = (kx0 * fdx[:, 1:] + ky0 * fdy[:, 1:]) / kr
    axis1 = (-ky0 * fdx[:, 1:] + kx0 * fdy[:, 1:]) / kr

    axis_length = np.nan_to_num(kr[:, 0])
    patterns = []
    for k in range(len(centers_idx)):
        patterns.append({"axis0": axis0[k],  # n elementow, brakujace na koncu nan
                         "axis1": axis1[k],
                         "axis_length": axis_length[k],  # 0: brak sasiadow
                         "idx": idx[k][ok[k]]})  # tylko prawdziwi sasiedzi, bez -1
    return patterns

def star_pattern(xl, yl, x0, y0, radius, n=8):

    dx = xl - x0
    dy = yl - y0
    idx = np.arange(len(dx))
    rr = (dx ** 2 + dy ** 2) ** 0.5
    maska = (rr > 0) & (rr < radius) # odcina tez 0 - czyli sama gwiazde
    dx = dx[maska][:n+1]
    dy = dy[maska][:n+1]
    idx = idx[maska][:n+1]
    if len(dx) == 0:  # brak sasiadow
        return {"axis0": np.full(n, np.nan), "axis1": np.full(n, np.nan), "axis_length": 0, "idx": idx}
    kx = dx[0]
    ky = dy[0]
    kr = (kx ** 2 + ky ** 2) ** 0.5
    direction = [(kx/kr, ky/kr), (-1 * ky/kr, kx/kr)]
    f = find_projection(dx, dy, direction, kr)
    axis0 = np.full(n, np.nan)  # zawsze n elementow, brakujace na koncu nan
    axis1 = np.full(n, np.nan)
    axis0[:len(dx) - 1] = f[0][1:]
    axis1[:len(dx) - 1] = f[1][1:]
    return {"axis0": axis0, "axis1": axis1, "axis_length": kr, "idx": idx}

def find_projection(x, y, direction, r):
    return np.array([(d[0] * x + d[1] * y) / r for d in direction])

def match_patterns(pattern, as_ax0, as_ax1, err=0.03, mirror=1):  # claude: asterism -> pattern
    as0_ax0 = np.array(pattern["axis0"])
    as0_ax1 = np.array(pattern["axis1"]) * mirror

    same = (np.abs(as0_ax0 - as_ax0) < err) & (np.abs(as0_ax1 - as_ax1) < err)
    p = (np.abs(as0_ax0[:-1] - as_ax0[:, 1:]) < err) & (np.abs(as0_ax1[:-1] - as_ax1[:, 1:]) < err)
    m = (np.abs(as0_ax0[1:] - as_ax0[:, :-1]) < err) & (np.abs(as0_ax1[1:] - as_ax1[:, :-1]) < err)

    plus = np.zeros_like(same)
    plus[:, :-1] = p
    minus = np.zeros_like(same)
    minus[:, 1:] = m

    score = (same | plus | minus).sum(axis=1)
    i = np.arange(len(as0_ax0))
    match = np.where(same, i, np.where(plus, i + 1, np.where(minus, i - 1, -1)))  # jak elif
    return score, match

def compare_pattern(f1, f2, err=0.03):

    x1, y1, x2, y2 = f1["axis0"], f1["axis1"], f2["axis0"], f2["axis1"]
    n_max = min(len(x1), len(x2))  # porownanie dziala dla krotszej listy
    agree = []  # claude: (element of f1, element of f2)
    for i in range(n_max):
        if np.abs(x1[i]-x2[i]) < err and np.abs(y1[i]-y2[i]) < err:
            agree.append((i, i))  # ten sam
        elif i < n_max - 1 and np.abs(x1[i]-x2[i+1]) < err and np.abs(y1[i]-y2[i+1]) < err:
            agree.append((i, i + 1))  # przesuniety +1
        elif i > 0 and np.abs(x1[i]-x2[i-1]) < err and np.abs(y1[i]-y2[i-1]) < err:
            agree.append((i, i - 1))  # przesuniety -1
    return agree  # claude: number of agreeing = len(agree)

def field_to_reference(x, y, crpix, crval, cd, a=None, b=None):
    u, v = x - crpix[0], y - crpix[1]
    if a is not None:  # dystorsja: a[p, q] = A_p_q (uklad jak w astropy)
        du, dv = np.zeros_like(u), np.zeros_like(v)
        for p in range(a.shape[0]):
            for q in range(a.shape[0] - p):
                du += a[p, q] * u ** p * v ** q
                dv += b[p, q] * u ** p * v ** q
        u, v = u + du, v + dv
    return crval[0] + cd[0, 0] * u + cd[0, 1] * v, crval[1] + cd[1, 0] * u + cd[1, 1] * v

def fit_field_to_reference(x, y, xr, yr, crpix, order=1):
    design, terms, s = design_matrix(x, y, crpix, order)
    coef = np.linalg.lstsq(design, np.column_stack([xr, yr]), rcond=None)[0]  # wiersz k: (cx, cy) czlonu k
    c = {t: coef[k] / s ** (t[0] + t[1]) for k, t in enumerate(terms)}  # z powrotem do u, v

    crval = c[(0, 0)]
    cd = np.column_stack([c[(1, 0)], c[(0, 1)]])
    if order < 2:
        return crval, cd, None, None
    a, b = np.zeros((order + 1, order + 1)), np.zeros((order + 1, order + 1))
    cd_inv = np.linalg.inv(cd)
    for p, q in terms:
        if p + q >= 2:
            a[p, q], b[p, q] = cd_inv @ c[(p, q)]  # CD · (f, g) = wyzsze czlony
    return crval, cd, a, b

def match_star_pairs(x, y, xr, yr, r, chunk=50):
    by_y = np.argsort(yr)  # referencja wedlug y: pas [y_min - r, y_max + r] to ciagly kawalek
    yr_sorted = yr[by_y]
    nearest, dist = np.full(len(x), -1), np.full(len(x), np.inf)
    field_by_y = np.argsort(y)
    for s in range(0, len(x), chunk):
        f = field_by_y[s:s + chunk]  # kawalek gwiazd pola o podobnym y
        lo, hi = np.searchsorted(yr_sorted, [y[f].min() - r, y[f].max() + r])
        if hi == lo:
            continue
        band = by_y[lo:hi]  # gwiazdy referencji w tym pasie y
        d = np.hypot(x[f, None] - xr[band], y[f, None] - yr[band])
        k = d.argmin(axis=1)
        nearest[f], dist[f] = band[k], d[np.arange(len(f)), k]

    i = np.nonzero(dist < r)[0]
    order = i[np.argsort(dist[i])]  # najblizsze najpierw
    _, first = np.unique(nearest[order], return_index=True)  # kazda gwiazda referencji: tylko najblizsza z pola
    i = np.sort(order[first])
    return i, nearest[i], dist[i]

def choose_order(x, y, xr, yr, crpix, max_order=4, tolerance=0.02, pairs_per_term=5):
    target = np.column_stack([xr, yr])
    loo = {}  # {rzad: rms leave-one-out}
    for order in range(1, max_order + 1):
        design, terms, s = design_matrix(x, y, crpix, order)
        if order > 1 and len(x) < pairs_per_term * len(terms):
            break  # za malo par na tyle wspolczynnikow
        Q = np.linalg.qr(design)[0]
        h = (Q ** 2).sum(axis=1)  # wplyw kazdej pary na wlasne dopasowanie (leverage)
        e = target - Q @ (Q.T @ target)  # reszty dopasowania ze wszystkich par
        loo[order] = np.sqrt(np.mean((e ** 2).sum(axis=1) / (1 - h) ** 2))  # reszty bez tej pary: e / (1 - h)
    best = min(loo.values())
    return min(o for o in loo if loo[o] <= max(best * (1 + tolerance), 1e-6)), loo  # claude: 1e-6 px: exact data

def design_matrix(x, y, crpix, order):
    u, v = x - crpix[0], y - crpix[1]
    s = max(np.abs(u).max(), np.abs(v).max())  # u/s, v/s w [-1, 1]: lepsze uwarunkowanie
    terms = [(p, q) for p in range(order + 1) for q in range(order + 1 - p)]  # wszystkie p+q <= order
    return np.column_stack([(u / s) ** p * (v / s) ** q for p, q in terms]), terms, s
