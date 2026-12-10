"""DensiQ core: plate alignment, signal extraction, lane scanning, individual
band detection, linearity/quantification and multi-analyte export.

Sections
--------
1. Plate alignment (4-corner perspective deskew, auto plate detection)
2. Detection modes and signal extraction (UV 254, UV 366, visible / OD)
3. 2D background illumination correction
4. Lanes, densitogram, band detection  (unchanged core)
5. Linearity and quantification         (unchanged core)
6. Multi-analyte helpers and Excel export
"""
import re
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_filter

SPOT_COLS = ["lane", "band", "x1", "x2", "y1", "y2", "cx", "cy"]
RESULT_COLS = ["lane", "band", "Rf", "Rf_start", "Rf_end", "peak_y",
               "height", "area", "area_pct"]


# ==========================================================================
# 1. Plate alignment
# ==========================================================================
def order_corners(pts):
    """Return the 4 points ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    p = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def detect_plate_corners(img_bgr, min_area_frac=0.15):
    """Find the plate outline automatically.

    Thresholds the photo (both polarities), keeps the largest, most
    rectangular blob and fits a quadrilateral to it.
    Returns a (4, 2) float32 array TL, TR, BR, BL in image pixels, or None.
    """
    h, w = img_bgr.shape[:2]
    s = min(1.0, 900.0 / max(h, w))
    small = (cv2.resize(img_bgr, (max(8, int(w * s)), max(8, int(h * s))),
                        interpolation=cv2.INTER_AREA) if s < 1 else img_bgr)
    sh, sw = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    k = max(3, int(0.01 * max(sh, sw))) | 1
    kern = np.ones((k, k), np.uint8)

    best, best_score = None, 0.0
    for flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, th = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kern)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kern)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area_frac * sh * sw or area > 0.995 * sh * sw:
                continue
            rect = cv2.minAreaRect(c)
            ra = rect[1][0] * rect[1][1]
            if ra <= 0:
                continue
            fill = area / ra
            if fill < 0.8:
                continue
            if area * fill > best_score:
                best_score, best = area * fill, (c, rect)
    if best is None:
        return None

    c, rect = best
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.10, 10):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2)
            break
    if quad is None:
        quad = cv2.boxPoints(rect)
    return order_corners(np.asarray(quad, dtype=np.float32) / s)


def align_plate(img, corners=None, rot90=0, fine_deg=0.0, margin_pct=0.0,
                max_side=3000):
    """Perspective-deskew, orient, fine-rotate and crop a plate photo.

    corners   : 4 points (any order) of the plate outline, or None to skip warp
    rot90     : 0, 90, 180 or 270 (degrees clockwise) to put the origin at the bottom
    fine_deg  : small extra rotation, positive = counter-clockwise
    margin_pct: trim this % of the shorter side from every edge (plate rim)
    max_side  : longer side is limited to this many px (keeps the app fast)
    """
    out = img
    if corners is not None:
        src = order_corners(corners)
        tl, tr, br, bl = src
        wd = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        ht = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        wd, ht = max(wd, 16), max(ht, 16)
        dst = np.array([[0, 0], [wd - 1, 0], [wd - 1, ht - 1], [0, ht - 1]],
                       dtype=np.float32)
        m = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(img, m, (wd, ht), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)

    k = (int(rot90) // 90) % 4
    if k == 1:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif k == 2:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif k == 3:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if abs(float(fine_deg)) > 1e-6:
        h, w = out.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(fine_deg), 1.0)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)

    if margin_pct and margin_pct > 0:
        h, w = out.shape[:2]
        mg = int(margin_pct / 100.0 * min(h, w))
        if mg > 0 and h - 2 * mg > 16 and w - 2 * mg > 16:
            out = out[mg:h - mg, mg:w - mg]

    h, w = out.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        out = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out)


# ==========================================================================
# 2. Detection modes and signal extraction
# ==========================================================================
UV254 = "UV 254 nm (fluorescence quenching)"
UV366 = "UV 366 nm (bright fluorescence)"
VIS = "Visible / spraying reagent"
MODES = [UV254, UV366, VIS]
DEFAULT_DARK = {UV254: True, UV366: False, VIS: True}   # bands darker than plate?

CHANNELS = ["Gray (luminance)", "Red", "Green", "Blue",
            "L* (LAB)", "a* (LAB)", "b* (LAB)"]
LAB_AB = ("a* (LAB)", "b* (LAB)")


def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _channel(bgr, channel, linearize=False):
    """One channel on a 0-255 scale (float32)."""
    f = bgr.astype(np.float32) / 255.0
    if channel in ("L* (LAB)",) + LAB_AB:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)          # L 0-100, a/b about -127..127
        if channel.startswith("L"):
            return lab[..., 0] * 2.55
        return lab[..., 1 if channel.startswith("a") else 2] + 128.0
    if linearize:
        f = _srgb_to_linear(f)
        wr, wg, wb = 0.2126, 0.7152, 0.0722
    else:
        wr, wg, wb = 0.299, 0.587, 0.114
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    if channel == "Red":
        c = r
    elif channel == "Green":
        c = g
    elif channel == "Blue":
        c = b
    else:
        c = wr * r + wg * g + wb * b
    return (c * 255.0).astype(np.float32)


# ==========================================================================
# 3. 2D background illumination correction
# ==========================================================================
def estimate_flat(ch, bands_dark=True, scale_px=0, work=480):
    """Smooth 2D estimate of the lamp / plate background, bands removed.

    A morphological closing (dark bands) or opening (bright bands) larger than
    any band removes the bands, then a Gaussian blur smooths the envelope.
    scale_px = structuring element size in image px (0 = 20 % of the short side).
    """
    h, w = ch.shape
    s = min(1.0, work / max(h, w))
    small = cv2.resize(ch, (max(8, int(w * s)), max(8, int(h * s))),
                       interpolation=cv2.INTER_AREA) if s < 1 else ch.copy()
    hs, ws = small.shape
    k = (scale_px * s) if scale_px and scale_px > 0 else 0.2 * min(hs, ws)
    k = int(max(3, min(k, min(hs, ws) - 1))) | 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE if bands_dark else cv2.MORPH_OPEN, se)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(1.0, k / 3.0))
    if s < 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg.astype(np.float32)


def correct_illumination(ch, bands_dark=True, method="Divide", scale_px=0):
    """Return (corrected channel, flat field).

    Divide   : ch / flat * mean(flat)   (multiplicative lamp or reflectance)
    Subtract : ch - flat + mean(flat)   (additive background / dark plate)
    """
    flat = estimate_flat(ch, bands_dark, scale_px)
    if method == "Divide":
        safe = np.maximum(flat, 0.1 * float(flat.max()))
        out = ch / safe * float(flat.mean())
    else:
        out = ch - flat + float(flat.mean())
    return out.astype(np.float32), flat


def nonuniformity_pct(flat):
    """Background variation across the plate, (p95 - p5) / mean in %."""
    m = float(flat.mean())
    return 100.0 * (float(np.percentile(flat, 95)) - float(np.percentile(flat, 5))) / m if m else 0.0


def extract_signal(plate_bgr, mode, channel="Gray (luminance)", od=False,
                   linearize=False, bands_dark=None, illum=False,
                   illum_method="Auto", illum_scale=0):
    """Turn the aligned colour plate into the 'bands are high' analysis image.

    Returns (signal float32, info dict). The signal is on a 0-255 style scale
    so that the band detector thresholds behave as before. For optical density
    the signal is OD x 255.
    """
    if mode == UV254:
        channel = "Green"
    elif mode == UV366:
        channel = "Gray (luminance)"
    od = bool(od) and mode == VIS and channel not in LAB_AB
    if bands_dark is None:
        bands_dark = DEFAULT_DARK[mode]
    if od:
        bands_dark = True

    ch = _channel(plate_bgr, channel, linearize)

    flat, method = None, None
    if illum:
        method = illum_method
        if od:
            method = "Divide"
        elif channel in LAB_AB:
            method = "Subtract"
        elif method not in ("Divide", "Subtract"):
            method = "Divide"      # lamp / reflectance unevenness is multiplicative
        ch, flat = correct_illumination(ch, bands_dark, method, illum_scale)

    if od:
        i0 = float(flat.mean()) if flat is not None else float(np.percentile(ch, 98))
        i0 = max(i0, 1e-3)
        sig = -np.log10(np.maximum(ch, 0.01 * i0) / i0) * 255.0
    else:
        sig = 255.0 - ch if bands_dark else ch

    info = dict(channel=channel, od=od, bands_dark=bool(bands_dark),
                illum=bool(illum), illum_method=method,
                nonuniformity=nonuniformity_pct(flat) if flat is not None else None)
    return sig.astype(np.float32), info


# ==========================================================================
# 4. Lanes  (unchanged core)
# ==========================================================================
def lane_windows(gray, y_front, y_origin, x0, x1, n_lanes=0, trim=0.2):
    """Return [(lane_no, xl, xr)]. Equal split if n_lanes>0, else auto-detect."""
    y_front, y_origin, x0, x1 = int(y_front), int(y_origin), int(x0), int(x1)
    if n_lanes and n_lanes > 0:
        edges = np.linspace(x0, x1, int(n_lanes) + 1)
        out = []
        for i in range(int(n_lanes)):
            wd = edges[i + 1] - edges[i]
            xl = int(edges[i] + trim * wd)
            xr = int(edges[i + 1] - trim * wd)
            out.append((i + 1, xl, max(xr, xl + 1)))
        return out

    col = gray[y_front:y_origin, x0:x1].astype(float).mean(axis=0)
    k = max(5, (int(len(col) * 0.01) // 2) * 2 + 1)
    if len(col) > k:
        col = savgol_filter(col, k, 2)
    span = col.max() - col.min()
    if span <= 0:
        return []
    pk, _ = find_peaks(col - col.min(), prominence=0.15 * span,
                       distance=max(5, len(col) // 40))
    if len(pk) == 0:
        return []
    _, _, left, right = peak_widths(col - col.min(), pk, rel_height=0.5)
    out = []
    for i, (l, r) in enumerate(zip(left, right)):
        wd = r - l
        xl = int(x0 + l + trim * wd)
        xr = int(x0 + r - trim * wd)
        out.append((i + 1, xl, max(xr, xl + 1)))
    return out


# --------------------------------------------------------------------------
# Densitogram
# --------------------------------------------------------------------------
def _baseline(prof, method):
    if method == "rolling minimum":
        w = max(15, (len(prof) // 4) | 1)
        b = minimum_filter1d(prof, w, mode="nearest")
        b = uniform_filter1d(b, w, mode="nearest")
        return np.minimum(b, prof)
    return np.full_like(prof, np.percentile(prof, 10))


def _odd(n, lo, hi):
    n = int(max(lo, min(n, hi)))
    return n if n % 2 else n - 1


def lane_profile(gray, y_front, y_origin, xl, xr, smooth=7, baseline="percentile"):
    prof = gray[int(y_front):int(y_origin), int(xl):int(xr)].astype(float).mean(axis=1)
    if smooth and smooth >= 5 and len(prof) > 5:
        w = _odd(smooth, 5, len(prof))
        prof = savgol_filter(prof, w, 3)
    prof = np.clip(prof - _baseline(prof, baseline), 0, None)
    return prof


# --------------------------------------------------------------------------
# Band detection (every band separately)
# --------------------------------------------------------------------------
def find_bands(prof, sens_pct=5.0, min_dist=4, resolve_overlap=False):
    """Return list of (peak_idx, left_idx, right_idx), one per band.

    Bands are separated at the valley between neighbours, so a lane with
    four stacked bands gives four rows, not one.
    resolve_overlap=True also finds shoulder bands that have no valley of
    their own, using the negative 2nd derivative.
    """
    n = len(prof)
    if n < 8 or prof.max() <= 0:
        return []
    pmax = prof.max()
    min_dist = max(1, int(min_dist))

    d2 = None
    if resolve_overlap:
        w = _odd(max(9, n // 40), 9, n)
        d2 = savgol_filter(prof, w, 3, deriv=2)
        sig = -d2
        if sig.max() <= 0:
            return []
        pk, _ = find_peaks(sig, prominence=max(sens_pct / 100 * sig.max(), 1e-9),
                           distance=min_dist)
        pk = np.array([p for p in pk if prof[p] >= max(2.0, 0.03 * pmax)], dtype=int)
    else:
        pk, _ = find_peaks(prof, prominence=max(2.0, sens_pct / 100 * pmax),
                           distance=min_dist)
    if len(pk) == 0:
        return []

    # split points between neighbouring bands
    splits = []
    for a, b in zip(pk[:-1], pk[1:]):
        if resolve_overlap:
            splits.append(a + int(np.argmax(d2[a:b + 1])))
        else:
            splits.append(a + int(np.argmin(prof[a:b + 1])))

    bands = []
    for i, c in enumerate(pk):
        sl = splits[i - 1] if i > 0 else 0
        sr = splits[i] if i < len(splits) else n - 1
        h = prof[c]
        seg = np.where(prof[sl:c + 1] <= 0.05 * h)[0]
        l = sl + seg[-1] if len(seg) else sl
        seg = np.where(prof[c:sr + 1] <= 0.05 * h)[0]
        r = c + seg[0] if len(seg) else sr
        bands.append((int(c), int(l), int(max(r, l + 1))))
    return bands


def _band_area(prof, l, r):
    seg = prof[l:r + 1].astype(float)
    if len(seg) < 2:
        return 0.0
    line = np.linspace(seg[0], seg[-1], len(seg))      # valley-to-valley baseline
    return float(trapezoid(np.clip(seg - line, 0, None)))


# --------------------------------------------------------------------------
# Whole plate
# --------------------------------------------------------------------------
def analyze(gray, y_front, y_origin, x0, x1, n_lanes=0, smooth=7,
            sens_pct=5.0, min_dist=4, baseline="percentile",
            resolve_overlap=False):
    """Scan every lane and detect every band individually.

    Returns (spots, profiles, results)
      spots    : one box per band (for the overlay)
      profiles : {lane: densitogram array, front -> origin}
      results  : one row per band: lane, band, Rf, height, area, area_pct
    """
    y_front, y_origin = int(y_front), int(y_origin)
    span = max(y_origin - y_front, 1)
    spots, res, profiles = [], [], {}

    for lane, xl, xr in lane_windows(gray, y_front, y_origin, x0, x1, n_lanes):
        prof = lane_profile(gray, y_front, y_origin, xl, xr, smooth, baseline)
        profiles[lane] = prof
        bands = find_bands(prof, sens_pct, min_dist, resolve_overlap)
        bands.sort(key=lambda b: -b[0])               # bottom (origin) first
        areas = [_band_area(prof, l, r) for _, l, r in bands]
        tot = sum(areas) or 1.0
        for k, ((p, l, r), a) in enumerate(zip(bands, areas), start=1):
            yp, yl, yr = y_front + p, y_front + l, y_front + r
            res.append(dict(
                lane=int(lane), band=k,
                Rf=round((y_origin - yp) / span, 3),
                Rf_start=round((y_origin - yr) / span, 3),
                Rf_end=round((y_origin - yl) / span, 3),
                peak_y=int(yp), height=round(float(prof[p]), 1),
                area=round(a, 1), area_pct=round(100 * a / tot, 1)))
            spots.append(dict(lane=int(lane), band=k, x1=xl, x2=xr, y1=yl, y2=yr,
                              cx=(xl + xr) / 2, cy=(yl + yr) / 2))

    return (pd.DataFrame(spots, columns=SPOT_COLS), profiles,
            pd.DataFrame(res, columns=RESULT_COLS))


# ==========================================================================
# 5. Linearity and quantification  (unchanged core)
# ==========================================================================
MODELS = ["Linear", "Linear (through origin)", "Quadratic"]


def pick_band(results, lane, rf_target, rf_tol):
    """Band in `lane` whose Rf is closest to rf_target (within tolerance)."""
    g = results[results.lane == lane]
    g = g[(g.Rf - rf_target).abs() <= rf_tol]
    if g.empty:
        return None
    return g.loc[(g.Rf - rf_target).abs().idxmin()]


def _fit(x, y, model):
    if model == "Quadratic":
        return np.polyfit(x, y, 2)
    if model == "Linear (through origin)":
        return np.array([float((x * y).sum() / (x * x).sum()), 0.0])
    return np.polyfit(x, y, 1)


def _invert(coef, y, xmin, xmax):
    if len(coef) == 2:
        m, b = coef
        return (y - b) / m if m != 0 else np.nan
    a, b, c = coef
    roots = np.roots([a, b, c - y])
    real = roots[np.isreal(roots)].real
    if len(real) == 0:
        return np.nan
    pos = real[real >= 0] if (real >= 0).any() else real
    return float(pos[np.argmin(np.abs(pos - (xmin + xmax) / 2))])


def linearity(results, table, rf_target, rf_tol=0.05, response="area",
              model="Linear"):
    """Calibration (linearity) from standard lanes, then quantify sample lanes.

    table: DataFrame with columns lane, name, role (Standard/Sample/Ignore), conc
    Returns dict(stats, standards, samples, missing, fit_coef) or None
    """
    out = dict(stats=None, standards=pd.DataFrame(), samples=pd.DataFrame(),
               missing=[], fit_coef=None)
    names = dict(zip(table.lane, table.name))

    std_rows = []
    for r in table[(table.role == "Standard") & table.conc.notna()].itertuples():
        b = pick_band(results, int(r.lane), rf_target, rf_tol)
        if b is None:
            out["missing"].append(int(r.lane))
            continue
        std_rows.append(dict(lane=int(r.lane), name=r.name, conc=float(r.conc),
                             Rf=b.Rf, response=float(b[response])))
    std = pd.DataFrame(std_rows, columns=["lane", "name", "conc", "Rf", "response"])
    npar = {"Linear": 2, "Linear (through origin)": 1, "Quadratic": 3}[model]
    if len(std) < max(2, npar):
        out["standards"] = std
        return out

    x, y = std.conc.to_numpy(float), std.response.to_numpy(float)
    coef = _fit(x, y, model)
    fitted = np.polyval(coef, x)
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    dof = len(x) - npar
    sy = float(np.sqrt(ss_res / dof)) if dof > 0 else np.nan
    slope = coef[0] if model != "Quadratic" else np.nan
    lod = 3.3 * sy / slope if slope and not np.isnan(sy) else np.nan
    loq = 10 * sy / slope if slope and not np.isnan(sy) else np.nan

    std["fitted"] = fitted
    std["conc_back"] = [_invert(coef, v, x.min(), x.max()) for v in y]
    std["recovery_pct"] = 100 * std.conc_back / std.conc
    out["standards"] = std.round(4)
    out["fit_coef"] = coef
    out["stats"] = dict(
        model=model, n=len(std), r2=r2,
        slope=slope if model != "Quadratic" else coef[1],
        intercept=coef[1] if len(coef) == 2 else coef[2],
        quad_coef=coef[0] if model == "Quadratic" else np.nan,
        sy_x=sy, LOD=lod, LOQ=loq,
        range_min=float(x.min()), range_max=float(x.max()),
        mean_recovery=float(std.recovery_pct.mean()),
        rsd_recovery=float(std.recovery_pct.std(ddof=1)) if len(std) > 1 else np.nan)

    rows = []
    for r in table[table.role == "Sample"].itertuples():
        b = pick_band(results, int(r.lane), rf_target, rf_tol)
        if b is None:
            rows.append(dict(lane=int(r.lane), name=r.name, Rf=np.nan,
                             response=np.nan, conc_calc=np.nan,
                             status="no band at target Rf"))
            continue
        c = _invert(coef, float(b[response]), x.min(), x.max())
        status = ("within range" if x.min() <= c <= x.max()
                  else "above range" if c > x.max() else "below range")
        rows.append(dict(lane=int(r.lane), name=r.name, Rf=b.Rf,
                         response=float(b[response]), conc_calc=c, status=status))
    out["samples"] = pd.DataFrame(rows).round(4)
    return out


# ==========================================================================
# 6. Multi-analyte helpers and Excel export
# ==========================================================================
def suggest_targets(results, tol=0.04, min_frac=0.5, max_n=6):
    """Rf values of bands that recur across lanes (candidate analytes).

    Bands closer than `tol` in Rf are grouped; a group is kept when it appears
    in at least `min_frac` of the lanes. Returns up to `max_n` Rf values,
    strongest (mean area) first picked, then sorted by Rf from the origin up.
    """
    if results is None or results.empty:
        return []
    n_lanes = results.lane.nunique()
    need = max(1, int(np.ceil(min_frac * n_lanes)))
    groups, cur = [], []
    for r in results.sort_values("Rf").itertuples():
        if cur and r.Rf - cur[-1].Rf > tol:
            groups.append(cur)
            cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    keep = []
    for g in groups:
        if len({r.lane for r in g}) >= need:
            keep.append((float(np.mean([r.area for r in g])),
                         round(float(np.median([r.Rf for r in g])), 2)))
    keep = sorted(keep, reverse=True)[:max_n]
    return sorted(rf for _, rf in keep)


def _xl_safe(v):
    """Stop text from being read as an Excel formula."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
        return "'" + v
    return v


def _xl_df(df):
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].map(_xl_safe)
    return df


def _sheet_name(base, used):
    nm = re.sub(r"[\[\]:*?/\\]", "_", str(base)).strip("'")[:31] or "Sheet"
    cand, i = nm, 2
    while cand.lower() in used:
        cand = f"{nm[:28]}_{i}"
        i += 1
    used.add(cand.lower())
    return cand


def _stack(runs, key):
    frames = []
    for r in runs:
        d = r["out"][key]
        if d is not None and not d.empty:
            d = d.copy()
            d.insert(0, "analyte", r["name"])
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_excel(results, runs, settings=None):
    """Excel report with every band, every calibration and every sample result.

    runs: list of dict(name, rf, tol, response, model, out) where out is the
    dict returned by linearity(). Sheets: All bands, Standards, Samples,
    Linearity (all analytes stacked, one 'analyte' column), one Cal_<analyte>
    sheet per analyte with a native Excel calibration chart, and Method.
    """
    from openpyxl.chart import Reference, ScatterChart, Series

    buf = BytesIO()
    used = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        _xl_df(results).to_excel(xw, sheet_name=_sheet_name("All bands", used), index=False)

        std_all = _stack(runs, "standards")
        smp_all = _stack(runs, "samples")
        _xl_df(std_all if not std_all.empty else pd.DataFrame(columns=["analyte"])
               ).to_excel(xw, sheet_name=_sheet_name("Standards", used), index=False)
        _xl_df(smp_all if not smp_all.empty else pd.DataFrame(columns=["analyte"])
               ).to_excel(xw, sheet_name=_sheet_name("Samples", used), index=False)

        lin_rows = []
        for r in runs:
            row = dict(analyte=r["name"], target_Rf=r["rf"], Rf_tol=r["tol"],
                       response=r["response"])
            row.update(r["out"]["stats"] or {"model": r["model"]})
            lin_rows.append(row)
        _xl_df(pd.DataFrame(lin_rows) if lin_rows else pd.DataFrame(columns=["analyte"])
               ).to_excel(xw, sheet_name=_sheet_name("Linearity", used), index=False)

        for r in runs:
            o = r["out"]
            if o["stats"] is None:
                continue
            std, smp, coef = o["standards"], o["samples"], o["fit_coef"]
            nm = _sheet_name("Cal_" + r["name"], used)
            _xl_df(std).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            n = len(std)
            ccol = list(std.columns).index("conc") + 1
            rcol = list(std.columns).index("response") + 1

            ok = smp.dropna(subset=["conc_calc"]) if not smp.empty else smp
            s0 = n + 3
            ws.cell(row=s0, column=1, value="Samples")
            _xl_df(smp).to_excel(xw, sheet_name=nm, index=False, startrow=s0)

            xx = np.linspace(0, float(std.conc.max()) * 1.05, 60)
            yy = np.polyval(coef, xx)
            ws.cell(row=1, column=12, value="curve_conc")
            ws.cell(row=1, column=13, value="curve_fit")
            for i, (a, b) in enumerate(zip(xx, yy), start=2):
                ws.cell(row=i, column=12, value=float(a))
                ws.cell(row=i, column=13, value=float(b))

            ch = ScatterChart()
            ch.title = f"{r['name']}   R² = {o['stats']['r2']:.4f}"
            ch.style = 13
            ch.x_axis.title = "Concentration"
            ch.y_axis.title = f"Peak {r['response']}"
            ch.x_axis.delete = False
            ch.y_axis.delete = False
            ch.height, ch.width = 9, 15

            s1 = Series(Reference(ws, min_col=rcol, min_row=2, max_row=n + 1),
                        Reference(ws, min_col=ccol, min_row=2, max_row=n + 1),
                        title="Standards")
            s1.marker.symbol = "circle"
            s1.marker.size = 7
            s1.graphicalProperties.line.noFill = True
            ch.series.append(s1)

            s2 = Series(Reference(ws, min_col=13, min_row=2, max_row=61),
                        Reference(ws, min_col=12, min_row=2, max_row=61), title="Fit")
            s2.marker.symbol = "none"
            ch.series.append(s2)

            if not ok.empty:
                cols = list(smp.columns)
                sc, sr = cols.index("conc_calc") + 1, cols.index("response") + 1
                r0 = s0 + 2                      # first sample data row (1-based)
                first = r0
                last = r0 + len(smp) - 1
                if len(ok) == len(smp):
                    s3 = Series(Reference(ws, min_col=sr, min_row=first, max_row=last),
                                Reference(ws, min_col=sc, min_row=first, max_row=last),
                                title="Samples")
                    s3.marker.symbol = "x"
                    s3.marker.size = 8
                    s3.graphicalProperties.line.noFill = True
                    ch.series.append(s3)
            ws.add_chart(ch, "O2")

        if settings:
            m = pd.DataFrame({"setting": list(settings.keys()),
                              "value": [str(v) for v in settings.values()]})
            _xl_df(m).to_excel(xw, sheet_name=_sheet_name("Method", used), index=False)
    return buf.getvalue()

       
   

