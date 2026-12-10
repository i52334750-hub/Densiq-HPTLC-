"""DensiQ core: universal HPTLC band detection & single/multi-point quantification."""
import cv2
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_filter

SPOT_COLS = ["lane", "band", "x1", "x2", "y1", "y2", "cx", "cy"]
RESULT_COLS = ["lane", "band", "Rf", "Rf_start", "Rf_end", "peak_y",
               "height", "area", "area_pct"]
MODELS = ["Linear", "Linear (through origin)", "Quadratic"]


# --------------------------------------------------------------------------
# Image channel preparation for UV 254, UV 366, or Sprayed plates
# --------------------------------------------------------------------------
def prepare_plate_image(bgr_img, mode="UV 254 nm (dark bands on green)", rotate_deg=0):
    """Convert raw BGR image into a high-contrast 2D signal array (bright peaks = bands)."""
    if rotate_deg == 90:
        bgr_img = cv2.rotate(bgr_img, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        bgr_img = cv2.rotate(bgr_img, cv2.ROTATE_180)
    elif rotate_deg == 270:
        bgr_img = cv2.rotate(bgr_img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    if mode == "UV 254 nm (dark bands on green)":
        # Green channel gives peak fluorescence contrast on F254 silica plates
        gray = rgb[:, :, 1]
        signal = 255 - gray
    elif mode == "UV 366 nm (bright bands on dark)":
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        signal = gray.copy()
    elif mode == "Sprayed / Visible (dark bands on light)":
        # Luminance inverted so colored/dark bands become positive peaks
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        signal = 255 - gray
    else:  # Sprayed / Visible (bright bands on dark)
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        signal = gray.copy()

    return rgb, gray, signal.astype(float)


# --------------------------------------------------------------------------
# Lane detection & tight centering
# --------------------------------------------------------------------------
def _run_around(col, i, level):
    l = r = i
    while l > 0 and col[l - 1] >= level:
        l -= 1
    while r < len(col) - 1 and col[r + 1] >= level:
        r += 1
    return l, r


def _centre_on_signal(sig, y_front, y_origin, cl, cr, c0, wd):
    """Find x-centre of band inside [cl, cr] with tight drift limit so ruler marks aren't grabbed."""
    sub = sig[y_front:y_origin, cl:cr]
    if sub.shape[1] < 5:
        return c0
    col = uniform_filter1d(np.percentile(sub, 95, axis=0), 5)
    if col.max() - col.min() < 8:
        return c0
    x = np.arange(cl, cr)
    score = (col - col.min()) * (1.0 - 0.7 * np.abs(x - c0) / max(wd, 1.0))
    i = int(np.argmax(score))
    lo = col.min()
    l, r = _run_around(col, i, lo + 0.5 * (col[i] - lo))
    c = cl + (l + r) / 2.0
    # Restrict drift to +/- 8% of lane width so boxes never jump to neighbor lanes or rulers
    if abs(c - c0) > 0.08 * wd:
        return c0
    return c


def lane_windows(sig, y_front, y_origin, x0, x1, n_lanes=0, trim=0.22):
    y_front, y_origin, x0, x1 = int(y_front), int(y_origin), int(x0), int(x1)
    out = []
    if n_lanes and n_lanes > 0:
        edges = np.linspace(x0, x1, int(n_lanes) + 1)
        for i in range(int(n_lanes)):
            wd = edges[i + 1] - edges[i]
            c0 = (edges[i] + edges[i + 1]) / 2.0
            sl = max(0, int(edges[i] + 0.05 * wd))
            sr = min(sig.shape[1], int(edges[i + 1] - 0.05 * wd))
            c = _centre_on_signal(sig, y_front, y_origin, sl, sr, c0, wd)
            hw = max((0.5 - trim) * wd, 2.0)
            xl = int(max(x0, c - hw))
            xr = int(min(x1, max(c + hw, xl + 2)))
            out.append((i + 1, xl, xr, int(edges[i]), int(edges[i + 1])))
        return out

    # Auto-detect lanes from vertical projection
    col = np.percentile(sig[y_front:y_origin, x0:x1], 90, axis=0)
    k = max(5, (int(len(col) * 0.015) // 2) * 2 + 1)
    if len(col) > k:
        col = savgol_filter(col, k, 2)
    span = col.max() - col.min()
    if span <= 0:
        return []
    pk, _ = find_peaks(col - col.min(), prominence=0.12 * span,
                       distance=max(10, len(col) // 25))
    if len(pk) == 0:
        return []
    _, _, left, right = peak_widths(col - col.min(), pk, rel_height=0.5)
    for i, (l, r) in enumerate(zip(left, right)):
        wd = max(r - l, 6.0)
        xl = int(x0 + l + trim * wd)
        xr = int(x0 + r - trim * wd)
        out.append((i + 1, xl, max(xr, xl + 2),
                    int(max(x0, x0 + l - 0.15 * wd)),
                    int(min(x1, x0 + r + 0.15 * wd))))
    return out


# --------------------------------------------------------------------------
# Densitogram & Band Detection
# --------------------------------------------------------------------------
def _odd(n, lo, hi):
    n = int(max(lo, min(n, hi)))
    return n if n % 2 else n - 1


def _baseline(prof, method):
    if method == "rolling minimum":
        w = max(15, (len(prof) // 4) | 1)
        b = minimum_filter1d(prof, w, mode="nearest")
        b = uniform_filter1d(b, w, mode="nearest")
        return np.minimum(b, prof)
    return np.full_like(prof, np.percentile(prof, 10))


def lane_profile(sig, y_front, y_origin, xl, xr, smooth=7, baseline="percentile"):
    prof = sig[int(y_front):int(y_origin), int(xl):int(xr)].mean(axis=1)
    if smooth and smooth >= 5 and len(prof) > 5:
        w = _odd(smooth, 5, len(prof))
        prof = savgol_filter(prof, w, 3)
    return np.clip(prof - _baseline(prof, baseline), 0, None)


def find_bands(prof, sens_pct=6.0, min_dist=6, resolve_overlap=False, min_dip=0.12):
    n = len(prof)
    if n < 8 or prof.max() <= 3.0:
        return []
    pmax = prof.max()
    min_dist = max(1, int(min_dist))

    d2 = None
    if resolve_overlap:
        w = _odd(max(9, n // 35), 9, n)
        d2 = savgol_filter(prof, w, 3, deriv=2)
        sig = -d2
        if sig.max() <= 0:
            return []
        pk, _ = find_peaks(sig, prominence=max(sens_pct / 100.0 * sig.max(), 1e-9),
                           distance=min_dist)
        pk = np.array([p for p in pk if prof[p] >= max(3.0, 0.05 * pmax)], dtype=int)
    else:
        pk, _ = find_peaks(prof, prominence=max(3.0, sens_pct / 100.0 * pmax),
                           distance=min_dist)
    if len(pk) == 0:
        return []

    if not resolve_overlap and len(pk) > 1:
        keep = [int(pk[0])]
        for p in pk[1:]:
            q = keep[-1]
            if prof[q:p + 1].min() >= (1 - min_dip) * min(prof[q], prof[p]):
                if prof[p] > prof[q]:
                    keep[-1] = int(p)
            else:
                keep.append(int(p))
        pk = np.array(keep, dtype=int)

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
        seg = np.where(prof[sl:c + 1] <= 0.5 * h)[0]
        hl = sl + seg[-1] if len(seg) else sl
        seg = np.where(prof[c:sr + 1] <= 0.5 * h)[0]
        hr = c + seg[0] if len(seg) else sr
        l = max(sl, int(round(c - 2.0 * (c - hl))))
        r = min(sr, int(round(c + 2.0 * (hr - c))))
        bands.append((int(c), int(l), int(max(r, l + 1))))
    return bands


def _band_area(prof, l, r):
    seg = prof[l:r + 1].astype(float)
    if len(seg) < 2:
        return 0.0
    line = np.linspace(seg[0], seg[-1], len(seg))
    return float(trapezoid(np.clip(seg - line, 0, None)))


def _tight_y(prof, p, l, r, frac=0.25):
    lo, hi = p, p
    while lo > l and prof[lo - 1] >= frac * prof[p]:
        lo -= 1
    while hi < r and prof[hi + 1] >= frac * prof[p]:
        hi += 1
    return lo, hi


def _band_xrange(sig, y1, y2, cl, cr, xl, xr):
    seg = sig[int(y1):int(y2) + 1, cl:cr].mean(axis=0)
    seg = uniform_filter1d(seg, 3)
    seg = seg - np.percentile(seg, 10)
    a, b = max(xl - cl, 0), min(xr - cl, len(seg))
    if b - a < 2 or seg[a:b].max() <= 0:
        return xl, xr
    c = a + int(np.argmax(seg[a:b]))
    l, r = _run_around(seg, c, 0.25 * seg[c])
    pad = max(1, int(0.05 * (r - l)))
    return max(cl, cl + l - pad), min(cr, cl + r + pad)


def analyze(sig, y_front, y_origin, x0, x1, n_lanes=0, smooth=7,
            sens_pct=6.0, min_dist=6, baseline="percentile",
            resolve_overlap=False, min_strength_pct=5.0, edge_margin=0.05):
    """Detect bands across all lanes using adaptive per-lane + plate floor thresholding."""
    y_front, y_origin = int(y_front), int(y_origin)
    span = max(y_origin - y_front, 1)

    lanes, cand = {}, []
    for lane, xl, xr, cl, cr in lane_windows(sig, y_front, y_origin, x0, x1, n_lanes):
        prof = lane_profile(sig, y_front, y_origin, xl, xr, smooth, baseline)
        lanes[lane] = (prof, xl, xr, cl, cr)
        for p, l, r in find_bands(prof, sens_pct, min_dist, resolve_overlap):
            rf = (y_origin - (y_front + p)) / span
            if edge_margin <= rf <= 1.0 - edge_margin:
                cand.append((lane, p, l, r, float(prof[p])))

    global_max = max((c[4] for c in cand), default=0.0)
    global_floor = global_max * (min_strength_pct / 100.0)

    spots, res = [], []
    profiles = {lane: v[0] for lane, v in lanes.items()}
    for lane, (prof, xl, xr, cl, cr) in lanes.items():
        lane_cand = [c for c in cand if c[0] == lane]
        if not lane_cand:
            continue
        lane_max = max(c[4] for c in lane_cand)
        # Hybrid cutoff: removes noise in empty lanes while keeping real bands in weaker lanes
        cutoff = max(global_floor, 0.15 * lane_max)
        keep = [c for c in lane_cand if c[4] >= cutoff]
        keep.sort(key=lambda c: -c[1])  # origin (bottom) to front (top)

        areas = [_band_area(prof, l, r) for _, _, l, r, _ in keep]
        tot = sum(areas) or 1.0
        for k, ((_, p, l, r, hgt), a) in enumerate(zip(keep, areas), start=1):
            yp, yl, yr = y_front + p, y_front + l, y_front + r
            res.append(dict(
                lane=int(lane), band=k,
                Rf=round((y_origin - yp) / span, 3),
                Rf_start=round((y_origin - yr) / span, 3),
                Rf_end=round((y_origin - yl) / span, 3),
                peak_y=int(yp), height=round(hgt, 1),
                area=round(a, 1), area_pct=round(100.0 * a / tot, 1)))
            t1, t2 = _tight_y(prof, p, l, r)
            by1, by2 = y_front + t1, y_front + t2
            bx1, bx2 = _band_xrange(sig, by1, by2, cl, cr, xl, xr)
            spots.append(dict(lane=int(lane), band=k, x1=bx1, x2=bx2, y1=by1, y2=by2,
                              cx=(bx1 + bx2) / 2.0, cy=(by1 + by2) / 2.0))

    results = pd.DataFrame(res, columns=RESULT_COLS)
    results.attrs["cutoff"] = global_floor
    return pd.DataFrame(spots, columns=SPOT_COLS), profiles, results


# --------------------------------------------------------------------------
# Quantification (supports 1-point Standard Assay AND Multi-Point Calibration)
# --------------------------------------------------------------------------
def pick_band(results, lane, rf_target, rf_tol):
    g = results[results.lane == lane]
    g = g[(g.Rf - rf_target).abs() <= rf_tol]
    if g.empty:
        return None
    return g.loc[(g.Rf - rf_target).abs().idxmin()]


def _fit(x, y, model):
    if len(x) == 1 or model == "Linear (through origin)":
        denom = float((x * x).sum())
        slope = float((x * y).sum() / denom) if denom > 0 else 0.0
        return np.array([slope, 0.0])
    if model == "Quadratic" and len(x) >= 3:
        return np.polyfit(x, y, 2)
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
    return float(pos[np.argmin(np.abs(pos - (xmin + xmax) / 2.0))])


def quantify_analyte(results, lane_table, std_lanes, rf_target, rf_tol=0.05,
                     response="area", model="Linear"):
    """Quantify sample lanes using either 1 standard lane (single-point ratio)
    or multiple standard lanes (calibration curve)."""
    out = dict(stats=None, standards=pd.DataFrame(), samples=pd.DataFrame(),
               missing=[], fit_coef=None)

    std_rows = []
    for ln in std_lanes:
        row_match = lane_table[lane_table.lane == ln]
        if row_match.empty or pd.isna(row_match.iloc[0].conc):
            out["missing"].append(int(ln))
            continue
        r = row_match.iloc[0]
        b = pick_band(results, int(ln), rf_target, rf_tol)
        if b is None:
            out["missing"].append(int(ln))
            continue
        std_rows.append(dict(lane=int(ln), name=r.name, conc=float(r.conc),
                             Rf=b.Rf, response=float(b[response])))

    std = pd.DataFrame(std_rows, columns=["lane", "name", "conc", "Rf", "response"])
    out["standards"] = std
    if len(std) == 0:
        return out

    x = std.conc.to_numpy(float)
    y = std.response.to_numpy(float)
    effective_model = "Single-point (through origin)" if len(std) == 1 else model
    coef = _fit(x, y, model)
    fitted = np.polyval(coef, x)

    if len(std) >= 2:
        ss_res = float(((y - fitted) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        npar = 3 if (model == "Quadratic" and len(std) >= 3) else 2
        dof = len(x) - npar
        sy = float(np.sqrt(ss_res / dof)) if dof > 0 else np.nan
        slope = coef[0] if len(coef) == 2 else coef[1]
        lod = 3.3 * sy / slope if (slope and slope > 0 and not np.isnan(sy)) else np.nan
        loq = 10.0 * sy / slope if (slope and slope > 0 and not np.isnan(sy)) else np.nan
    else:
        r2, sy, lod, loq = np.nan, np.nan, np.nan, np.nan
        slope = coef[0]

    std["fitted"] = fitted
    std["conc_back"] = [_invert(coef, v, x.min(), x.max()) for v in y]
    std["recovery_pct"] = 100.0 * std.conc_back / std.conc
    out["standards"] = std.round(4)
    out["fit_coef"] = coef
    out["stats"] = dict(
        model=effective_model, n=len(std), r2=r2,
        slope=slope,
        intercept=coef[1] if len(coef) == 2 else coef[2],
        sy_x=sy, LOD=lod, LOQ=loq,
        range_min=float(x.min()), range_max=float(x.max()),
        mean_recovery=float(std.recovery_pct.mean()))

    sample_rows = []
    for r in lane_table[lane_table.role == "Sample"].itertuples():
        b = pick_band(results, int(r.lane), rf_target, rf_tol)
        if b is None:
            sample_rows.append(dict(lane=int(r.lane), name=r.name, Rf=np.nan,
                                    response=np.nan, conc_calc=np.nan,
                                    status="no band at Rf"))
            continue
        c = _invert(coef, float(b[response]), x.min(), x.max())
        if len(std) == 1:
            status = "single-point assay"
        elif x.min() <= c <= x.max():
            status = "within range"
        elif c > x.max():
            status = "above range"
        else:
            status = "below range"
        sample_rows.append(dict(lane=int(r.lane), name=r.name, Rf=b.Rf,
                                response=float(b[response]), conc_calc=c, status=status))
    out["samples"] = pd.DataFrame(sample_rows).round(4)
    return out
       
   

