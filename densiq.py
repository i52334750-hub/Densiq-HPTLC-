"""DensiQ core: lane scanning, individual band detection, linearity/quantification."""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_filter

SPOT_COLS = ["lane", "band", "x1", "x2", "y1", "y2", "cx", "cy"]
RESULT_COLS = ["lane", "band", "Rf", "Rf_start", "Rf_end", "peak_y",
               "height", "area", "area_pct"]


# --------------------------------------------------------------------------
# Lanes
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Linearity and quantification
# --------------------------------------------------------------------------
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
