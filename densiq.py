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
def _run_around(col, i, level):
    l = r = i
    while l > 0 and col[l - 1] >= level:
        l -= 1
    while r < len(col) - 1 and col[r + 1] >= level:
        r += 1
    return l, r


def _centre_on_signal(gray, y_front, y_origin, cl, cr, c0, wd):
    """x-centre of the darkest band column inside the search range [cl, cr]."""
    sub = gray[y_front:y_origin, cl:cr].astype(float)
    if sub.shape[1] < 5:
        return c0
    col = uniform_filter1d(np.percentile(sub, 98, axis=0), 5)
    if col.max() - col.min() < 10:                       # empty lane
        return c0
    x = np.arange(cl, cr)
    score = (col - col.min()) * (1 - 0.5 * np.abs(x - c0) / wd)
    i = int(np.argmax(score))
    lo = col.min()
    l, r = _run_around(col, i, lo + 0.5 * (col[i] - lo))
    return cl + (l + r) / 2.0


def lane_windows(gray, y_front, y_origin, x0, x1, n_lanes=0, trim=0.2):
    """Return [(lane, xl, xr, cell_l, cell_r)]. The scan window follows the
    real band position inside each lane, so a slightly off lane grid still works."""
    y_front, y_origin, x0, x1 = int(y_front), int(y_origin), int(x0), int(x1)
    out = []
    if n_lanes and n_lanes > 0:
        edges = np.linspace(x0, x1, int(n_lanes) + 1)
        for i in range(int(n_lanes)):
            wd = edges[i + 1] - edges[i]
            c0 = (edges[i] + edges[i + 1]) / 2
            sl = max(0, int(edges[i] - 0.2 * wd))
            sr = min(gray.shape[1], int(edges[i + 1] + 0.2 * wd))
            c = _centre_on_signal(gray, y_front, y_origin, sl, sr, c0, wd)
            if not (edges[i] <= c <= edges[i + 1]):      # belongs to a neighbour
                c = c0
            hw = (0.5 - trim) * wd
            xl = int(c - hw)
            out.append((i + 1, xl, max(int(c + hw), xl + 1), sl, sr))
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
    for i, (l, r) in enumerate(zip(left, right)):
        wd = r - l
        xl = int(x0 + l + trim * wd)
        xr = int(x0 + r - trim * wd)
        out.append((i + 1, xl, max(xr, xl + 1),
                    int(max(0, x0 + l - 0.3 * wd)),
                    int(min(gray.shape[1], x0 + r + 0.3 * wd))))
    return out


def _tight_y(prof, p, l, r, frac=0.25):
    """Visible top/bottom of a band (rows, relative to the profile), used only
    for drawing the box. Areas still use the wider l..r range."""
    lo, hi = p, p
    while lo > l and prof[lo - 1] >= frac * prof[p]:
        lo -= 1
    while hi < r and prof[hi + 1] >= frac * prof[p]:
        hi += 1
    return lo, hi

def _band_xrange(gray, y1, y2, cl, cr, xl, xr):
    """Horizontal extent of one band, so its box hugs the band itself."""
    seg = gray[int(y1):int(y2) + 1, cl:cr].astype(float).mean(axis=0)
    seg = uniform_filter1d(seg, 3)
    seg = seg - np.percentile(seg, 10)
    a, b = max(xl - cl, 0), min(xr - cl, len(seg))
    if b - a < 2 or seg[a:b].max() <= 0:
        return xl, xr
    c = a + int(np.argmax(seg[a:b]))
    l, r = _run_around(seg, c, 0.25 * seg[c])
    pad = max(1, int(0.05 * (r - l)))
    return cl + l - pad, cl + r + pad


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
def find_bands(prof, sens_pct=5.0, min_dist=4, resolve_overlap=False, min_dip=0.12):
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

    # a dark band with a flat or noisy top is one band, not two: merge
    # neighbours whose valley is shallower than min_dip of the smaller peak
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
        # half-height edges, then widened to about +/-2.3 sigma so the whole
        # band is integrated but a smear tail cannot stretch the box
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
    line = np.linspace(seg[0], seg[-1], len(seg))      # valley-to-valley baseline
    return float(trapezoid(np.clip(seg - line, 0, None)))


# --------------------------------------------------------------------------
# Whole plate
# --------------------------------------------------------------------------
def analyze(gray, y_front, y_origin, x0, x1, n_lanes=0, smooth=7,
            sens_pct=5.0, min_dist=4, baseline="percentile",
            resolve_overlap=False, min_strength_pct=20.0, edge_margin=0.05):
    """Scan every lane and detect real bands only, each one separately.

    min_strength_pct : a band is kept only if its height is at least this %
                       of the strongest band on the whole plate. This removes
                       noise, faint streaks, ruler ticks and empty-lane junk.
    edge_margin      : ignore anything within this Rf distance of the origin
                       or the solvent front.

    Returns (spots, profiles, results); results.attrs["cutoff"] holds the
    height cutoff that was applied.
    """
    y_front, y_origin = int(y_front), int(y_origin)
    span = max(y_origin - y_front, 1)

    # pass 1: candidate bands in every lane
    lanes, cand = {}, []
    for lane, xl, xr, cl, cr in lane_windows(gray, y_front, y_origin, x0, x1, n_lanes):
        prof = lane_profile(gray, y_front, y_origin, xl, xr, smooth, baseline)
        lanes[lane] = (prof, xl, xr, cl, cr)
        for p, l, r in find_bands(prof, sens_pct, min_dist, resolve_overlap):
            rf = (y_origin - (y_front + p)) / span
            if edge_margin <= rf <= 1 - edge_margin:
                cand.append((lane, p, l, r, float(prof[p])))

    ref = max((c[4] for c in cand), default=0.0)
    cutoff = ref * min_strength_pct / 100.0

    # pass 2: keep only the real bands, number them, measure them
    spots, res = [], []
    profiles = {lane: v[0] for lane, v in lanes.items()}
    for lane, (prof, xl, xr, cl, cr) in lanes.items():
        keep = [c for c in cand if c[0] == lane and c[4] >= cutoff]
        keep.sort(key=lambda c: -c[1])                  # bottom (origin) first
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
                area=round(a, 1), area_pct=round(100 * a / tot, 1)))
            # tight box that hugs the visible band (drawing only)
            t1, t2 = _tight_y(prof, p, l, r)
            by1, by2 = y_front + t1, y_front + t2
            bx1, bx2 = _band_xrange(gray, by1, by2, cl, cr, xl, xr)
            spots.append(dict(lane=int(lane), band=k, x1=bx1, x2=bx2, y1=by1, y2=by2,
                              cx=(bx1 + bx2) / 2, cy=(by1 + by2) / 2))

    results = pd.DataFrame(res, columns=RESULT_COLS)
    results.attrs["cutoff"] = cutoff
    return pd.DataFrame(spots, columns=SPOT_COLS), profiles, results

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

       
   


# --------------------------------------------------------------------------
# Multi-compound quantification (added): several standards -> unknown lanes
# --------------------------------------------------------------------------
def _applies(s, name):
    """Does a standard lane's 'standard_of' text cover this compound?
    Blank or 'All' = every compound; otherwise a comma-separated list."""
    s = "" if (s is None or (isinstance(s, float) and np.isnan(s))) else str(s)
    items = [x.strip().lower() for x in s.split(",") if x.strip()]
    return (not items) or "all" in items or name.strip().lower() in items


def multi_quant(results, table, compounds, response="area", model="Linear"):
    """Quantify every compound in every sample lane.

    table     : lane, name, role (Standard/Sample/Ignore), conc, volume,
                dilution, standard_of
                conc      = concentration of the standard solution (e.g. ug/mL)
                volume    = volume applied on the plate (uL)
                dilution  = dilution factor of a sample (1 = not diluted)
    compounds : compound, rf, tol
    The calibration is amount per band (conc x volume) vs peak response.
    The unknown's amount is divided by its applied volume and multiplied by its
    dilution factor to give the concentration of the original sample.
    Returns dict(per_compound={name: linearity output}, long=DataFrame,
                 summary=DataFrame)
    """
    t = table.copy().reset_index(drop=True)
    vol = pd.to_numeric(t["volume"], errors="coerce").fillna(1.0)
    vol = vol.where(vol > 0, 1.0)
    dil = pd.to_numeric(t["dilution"], errors="coerce").fillna(1.0)
    dil = dil.where(dil > 0, 1.0)
    vol_by = dict(zip(t.lane.astype(int), vol))
    dil_by = dict(zip(t.lane.astype(int), dil))
    conc_num = pd.to_numeric(t["conc"], errors="coerce")

    per, rows = {}, []
    for c in compounds.itertuples():
        name = "" if pd.isna(c.compound) else str(c.compound).strip()
        if not name or pd.isna(c.rf):
            continue
        tol = 0.05 if pd.isna(c.tol) else float(c.tol)
        is_std = ((t.role == "Standard") & conc_num.notna()
                  & t.standard_of.apply(lambda s: _applies(s, name)))
        t2 = pd.DataFrame({
            "lane": t.lane, "name": t.name,
            "conc": (conc_num * vol).where(is_std),
            "role": np.where(is_std, "Standard",
                             np.where(t.role == "Sample", "Sample", "Ignore"))})
        out = linearity(results, t2, float(c.rf), tol, response, model)
        per[name] = out
        for r in out["samples"].itertuples():
            lane = int(r.lane)
            amount = r.conc_calc
            conc = (amount / vol_by[lane] * dil_by[lane]
                    if pd.notna(amount) else np.nan)
            rows.append(dict(lane=lane, sample=r.name, compound=name, Rf=r.Rf,
                             amount_per_band=amount, conc=conc, status=r.status))
    long = pd.DataFrame(rows, columns=["lane", "sample", "compound", "Rf",
                                       "amount_per_band", "conc", "status"]).round(4)
    if long.empty:
        summary = pd.DataFrame(columns=["lane", "sample"])
    else:
        summary = (long.pivot_table(index=["lane", "sample"], columns="compound",
                                    values="conc", aggfunc="first")
                   .reset_index())
        summary.columns.name = None
    return dict(per_compound=per, long=long, summary=summary)


       
   
