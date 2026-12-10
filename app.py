import hashlib
import itertools

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from densiq import (CHANNELS, LAB_AB, MODELS, MODES, UV254, UV366, VIS,
                    DEFAULT_DARK, align_plate, analyze, build_excel,
                    detect_plate_corners, extract_signal, linearity,
                    order_corners, suggest_targets)

st.set_page_config(page_title="DensiQ", layout="wide")


def show_image(col, img):
    """st.image that fills its column on old and new Streamlit versions."""
    try:
        col.image(img, width="stretch")
    except Exception:
        col.image(img, use_container_width=True)

st.title("DensiQ: HPTLC densitometry")

up = st.file_uploader("Upload HPTLC plate photo", type=["png", "jpg", "jpeg"])
if up is None:
    st.info("Upload a plate image to begin.")
    st.stop()

raw = up.getvalue()
img_id = hashlib.md5(raw).hexdigest()[:10]


@st.cache_data(show_spinner=False)
def load_image(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


@st.cache_data(show_spinner=False)
def auto_corners(data):
    return detect_plate_corners(load_image(data))


orig = load_image(raw)
if orig is None:
    st.error("Could not read this image. Try a PNG or JPG.")
    st.stop()
oh, ow = orig.shape[:2]

# ------------------------------------------------------------------ sidebar
sb = st.sidebar

# ---- 1. detection mode ----
sb.header("1. Detection mode")
mode = sb.selectbox("Visualization mode", MODES, index=0)
channel, od, linearize = "Gray (luminance)", False, False
if mode == UV254:
    sb.caption("Green channel. Analytes quench the plate fluorescence and "
               "appear as dark bands on a bright green plate.")
elif mode == UV366:
    sb.caption("Luminance. Fluorescent analytes appear as bright bands on a "
               "dark plate.")
else:
    channel = sb.selectbox("Channel", CHANNELS, index=0,
                           help="Pick the channel with the best contrast for "
                                "your reagent. a* suits red/green shifts, b* "
                                "yellow/blue shifts.")
    if channel in LAB_AB:
        sb.caption("a* and b* are signed colour axes. Check the preview and "
                   "set the polarity below so bands are the high signal.")
    else:
        od = sb.checkbox("Optical density: -log10(I/I0)", value=False,
                         help="Absorbance-like signal, closer to linear with "
                              "amount. I0 is the plate background.")
        linearize = sb.checkbox("Linearize sRGB first", value=False,
                                help="Removes the gamma curve before taking the "
                                     "channel. Recommended with optical density.",
                                disabled=False)
bands_dark = sb.checkbox("Bands darker than the plate",
                         value=DEFAULT_DARK[mode], key=f"dark_{mode}",
                         disabled=(od and mode == VIS),
                         help="Untick for bright bands on a dark plate. "
                              "Always on for optical density.")

# ---- 2. alignment ----
sb.header("2. Plate alignment")
align_mode = sb.radio("Deskew", ["Off", "Auto-detect plate", "Manual 4 corners"],
                      help="Perspective-corrects a tilted photo so the origin "
                           "and solvent front become horizontal lines.")
det = auto_corners(raw)
corners = None
if align_mode == "Auto-detect plate":
    if det is None:
        sb.warning("No plate outline found. Use Manual 4 corners, or turn "
                   "deskew off.")
    else:
        corners = det
elif align_mode == "Manual 4 corners":
    base_c = det if det is not None else np.array(
        [[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float32)
    base_c = order_corners(base_c)
    sb.caption("Corner positions in the original photo (px). See the preview "
               "in the main panel.")
    pts = []
    for i, nm in enumerate(["Top-left", "Top-right", "Bottom-right", "Bottom-left"]):
        cx = sb.slider(f"{nm} x", 0, ow - 1, int(base_c[i, 0]), key=f"c{i}x_{img_id}")
        cy = sb.slider(f"{nm} y", 0, oh - 1, int(base_c[i, 1]), key=f"c{i}y_{img_id}")
        pts.append((cx, cy))
    corners = np.array(pts, np.float32)

rot90 = sb.selectbox("Rotate (clockwise)", [0, 90, 180, 270], index=0,
                     format_func=lambda d: f"{d}°",
                     help="Solvent front must be at the top, origin at the bottom.")
fine = sb.slider("Fine rotation (°)", -10.0, 10.0, 0.0, 0.1,
                 help="Small correction when the lanes still lean.")
margin = sb.slider("Trim plate edges (%)", 0.0, 15.0, 0.0, 0.5,
                   help="Crops the glass rim or plate border after deskewing.")

plate = align_plate(orig, corners, rot90, fine, margin)
h, w = plate.shape[:2]

# ---- 3. illumination ----
sb.header("3. Illumination")
illum = sb.checkbox("2D background correction", value=False,
                    help="Estimates the lamp and plate background across the "
                         "whole plate (bands removed) and flattens it, so "
                         "lanes at the edge are not weaker than central ones.")
illum_method, illum_scale = "Auto", 0
if illum:
    illum_method = sb.selectbox("Method", ["Auto", "Divide", "Subtract"],
                                help="Divide fixes uneven lamp intensity "
                                     "(multiplicative). Subtract fixes an "
                                     "uneven offset. Auto uses Divide (Subtract for a*/b*).")
    illum_scale = sb.slider("Background scale (px)", 0, int(min(h, w)), 0, 10,
                            help="Must be larger than the widest band or the "
                                 "band is subtracted too. 0 = 20 % of the "
                                 "plate's short side.")

ana, info = extract_signal(plate, mode, channel, od, linearize, bands_dark,
                           illum, illum_method, illum_scale)
unit = "OD x 255" if info["od"] else "Intensity"
if info["illum"] and info["nonuniformity"] is not None:
    sb.caption(f"Background variation across plate: {info['nonuniformity']:.1f} %")

# ---- 4. plate geometry ----
tag = f"{img_id}_{h}x{w}"
sb.header("4. Plate settings")
y_front = sb.slider("Solvent front (y px)", 0, h - 1, int(h * 0.15), key=f"yf_{tag}")
y_origin = sb.slider("Origin (y px)", 0, h - 1, int(h * 0.90), key=f"yo_{tag}")
x_rng = sb.slider("Plate x-range (px)", 0, w - 1, (int(w * 0.05), int(w * 0.95)),
                  key=f"xr_{tag}")
n_lanes = sb.number_input("Number of lanes (0 = auto)", 0, 30, 7)

# ---- 5. detection ----
sb.header("5. Band detection")
sens = sb.slider("Sensitivity: min band prominence (%)", 1, 50, 5,
                 help="Lower = finds weaker bands and splits close bands more. "
                      "Higher = fewer, stronger bands only.")
min_dist = sb.slider("Min distance between bands (px)", 1, 60, 6,
                     help="Lower this if two close bands are still merged.")
smooth = sb.slider("Smoothing window (px)", 1, 41, 7, step=2,
                   help="Below 5 = off. Smaller values keep close bands separate.")
resolve = sb.checkbox("Resolve overlapping / shoulder bands", value=False,
                      help="Uses the 2nd derivative to find bands that have no "
                           "valley between them. Try this if bands still merge.")
base = sb.selectbox("Baseline", ["percentile", "rolling minimum"])

# ------------------------------------------------------- alignment preview
rgb_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
rgb = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
if align_mode != "Off" or rot90 or fine or margin:
    with st.expander("Alignment preview", expanded=(align_mode == "Manual 4 corners")):
        p1, p2 = st.columns(2)
        prev = rgb_orig.copy()
        t = max(2, int(max(oh, ow) / 300))
        if corners is not None:
            cc = order_corners(corners).astype(np.int32)
            cv2.polylines(prev, [cc.reshape(-1, 1, 2)], True, (255, 0, 0), t)
            for i, (x, y) in enumerate(cc):
                cv2.circle(prev, (int(x), int(y)), 3 * t, (255, 255, 0), -1)
                cv2.putText(prev, str(i + 1), (int(x) + 4 * t, int(y) - 4 * t),
                            cv2.FONT_HERSHEY_SIMPLEX, t * 0.6, (255, 255, 0), t)
        p1.caption("Original with plate outline (corners 1-4: TL, TR, BR, BL)")
        show_image(p1, prev)
        p2.caption("Aligned plate (origin should be a horizontal line at the bottom)")
        show_image(p2, rgb)

if y_origin - y_front < 20:
    st.warning("Origin must be well below the solvent front. Adjust the sliders.")
    st.stop()

spots, profiles, results = analyze(ana, y_front, y_origin, x_rng[0], x_rng[1],
                                   int(n_lanes), smooth, sens, min_dist, base,
                                   resolve)
if results.empty:
    st.warning("No bands detected. Lower the sensitivity value, check the "
               "origin / front lines, or flip the 'Bands darker than the "
               "plate' checkbox.")
    st.stop()

tab1, tab2 = st.tabs(["Bands and densitograms", "Linearity and quantification"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.caption(f"{len(results)} bands detected in {results.lane.nunique()} lanes. "
               "Labels read L<lane>-<band>, with band 1 nearest the origin. "
               f"Mode: {mode}"
               + (f", channel {info['channel']}" if mode == VIS else "")
               + (", optical density" if info["od"] else "")
               + (f", illumination {info['illum_method'].lower()}" if info["illum"] else "")
               + ".")
    c1, c2 = st.columns(2)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(rgb)
    cols = itertools.cycle(["yellow", "lime", "cyan", "magenta", "orange"])
    for _, r in spots.iterrows():
        ec = next(cols)
        ax.add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1,
                                   fill=False, ec=ec, lw=1.2))
        ax.text(r.x2 + 2, r.cy, f"L{int(r.lane)}-{int(r.band)}", color=ec,
                fontsize=6, va="center")
    for xe in np.linspace(x_rng[0], x_rng[1], int(n_lanes) + 1) if n_lanes > 0 else []:
        ax.axvline(xe, c="orange", lw=0.5, ls=":")
    ax.axhline(y_origin, c="lime", ls="--")
    ax.axhline(y_front, c="red", ls="--")
    ax.axis("off")
    c1.subheader("Detected bands")
    c1.pyplot(fig)
    plt.close(fig)

    lanes = sorted(profiles)
    rf_axis = (y_origin - (np.arange(y_origin - y_front) + y_front)) / (y_origin - y_front)
    c2.subheader("Densitogram")
    sel = c2.selectbox("Lane", ["All lanes"] + lanes, index=0)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    for lane in (lanes if sel == "All lanes" else [sel]):
        p = profiles[lane]
        ax2.plot(rf_axis[:len(p)], p, label=f"L{lane}")
        if sel != "All lanes":
            g = results[results.lane == lane]
            ax2.scatter(g.Rf, g.height, c="red", zorder=3)
            for _, b in g.iterrows():
                ax2.axvspan(b.Rf_start, b.Rf_end, alpha=0.12)
                ax2.annotate(f"{int(b.band)}", (b.Rf, b.height),
                             textcoords="offset points", xytext=(0, 6), ha="center")
    ax2.set_xlabel("Rf")
    ax2.set_ylabel(unit)
    ax2.legend(fontsize=7)
    c2.pyplot(fig2)
    plt.close(fig2)

    st.subheader("Peak areas and Rf (every band)")
    st.dataframe(results)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("1. Say which lanes are standards and enter their concentration")
    st.caption("Use the same unit for all (for example ng/band). Mark the other "
               "lanes Sample or Ignore. If a mixed standard holds different "
               "amounts of each analyte, set the factor per analyte in step 2.")
    base_tbl = pd.DataFrame({
        "lane": lanes,
        "name": [f"Lane {l}" for l in lanes],
        "role": ["Sample"] * len(lanes),
        "conc": [np.nan] * len(lanes)})
    ed = st.data_editor(
        base_tbl, hide_index=True, disabled=["lane"], key=f"lin_ed_{len(lanes)}",
        column_config={
            "role": st.column_config.SelectboxColumn(
                "role", options=["Standard", "Sample", "Ignore"], required=True),
            "conc": st.column_config.NumberColumn("conc (standard only)")})

    st.subheader("2. Choose the band(s) to quantify")
    st.caption("One row per analyte. Add rows with the + at the bottom of the "
               "table. Each analyte gets its own calibration curve.")
    first_std = ed[(ed.role == "Standard") & ed.conc.notna()].lane.tolist()
    pool = results[results.lane.isin(first_std)] if first_std else results
    default_rf = round(float(pool.loc[pool.area.idxmax(), "Rf"]), 2)

    TCOLS = ["analyte", "target_Rf", "Rf_tol", "response", "model", "conc_factor"]
    if st.session_state.get("tgt_img") != tag:
        st.session_state.tgt_df = pd.DataFrame(
            [["Analyte 1", default_rf, 0.05, "area", "Linear", 1.0]], columns=TCOLS)
        st.session_state.tgt_ver = st.session_state.get("tgt_ver", 0) + 1
        st.session_state.tgt_img = tag

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Suggest from plate",
                 help="Adds the Rf of bands that recur in at least half of the lanes."):
        sug = suggest_targets(results)
        if sug:
            st.session_state.tgt_df = pd.DataFrame(
                [[f"Analyte {i + 1}", rf, 0.05, "area", "Linear", 1.0]
                 for i, rf in enumerate(sug)], columns=TCOLS)
            st.session_state.tgt_ver += 1
            st.rerun()
        else:
            st.info("No band recurs across enough lanes. Enter the Rf values by hand.")
    if b2.button("Reset to strongest band"):
        st.session_state.tgt_df = pd.DataFrame(
            [["Analyte 1", default_rf, 0.05, "area", "Linear", 1.0]], columns=TCOLS)
        st.session_state.tgt_ver += 1
        st.rerun()

    tg = st.data_editor(
        st.session_state.tgt_df, hide_index=True, num_rows="dynamic",
        key=f"tgt_ed_{st.session_state.tgt_ver}",
        column_config={
            "analyte": st.column_config.TextColumn("Analyte name"),
            "target_Rf": st.column_config.NumberColumn(
                "Target Rf", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"),
            "Rf_tol": st.column_config.NumberColumn(
                "Rf tolerance (±)", min_value=0.01, max_value=0.30, step=0.01,
                format="%.2f"),
            "response": st.column_config.SelectboxColumn(
                "Response", options=["area", "height"]),
            "model": st.column_config.SelectboxColumn("Calibration model",
                                                      options=MODELS),
            "conc_factor": st.column_config.NumberColumn(
                "Std conc factor", min_value=0.0, step=0.1,
                help="Standard amount of this analyte = conc x factor.")})

    # clean the analyte rows
    specs, seen = [], {}
    for r in tg.itertuples(index=False):
        if pd.isna(r.target_Rf):
            continue
        nm = str(r.analyte).strip() if isinstance(r.analyte, str) and str(r.analyte).strip() \
            else f"Analyte {len(specs) + 1}"
        seen[nm] = seen.get(nm, 0) + 1
        if seen[nm] > 1:
            nm = f"{nm} ({seen[nm]})"
        fac = 1.0 if pd.isna(r.conc_factor) or r.conc_factor <= 0 else float(r.conc_factor)
        specs.append(dict(
            name=nm, rf=float(r.target_Rf),
            tol=0.05 if pd.isna(r.Rf_tol) else float(r.Rf_tol),
            response=r.response if r.response in ("area", "height") else "area",
            model=r.model if r.model in MODELS else "Linear", factor=fac))

    if not specs:
        st.info("Add at least one analyte row with a target Rf.")
        st.stop()

    runs = []
    for s in specs:
        tbl = ed.copy()
        tbl["conc"] = tbl["conc"] * s["factor"]
        out = linearity(results, tbl, s["rf"], s["tol"], s["response"], s["model"])
        runs.append(dict(name=s["name"], rf=s["rf"], tol=s["tol"],
                         response=s["response"], model=s["model"], out=out))

    def show_analyte(run):
        out, resp = run["out"], run["response"]
        if out["missing"]:
            st.warning("No band found near the target Rf in standard lane(s) "
                       f"{out['missing']}. Increase the tolerance or change the target Rf.")
        st_ = out["stats"]
        if st_ is None:
            st.info("Mark at least 2 lanes as Standard, enter their concentrations "
                    "(3 or more is better for linearity), and pick a target Rf that "
                    "matches a band in those lanes.")
            return
        std = out["standards"]
        if st_["n"] < 3:
            st.warning("Only 2 standards: R² will always be 1. Use at least 3 "
                       "levels to judge linearity.")
        st.markdown("**Linearity**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R²", f"{st_['r2']:.4f}")
        m2.metric("Slope", f"{st_['slope']:.4g}")
        m3.metric("Intercept", f"{st_['intercept']:.4g}")
        m4.metric("Std levels", st_["n"])
        if not np.isnan(st_["LOD"]):
            n1, n2, n3, n4 = st.columns(4)
            n1.metric("LOD", f"{st_['LOD']:.3g}")
            n2.metric("LOQ", f"{st_['LOQ']:.3g}")
            n3.metric("Mean recovery %", f"{st_['mean_recovery']:.1f}")
            n4.metric("SD of residuals", f"{st_['sy_x']:.3g}")
        st.caption("LOD = 3.3 σ / slope and LOQ = 10 σ / slope, where σ is the "
                   "residual standard deviation of the fit.")

        g1, g2 = st.columns(2)
        coef = out["fit_coef"]
        xx = np.linspace(0, std.conc.max() * 1.05, 100)
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        ax3.scatter(std.conc, std.response, zorder=3, label="Standards")
        ax3.plot(xx, np.polyval(coef, xx), "--", label="Fit")
        smp = out["samples"]
        if not smp.empty:
            ok = smp.dropna(subset=["conc_calc"])
            ax3.scatter(ok.conc_calc, ok.response, marker="x", c="red",
                        zorder=4, label="Samples")
        ax3.set_xlabel("Concentration")
        ax3.set_ylabel(f"Peak {resp}")
        eq = (f"y = {coef[0]:.4g}x² + {coef[1]:.4g}x + {coef[2]:.4g}"
              if len(coef) == 3 else f"y = {coef[0]:.4g}x + {coef[1]:.4g}")
        ax3.set_title(f"{run['name']}\n{eq}   R² = {st_['r2']:.4f}", fontsize=9)
        ax3.legend(fontsize=8)
        g1.pyplot(fig3)
        plt.close(fig3)

        fig4, ax4 = plt.subplots(figsize=(5, 4))
        ax4.axhline(0, c="grey", lw=0.8)
        ax4.stem(std.conc, std.response - std.fitted)
        ax4.set_xlabel("Concentration")
        ax4.set_ylabel("Residual")
        ax4.set_title("Residuals (should scatter around 0)", fontsize=9)
        g2.pyplot(fig4)
        plt.close(fig4)

        st.markdown("**Standards: back-calculated check**")
        st.dataframe(std)
        st.markdown("**Sample concentrations**")
        if smp.empty:
            st.info("No lanes are marked Sample.")
        else:
            st.dataframe(smp)
            if (smp.status != "within range").any():
                st.caption("Samples outside the standard range are extrapolated. "
                           "Dilute or re-spot them to fall inside the range.")

    st.subheader("3. Calibration and results")
    if len(runs) == 1:
        show_analyte(runs[0])
    else:
        for tab, run in zip(st.tabs([r["name"] for r in runs]), runs):
            with tab:
                show_analyte(run)

    good = [r for r in runs if r["out"]["stats"] is not None]
    if len(runs) > 1 and good:
        st.subheader("Summary of all analytes")
        summ = pd.DataFrame([dict(
            analyte=r["name"], target_Rf=r["rf"], response=r["response"],
            model=r["out"]["stats"]["model"], n=r["out"]["stats"]["n"],
            R2=r["out"]["stats"]["r2"], slope=r["out"]["stats"]["slope"],
            LOD=r["out"]["stats"]["LOD"], LOQ=r["out"]["stats"]["LOQ"],
            range=f"{r['out']['stats']['range_min']:g} - {r['out']['stats']['range_max']:g}",
        ) for r in good]).round(4)
        st.dataframe(summ, hide_index=True)

        wide = None
        for r in good:
            s = r["out"]["samples"]
            if s.empty or "conc_calc" not in s:
                continue
            s = s[["lane", "name", "conc_calc"]].rename(columns={"conc_calc": r["name"]})
            wide = s if wide is None else wide.merge(s, on=["lane", "name"], how="outer")
        if wide is not None:
            st.markdown("**Sample concentrations, all analytes**")
            st.dataframe(wide, hide_index=True)

    # ---------------------------------------------------------- export
    if good:
        settings = {
            "Detection mode": mode, "Channel": info["channel"],
            "Optical density": info["od"], "Linearized sRGB": linearize,
            "Bands darker than plate": info["bands_dark"],
            "Deskew": align_mode, "Rotation (deg cw)": rot90,
            "Fine rotation (deg)": fine, "Edge trim (%)": margin,
            "Illumination correction": info["illum_method"] if info["illum"] else "Off",
            "Solvent front y (px)": y_front, "Origin y (px)": y_origin,
            "Plate x-range (px)": f"{x_rng[0]}-{x_rng[1]}", "Lanes": int(n_lanes),
            "Sensitivity (%)": sens, "Min distance (px)": min_dist,
            "Smoothing (px)": smooth, "Resolve overlap": resolve, "Baseline": base,
            "Signal unit": unit}
        xl_bytes = build_excel(results, runs, settings)
        all_smp = pd.concat(
            [r["out"]["samples"].assign(analyte=r["name"]) for r in good
             if not r["out"]["samples"].empty], ignore_index=True) \
            if any(not r["out"]["samples"].empty for r in good) else pd.DataFrame()
        d1, d2, d3 = st.columns(3)
        d1.download_button("Download samples CSV", all_smp.to_csv(index=False),
                           "DensiQ_samples.csv")
        d2.download_button("Download all bands CSV", results.to_csv(index=False),
                           "DensiQ_bands.csv")
        d3.download_button("Download Excel report", xl_bytes, "DensiQ_results.xlsx")



 
