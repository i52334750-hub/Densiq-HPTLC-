import itertools
from io import BytesIO

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from densiq import MODELS, analyze, linearity, multi_quant

st.set_page_config(page_title="DensiQ", layout="wide")
st.title("DensiQ: HPTLC densitometry")

up = st.file_uploader("Upload HPTLC plate photo", type=["png", "jpg", "jpeg"])
if up is None:
    st.info("Upload a plate image to begin.")
    st.stop()

gray = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
if gray is None:
    st.error("Could not read this image. Try a PNG or JPG.")
    st.stop()
h, w = gray.shape

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.header("Plate settings")
y_front = sb.slider("Solvent front (y px)", 0, h - 1, int(h * 0.15))
y_origin = sb.slider("Origin (y px)", 0, h - 1, int(h * 0.90))
x_rng = sb.slider("Plate x-range (px)", 0, w - 1, (int(w * 0.05), int(w * 0.95)))
n_lanes = sb.number_input("Number of lanes (0 = auto)", 0, 30, 7)
dark = sb.checkbox("Dark bands on light plate", value=True)

sb.header("Band detection")
strength = sb.slider("Minimum band strength (% of strongest band)", 1, 80, 15,
                     help="Main de-clutter control. Bands weaker than this "
                          "percentage of the plate's strongest band are ignored. "
                          "Raise it to remove faint streaks and noise; lower it "
                          "to keep faint bands.")
edge = sb.slider("Ignore zone near origin and front (Rf)", 0.0, 0.30, 0.10, 0.01,
                 help="Bands closer than this to the origin or solvent front "
                      "are ignored.")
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

if y_origin - y_front < 20:
    st.warning("Origin must be well below the solvent front. Adjust the sliders.")
    st.stop()

ana = 255 - gray if dark else gray
spots, profiles, results = analyze(ana, y_front, y_origin, x_rng[0], x_rng[1],
                                   int(n_lanes), smooth, sens, min_dist, base,
                                   resolve, strength, edge)
if results.empty:
    st.warning("No bands detected. Lower the minimum band strength or the "
               "sensitivity value, or check the origin / front lines and the "
               "dark-bands checkbox.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Bands and densitograms", "Linearity and quantification",
                            "Multi-compound quantification"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.caption(f"{len(results)} bands detected in {results.lane.nunique()} lanes. "
               "Labels read L<lane>-<band>, with band 1 nearest the origin.")
    c1, c2 = st.columns(2)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(gray, cmap="gray")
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
    ax2.set_ylabel("Intensity")
    if sel != "All lanes":
        ax2.axhline(results.attrs.get("cutoff", 0), c="grey", ls=":", lw=1,
                    label="min strength")
    ax2.legend(fontsize=7)
    c2.pyplot(fig2)
    plt.close(fig2)

    st.subheader("Peak areas and Rf (every band)")
    st.dataframe(results)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("1. Say which lanes are standards and enter their concentration")
    st.caption("Use the same unit for all (for example ng/band). Mark the other "
               "lanes Sample or Ignore.")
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

    st.subheader("2. Choose the band to quantify")
    first_std = ed[(ed.role == "Standard") & ed.conc.notna()].lane.tolist()
    pool = results[results.lane.isin(first_std)] if first_std else results
    default_rf = float(pool.loc[pool.area.idxmax(), "Rf"])
    k1, k2, k3, k4 = st.columns(4)
    rf_t = k1.number_input("Target Rf of the drug band", 0.0, 1.0,
                           round(default_rf, 2), 0.01,
                           help="Default is the strongest band in the first standard lane.")
    rf_tol = k2.number_input("Rf tolerance (±)", 0.01, 0.30, 0.05, 0.01)
    resp = k3.selectbox("Response", ["area", "height"])
    model = k4.selectbox("Calibration model", MODELS)

    out = linearity(results, ed, rf_t, rf_tol, resp, model)

    if out["missing"]:
        st.warning("No band found near the target Rf in standard lane(s) "
                   f"{out['missing']}. Increase the tolerance or change the target Rf.")

    st_ = out["stats"]
    if st_ is None:
        st.info("Mark at least 2 lanes as Standard, enter their concentrations "
                "(3 or more is better for linearity), and pick a target Rf that "
                "matches a band in those lanes.")
    else:
        std = out["standards"]
        if st_["n"] < 3:
            st.warning("Only 2 standards: R² will always be 1. Use at least 3 "
                       "levels to judge linearity.")
        st.subheader("3. Linearity")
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
        ax3.set_title(f"{eq}\nR² = {st_['r2']:.4f}", fontsize=9)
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

        st.subheader("4. Sample concentrations")
        if smp.empty:
            st.info("No lanes are marked Sample.")
        else:
            st.dataframe(smp)
            if (smp.status != "within range").any():
                st.caption("Samples outside the standard range are extrapolated. "
                           "Dilute or re-spot them to fall inside the range.")

        # ---------------------------------------------------------- export
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            results.to_excel(xw, sheet_name="All bands", index=False)
            std.to_excel(xw, sheet_name="Standards", index=False)
            smp.to_excel(xw, sheet_name="Samples", index=False)
            pd.DataFrame([st_]).to_excel(xw, sheet_name="Linearity", index=False)
        d1, d2, d3 = st.columns(3)
        d1.download_button("Download samples CSV", smp.to_csv(index=False),
                           "DensiQ_samples.csv")
        d2.download_button("Download all bands CSV", results.to_csv(index=False),
                           "DensiQ_bands.csv")
        d3.download_button("Download Excel report", buf.getvalue(),
                           "DensiQ_results.xlsx")


# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Quantify the drug(s) in unknown lanes from several standards")
    st.caption("Mark standard lanes with their concentration and applied volume. "
               "List each compound with its Rf. The app builds one calibration per "
               "compound and reports its concentration in every sample lane.")

    st.markdown("**1. Compounds to quantify (name and Rf)**")
    if "mq_comp" not in st.session_state:
        st.session_state["mq_comp"] = pd.DataFrame({
            "compound": ["Drug 1"],
            "rf": [round(float(results.loc[results.area.idxmax(), "Rf"]), 2)],
            "tol": [0.05]})
    comp = st.data_editor(st.session_state["mq_comp"], num_rows="dynamic",
                          hide_index=True, key="mq_comp_ed")

    st.markdown("**2. Lanes: role, concentration, volume applied, dilution**")
    st.caption("Concentration of a standard, for example 100, 50, 10 (µg/mL). "
               "Volume is the µL applied. Dilution factor is for samples "
               "(1 = not diluted). 'standard_of' is the compound this standard is "
               "for; leave blank or write All if it contains every compound. "
               "For a mixed standard write names separated by commas.")
    lane_key = tuple(lanes)
    if st.session_state.get("mq_lane_key") != lane_key:
        st.session_state["mq_lane_key"] = lane_key
        st.session_state["mq_lanes"] = pd.DataFrame({
            "lane": lanes, "name": [f"Lane {l}" for l in lanes],
            "role": ["Sample"] * len(lanes), "conc": [np.nan] * len(lanes),
            "volume": [10.0] * len(lanes), "dilution": [1.0] * len(lanes),
            "standard_of": [""] * len(lanes)})
    mt = st.data_editor(
        st.session_state["mq_lanes"], hide_index=True, disabled=["lane"],
        key="mq_lane_ed",
        column_config={"role": st.column_config.SelectboxColumn(
            "role", options=["Standard", "Sample", "Ignore"], required=True)})

    q1, q2, q3 = st.columns(3)
    mq_resp = q1.selectbox("Response", ["area", "height"], key="mq_resp")
    mq_model = q2.selectbox("Calibration model", MODELS, key="mq_model")
    unit = q3.text_input("Concentration unit", "µg/mL", key="mq_unit")

    comp_ok = comp.dropna(subset=["compound", "rf"]) if len(comp) else comp
    if comp_ok.empty:
        st.info("Add at least one compound with its Rf.")
    elif not ((mt.role == "Standard") & mt.conc.notna()).any():
        st.info("Mark at least 2 lanes as Standard and enter their concentration.")
    else:
        mq = multi_quant(results, mt, comp_ok, mq_resp, mq_model)

        st.markdown("**3. Calibration of each compound**")
        cols = st.columns(max(1, min(3, len(mq["per_compound"]))))
        for i, (cname, o) in enumerate(mq["per_compound"].items()):
            with cols[i % len(cols)]:
                s_ = o["stats"]
                if s_ is None:
                    st.warning(f"{cname}: not enough standards with a band near "
                               "the target Rf (need 2 or more, 3+ is better).")
                    continue
                std = o["standards"]
                fig5, ax5 = plt.subplots(figsize=(4, 3))
                ax5.scatter(std.conc, std.response, zorder=3)
                xx = np.linspace(0, std.conc.max() * 1.05, 80)
                ax5.plot(xx, np.polyval(o["fit_coef"], xx), "--")
                ax5.set_xlabel(f"Amount per band ({unit} x µL)")
                ax5.set_ylabel(f"Peak {mq_resp}")
                ax5.set_title(f"{cname}: R² = {s_['r2']:.4f}", fontsize=9)
                st.pyplot(fig5)
                plt.close(fig5)
                if s_["n"] < 3:
                    st.warning(f"{cname}: only {s_['n']} standards, R² is not meaningful.")
                elif s_["r2"] < 0.99:
                    st.warning(f"{cname}: R² below 0.99.")
                if o["missing"]:
                    st.caption(f"No band found in standard lane(s) {o['missing']}.")

        st.markdown(f"**4. Concentration in each sample lane ({unit}, after dilution)**")
        if mq["summary"].empty:
            st.info("No lanes are marked Sample, or no calibration could be built.")
        else:
            st.dataframe(mq["summary"])
            st.caption("Detail with Rf, amount per band and range check:")
            st.dataframe(mq["long"])
            if (mq["long"].status != "within range").any():
                st.caption("Results outside the standard range are extrapolated and "
                           "less reliable. Re-spot with a different volume or dilution.")
            buf3 = BytesIO()
            with pd.ExcelWriter(buf3, engine="openpyxl") as xw3:
                mq["summary"].to_excel(xw3, sheet_name="Summary", index=False)
                mq["long"].to_excel(xw3, sheet_name="Detail", index=False)
                for cname, o in mq["per_compound"].items():
                    if o["stats"] is not None:
                        o["standards"].to_excel(xw3, sheet_name=f"Std {cname}"[:31], index=False)
            st.download_button("Download quantification Excel", buf3.getvalue(),
                               "DensiQ_quantification.xlsx")


 
