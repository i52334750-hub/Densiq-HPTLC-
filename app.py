import itertools
import re
from io import BytesIO

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from densiq import MODELS, analyze, prepare_plate_image, quantify_analyte

st.set_page_config(page_title="DensiQ: HPTLC Densitometry", layout="wide")
st.title("DensiQ: HPTLC Band Detection & Quantification")

UNIT_OPTIONS = ["ng/band", "µg/band", "µg/ml", "mg/ml", "ppm", "% w/v"]


def parse_conc_and_unit(raw_val, fallback_unit="µg/ml"):
    """Extract numeric concentration and optional inline unit (e.g. '100 mg/ml' -> (100.0, 'mg/ml'))."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return np.nan, fallback_unit
    s = str(raw_val).strip()
    if not s or s.lower() == "nan":
        return np.nan, fallback_unit
    m = re.match(r"^([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*(.*)$", s)
    if not m:
        return np.nan, fallback_unit
    num = float(m.group(1))
    inline_unit = m.group(2).strip()
    return num, (inline_unit if inline_unit else fallback_unit)


up = st.file_uploader("Upload HPTLC plate photo (UV 254 nm, UV 366 nm, or Sprayed)",
                      type=["png", "jpg", "jpeg"])
if up is None:
    st.info("Upload an HPTLC plate image to begin.")
    st.stop()

raw_bgr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if raw_bgr is None:
    st.error("Could not read this image. Please upload a valid PNG or JPG.")
    st.stop()

# ------------------------------------------------------------------ Sidebar
sb = st.sidebar
sb.header("1. Plate & Lighting Mode")
mode = sb.selectbox("Plate visualization mode", [
    "UV 254 nm (dark bands on green)",
    "UV 366 nm (bright bands on dark)",
    "Sprayed / Visible (dark bands on light)",
    "Sprayed / Visible (bright bands on dark)"
])
rotate_deg = sb.selectbox("Rotate image (keep Solvent Front at top)", [0, 90, 180, 270], index=0)

rgb, gray, sig = prepare_plate_image(raw_bgr, mode=mode, rotate_deg=rotate_deg)
h, w = sig.shape

sb.header("2. Plate Geometry")
y_front = sb.slider("Solvent front (y px)", 0, h - 1, int(h * 0.15))
y_origin = sb.slider("Origin / spotting line (y px)", 0, h - 1, int(h * 0.88))
x_rng = sb.slider("Active lanes x-range (exclude rulers)", 0, w - 1,
                  (int(w * 0.14), int(w * 0.86)))
n_lanes = sb.number_input("Number of lanes (0 = auto-detect)", 0, 30, 7)

sb.header("3. Band Detection")
strength = sb.slider("Noise floor (% of strongest band)", 1, 50, 4,
                     help="Lower values keep fainter bands; raise slightly to ignore background specks.")
sens = sb.slider("Peak sensitivity (%)", 1, 40, 5)
edge = sb.slider("Ignore margin near origin & front (Rf)", 0.0, 0.25, 0.05, 0.01)
min_dist = sb.slider("Min distance between bands (px)", 2, 50, 6)
smooth = sb.slider("Smoothing window (px)", 1, 31, 7, step=2)
resolve = sb.checkbox("Split overlapping / shoulder bands", value=False)
base = sb.selectbox("Baseline subtraction", ["percentile", "rolling minimum"])

if y_origin - y_front < 20:
    st.warning("Origin line must be below the Solvent front line. Adjust the sliders in Step 2.")
    st.stop()

spots, profiles, results = analyze(
    sig, y_front, y_origin, x_rng[0], x_rng[1],
    int(n_lanes), smooth, sens, min_dist, base, resolve, strength, edge
)

if results.empty:
    st.warning("No bands detected. Check that the Solvent Front is at the top (use Rotate if sideways), "
               "and align the x-range sliders over your lanes.")
    st.stop()

tab1, tab2 = st.tabs(["1. Band Detection & Rf", "2. Sample Concentration Calculator"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    st.caption(f"Detected **{len(results)} bands** across **{results.lane.nunique()} lanes** "
               "(numbered from Origin = 1 upward).")
    c1, c2 = st.columns(2)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(rgb)
    cols = itertools.cycle(["yellow", "cyan", "lime", "magenta", "orange"])
    for _, r in spots.iterrows():
        ec = next(cols)
        ax.add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1,
                                   fill=False, ec=ec, lw=1.4))
        ax.text(r.x2 + 2, r.cy, f"L{int(r.lane)}-{int(r.band)}", color=ec,
                fontsize=6.5, fontweight="bold", va="center")
    if n_lanes > 0:
        for xe in np.linspace(x_rng[0], x_rng[1], int(n_lanes) + 1):
            ax.axvline(xe, c="orange", lw=0.6, ls=":")
    ax.axhline(y_origin, c="lime", ls="--", lw=1.2)
    ax.axhline(y_front, c="red", ls="--", lw=1.2)
    ax.axis("off")
    c1.subheader("Detected Bands")
    c1.pyplot(fig)
    plt.close(fig)

    lanes = sorted(profiles)
    rf_axis = (y_origin - (np.arange(y_origin - y_front) + y_front)) / (y_origin - y_front)
    c2.subheader("Densitogram Profile")
    sel = c2.selectbox("Select Lane", ["All lanes"] + lanes, index=0)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    for lane in (lanes if sel == "All lanes" else [sel]):
        p = profiles[lane]
        ax2.plot(rf_axis[:len(p)], p, label=f"L{lane}")
        if sel != "All lanes":
            g = results[results.lane == lane]
            ax2.scatter(g.Rf, g.height, c="red", zorder=3)
            for _, b in g.iterrows():
                ax2.annotate(f"B{int(b.band)} (Rf {b.Rf})", (b.Rf, b.height),
                             textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax2.set_xlabel("Rf")
    ax2.set_ylabel("Peak Intensity")
    ax2.legend(fontsize=7)
    c2.pyplot(fig2)
    plt.close(fig2)

    st.subheader("All Detected Bands (Rf & Peak Area)")
    st.dataframe(results, use_container_width=True)

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.subheader("Step 1: Enter Known Standard Concentrations & Units")
    st.caption("Type the concentration with or without a unit (e.g., `100 µg/ml` or `100`) "
               "and choose the unit in the Unit column. Sample results will automatically use the same unit.")

    default_unit = st.selectbox("Default concentration unit", UNIT_OPTIONS, index=2)

    base_tbl = pd.DataFrame({
        "lane": lanes,
        "name": [f"Lane {l}" for l in lanes],
        "role": ["Sample"] * len(lanes),
        "conc_input": [""] * len(lanes),
        "unit": [default_unit] * len(lanes)
    })
    ed_raw = st.data_editor(
        base_tbl, hide_index=True, disabled=["lane"], key=f"lane_ed_{len(lanes)}_{default_unit}",
        use_container_width=True,
        column_config={
            "role": st.column_config.SelectboxColumn(
                "Role", options=["Standard", "Sample", "Ignore"], required=True),
            "conc_input": st.column_config.TextColumn(
                "Known Std Conc (e.g. 100 or 100 µg/ml)"),
            "unit": st.column_config.SelectboxColumn(
                "Unit", options=UNIT_OPTIONS, required=True)
        }
    )

    # Parse numeric concentration and resolved unit per lane
    parsed_concs, resolved_units = [], []
    for row in ed_raw.itertuples():
        c_num, c_unit = parse_conc_and_unit(row.conc_input, fallback_unit=row.unit)
        parsed_concs.append(c_num)
        resolved_units.append(c_unit)

    ed = ed_raw.copy()
    ed["conc"] = parsed_concs
    ed["unit"] = resolved_units

    st.subheader("Step 2: Map Each Drug / Analyte to Its Standard Lane(s) & Target Rf")
    st.caption("If each Standard lane has a different drug (e.g. Lane 1 = Drug A, Lane 3 = Drug B), "
               "enter just that lane number in 'Standard lane(s)'. For multi-point calibration, "
               "enter comma-separated lanes like '1, 2, 3'.")

    std_assigned = ed[(ed.role == "Standard") & ed.conc.notna()]
    init_rows = []
    if not std_assigned.empty:
        for r in std_assigned.itertuples():
            sub = results[results.lane == r.lane]
            rf_guess = round(float(sub.loc[sub.area.idxmax(), "Rf"]), 2) if not sub.empty else 0.50
            init_rows.append({
                "analyte": f"Analyte (from L{r.lane})",
                "std_lanes": str(int(r.lane)),
                "target_rf": rf_guess,
                "rf_tol": 0.05,
                "response": "area",
                "model": "Linear"
            })
    else:
        rf_guess = round(float(results.loc[results.area.idxmax(), "Rf"]), 2)
        init_rows.append({
            "analyte": "Analyte 1",
            "std_lanes": "1",
            "target_rf": rf_guess,
            "rf_tol": 0.05,
            "response": "area",
            "model": "Linear"
        })

    analyte_df = st.data_editor(
        pd.DataFrame(init_rows),
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key=f"analyte_ed_{len(std_assigned)}",
        column_config={
            "analyte": st.column_config.TextColumn("Drug / Analyte Name", required=True),
            "std_lanes": st.column_config.TextColumn("Standard lane(s) (e.g. 1 or 1,2,3)", required=True),
            "target_rf": st.column_config.NumberColumn("Target Rf", min_value=0.0, max_value=1.0, step=0.01, required=True),
            "rf_tol": st.column_config.NumberColumn("Rf tolerance (±)", min_value=0.01, max_value=0.25, step=0.01, required=True),
            "response": st.column_config.SelectboxColumn("Response", options=["area", "height"], required=True),
            "model": st.column_config.SelectboxColumn("Model (2+ stds)", options=MODELS, required=True)
        }
    )

    st.subheader("Step 3: Calculated Sample Concentrations")
    all_sample_tables = {}
    excel_sheets = {"All_Bands": results}

    for idx, arow in analyte_df.iterrows():
        aname = str(arow["analyte"]).strip() or f"Analyte {idx + 1}"
        raw_lanes = str(arow["std_lanes"]).replace(";", ",")
        parsed_lanes = [int(x.strip()) for x in raw_lanes.split(",") if x.strip().isdigit()]

        if not parsed_lanes:
            st.warning(f"**{aname}**: Enter at least one Standard lane number in 'Standard lane(s)'.")
            continue

        # Determine unit from the first matching standard lane
        std_unit_rows = ed[ed.lane.isin(parsed_lanes)]
        analyte_unit = std_unit_rows.iloc[0]["unit"] if not std_unit_rows.empty else default_unit

        out = quantify_analyte(
            results, ed, parsed_lanes,
            float(arow["target_rf"]), float(arow["rf_tol"]),
            str(arow["response"]), str(arow["model"])
        )

        st.markdown(f"#### {aname} (Target Rf = {arow['target_rf']:.2f} ± {arow['rf_tol']:.2f})")
        if out["missing"]:
            st.warning(f"No band or concentration found in Standard lane(s) {out['missing']} near Rf {arow['target_rf']:.2f}.")

        st_ = out["stats"]
        if st_ is None:
            st.info(f"Mark lane(s) {parsed_lanes} as **Standard** and enter their known concentration in Step 1.")
            continue

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Method", "1-Point Ratio" if st_["n"] == 1 else st_["model"])
        m2.metric(f"Slope (Area / {analyte_unit})", f"{st_['slope']:.4g}")
        m3.metric("R²", "N/A (1 std)" if np.isnan(st_["r2"]) else f"{st_['r2']:.4f}")
        m4.metric("Std Levels", st_["n"])

        smp = out["samples"].copy()
        if not smp.empty:
            smp["unit"] = analyte_unit
            smp["conc_with_unit"] = smp["conc_calc"].apply(
                lambda v: f"{v:.4f} {analyte_unit}" if pd.notna(v) else "N/A"
            )
            st.dataframe(smp, use_container_width=True)
            all_sample_tables[aname] = smp.set_index(["lane", "name"])["conc_with_unit"]

        std_export = out["standards"].copy()
        if not std_export.empty:
            std_export["unit"] = analyte_unit

        excel_sheets[f"{aname[:20]}_Std"] = std_export
        excel_sheets[f"{aname[:20]}_Samples"] = smp

    if all_sample_tables:
        st.markdown("#### Combined Formulation Summary (All Analytes)")
        summary_df = pd.DataFrame(all_sample_tables).reset_index()
        st.dataframe(summary_df, use_container_width=True)
        excel_sheets["Combined_Summary"] = summary_df

        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            for sheet_name, df_sheet in excel_sheets.items():
                df_sheet.to_excel(xw, sheet_name=sheet_name[:31], index=False)
        st.download_button("Download Complete Excel Report (.xlsx)", buf.getvalue(),
                           "DensiQ_Quantification_Report.xlsx")

 
