"""
Hand Skin Roughness Analyzer
Close-Range 3D Photogrammetric Skin Micro-Texture Analysis & Smart Recommendation System
Abeer Sheikh (FA24-BRG-005), Digital Photogrammetry, Department of Remote Sensing and GIS

Run:  streamlit run app.py
"""
import datetime
import glob
import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

import analysis as A

st.set_page_config(page_title="Hand Skin Roughness Analyzer", page_icon="🖐️", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
BEFORE_COL, AFTER_COL = "#8d99ae", "#1d6f7a"

# Zone positions on the drawn hand (fractions of width, height)
DRAWN_POS = {"Z1": (0.50, 0.47), "Z2": (0.52, 0.33), "Z3": (0.48, 0.62),
             "Z4": (0.50, 0.80), "Z5": (0.24, 0.55)}


# =============================================================== helpers
def pill(text, colour):
    return (f'<span style="background:{colour};color:white;padding:2px 10px;'
            f'border-radius:10px;font-size:0.85em;font-weight:600">{text}</span>')


def draw_hand(metrics, photo=None, positions=None):
    """Heat map: coloured circles (SHI) on the hand photo or on a simple drawn hand."""
    if photo is not None:
        img = Image.open(io.BytesIO(photo)).convert("RGB")
        img.thumbnail((700, 700))
        pos = positions
    else:
        img = Image.new("RGB", (460, 600), (250, 250, 250))
        d = ImageDraw.Draw(img)
        skin, line = (236, 208, 182), (160, 128, 100)
        for x0, top in ((128, 40), (188, 10), (250, 26), (308, 84)):              # fingers
            d.rounded_rectangle([x0, top, x0 + 54, 260], 27, fill=skin, outline=line, width=2)
        d.rounded_rectangle([120, 220, 368, 470], 40, fill=skin, outline=line, width=2)  # back of hand
        d.line([(140, 330), (60, 200)], fill=line, width=62)                       # thumb
        d.line([(140, 330), (60, 200)], fill=skin, width=56)
        d.ellipse([33, 173, 87, 227], fill=skin)
        d.rounded_rectangle([165, 455, 325, 590], 14, fill=skin, outline=line, width=2)  # wrist
        d.rectangle([122, 240, 366, 300], fill=skin)
        pos = DRAWN_POS
    d = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    r = max(18, int(min(w, h) * 0.06))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(r * 0.55))
    except OSError:
        font = ImageFont.load_default()
    for z, (fx, fy) in pos.items():
        if z not in metrics:
            continue
        m = metrics[z]
        rgb = tuple(int(m["Colour"][i:i + 2], 16) for i in (1, 3, 5))
        cx, cy = int(fx * w), int(fy * h)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb + (225,), outline=(255, 255, 255), width=3)
        d.text((cx, cy - r * 0.28), z, fill="white", font=font, anchor="mm")
        d.text((cx, cy + r * 0.38), f"{m['SHI']:.0f}", fill="white", font=font, anchor="mm")
    return img


def bar_chart(df, before_col, after_col, ytitle):
    fig = go.Figure()
    if df[before_col].notna().any():
        fig.add_bar(x=df["Zone"], y=df[before_col], name="Before", marker_color=BEFORE_COL,
                    text=df[before_col].round(1), textposition="outside")
    if df[after_col].notna().any():
        fig.add_bar(x=df["Zone"], y=df[after_col], name="After", marker_color=AFTER_COL,
                    text=df[after_col].round(1), textposition="outside")
    fig.update_layout(barmode="group", height=360, yaxis_title=ytitle,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
    return fig


# =============================================================== sidebar
st.sidebar.header("Data")
project_files = sorted(p for p in glob.glob(os.path.join(DATA_DIR, "*"))
                       if p.lower().endswith((".ply", ".csv", ".txt")) and A.parse_name(os.path.basename(p))[0])
options = ["My project results", "Analyse new files"]
if project_files:
    options.insert(1, "My project files (data folder)")
source = st.sidebar.radio("Choose", options)

uploads = []
unit = "mm"
if source == "Analyse new files":
    st.sidebar.markdown("Upload cropped point clouds from CloudCompare (.ply). "
                        "Name each file like `Z1_Before.ply` or `Z3_After.ply`.")
    files = st.sidebar.file_uploader("Point cloud files", type=["ply", "csv", "txt"], accept_multiple_files=True)
    uploads = [(f.name, f.getvalue()) for f in (files or [])]
    unit = st.sidebar.selectbox("Unit of the files", ["mm", "cm", "m"],
                                help="Files scaled with the ruler in CloudCompare are in mm.")
elif source == "My project files (data folder)":
    uploads = [(os.path.basename(p), open(p, "rb").read()) for p in project_files]

st.sidebar.divider()
photo = None
photo_file = st.sidebar.file_uploader("Hand photo for the heat map (optional)", type=["jpg", "jpeg", "png"])
if photo_file:
    photo = photo_file.getvalue()
else:
    for ext in ("jpg", "jpeg", "png"):
        found = glob.glob(os.path.join(DATA_DIR, f"hand*.{ext}"))
        if found:
            photo = open(found[0], "rb").read()
            break


# =============================================================== header
st.title("Hand Skin Roughness Analyzer")


# =============================================================== compute
@st.cache_data(show_spinner=False)
def run_file(name, data, unit):
    return A.analyse_file(name, data, unit)


results, details, problems = {}, {}, []
if source == "My project results":
    results = {k: A.metrics_from_stats(*v) for k, v in A.PROJECT_RESULTS.items()}
else:
    for name, data in uploads:
        z, s = A.parse_name(name)
        if not z:
            problems.append(f"{name}: the name must contain a zone (Z1-Z5) and Before or After.")
            continue
        try:
            with st.spinner(f"Analysing {name} ..."):
                out = run_file(name, data, unit)
            results[(z, s)] = out["metrics"]
            details[(z, s)] = out
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: could not be read ({e}).")
for p in problems:
    st.warning(p)
if not results:
    st.info("Upload zone files in the sidebar (for example Z1_Before.ply ... Z5_After.ply).")
    st.stop()

df = A.results_table(results)
states = [s for s in ("Before", "After") if any(k[1] == s for k in results)]


def zone_metrics(state):
    return {z: results[(z, state)] for z in A.ZONES if (z, state) in results}


def hand_summary(state):
    m = zone_metrics(state)
    if not m:
        return None
    shi = float(np.mean([v["SHI"] for v in m.values()]))
    sri = float(np.mean([v["SRI"] for v in m.values()]))
    name, colour = A.classify(shi)
    rough_z = max(m, key=lambda z: m[z]["SRI"])
    return {"SHI": shi, "SRI": sri, "Class": name, "Colour": colour, "Roughest": rough_z}


summ = {s: hand_summary(s) for s in states}

tab_res, tab_method = st.tabs(["Results", "Formulas & SHI classes"])

# =============================================================== RESULTS
with tab_res:
    c1, c2, c3, c4 = st.columns(4)
    for col, s in zip((c1, c2), states):
        col.metric(f"Whole-hand SHI ({s})", f"{summ[s]['SHI']:.1f}")
        col.markdown(pill(summ[s]["Class"], summ[s]["Colour"]), unsafe_allow_html=True)
    sc_all = None
    if len(states) == 2:
        both = [z for z in A.ZONES if (z, "Before") in results and (z, "After") in results]
        b = np.mean([results[(z, "Before")]["SRI"] for z in both])
        a = np.mean([results[(z, "After")]["SRI"] for z in both])
        sc_all = A.smoothness_change(b, a)
        c3.metric("Whole-hand SC%", f"{sc_all:+.1f}%", help="Positive = smoother after moisturizer")
    last = states[-1]
    c4.metric(f"Roughest zone ({last})", summ[last]["Roughest"],
              help=A.ZONES[summ[last]["Roughest"]])

    st.subheader("Heat map (SHI per zone)")
    positions = None
    if photo is not None:
        with st.expander("Adjust zone positions on the photo"):
            positions = {}
            defaults = {"Z1": (0.62, 0.40), "Z2": (0.62, 0.62), "Z3": (0.42, 0.50),
                        "Z4": (0.15, 0.50), "Z5": (0.50, 0.25)}
            for z in A.ZONES:
                a1, a2 = st.columns(2)
                positions[z] = (a1.slider(f"{z} horizontal", 0.0, 1.0, defaults[z][0], 0.01),
                                a2.slider(f"{z} vertical", 0.0, 1.0, defaults[z][1], 0.01))
    cols = st.columns(2)
    heat_imgs = {}
    for col, s in zip(cols, states):
        heat_imgs[s] = draw_hand(zone_metrics(s), photo, positions)
        col.image(heat_imgs[s], caption=s, width=420)
    st.markdown(" ".join(pill(f"{n} (SHI {'≥' + str(lo) if lo else '< 40'})", c) for lo, n, c in A.CLASSES),
                unsafe_allow_html=True)

    st.subheader("Results by zone")
    show = df.copy()
    for c in show.columns:
        if c.startswith(("SRI", "SHI", "Change", "SC%")):
            show[c] = pd.to_numeric(show[c], errors="coerce")
    fmt = {c: "{:.1f}" for c in show.columns if c.startswith(("SRI", "SHI", "Change"))}
    if "SC%" in show:
        fmt["SC%"] = "{:+.1f}%"
    st.dataframe(show.style.format(fmt, na_rep="-"), hide_index=True, width="stretch")
    st.caption(f"SC% positive = smoother after moisturizer. 'Above noise?' compares the change with the "
               f"system noise floor ({A.SETTINGS['noise_um']} µm, measured on a flat reference).")

    g1, g2 = st.columns(2)
    g1.markdown("**SRI by zone (µm)**")
    g1.plotly_chart(bar_chart(df, "SRI Before (µm)", "SRI After (µm)", "SRI (µm)"), width="stretch")
    g2.markdown("**SHI by zone**")
    g2.plotly_chart(bar_chart(df, "SHI Before", "SHI After", "SHI (0-100)"), width="stretch")

    st.subheader("Zone detail")
    zc1, zc2 = st.columns([1, 1])
    zones_avail = [z for z in A.ZONES if any((z, st_) in results for st_ in states)]
    zsel = zc1.selectbox("Zone", zones_avail, format_func=lambda z: f"{z} · {A.ZONES[z]}", key="zone_sel")
    zstates = [st_ for st_ in states if (zsel, st_) in results]
    ssel = zc2.radio("State", zstates, horizontal=True, key="state_sel")
    zm = results[(zsel, ssel)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("SRI (µm)", f"{zm['SRI']:.1f}")
    k2.metric("SHI", f"{zm['SHI']:.1f}")
    k3.markdown("Class")
    k3.markdown(pill(zm["Class"], zm["Colour"]), unsafe_allow_html=True)
    if (zsel, "Before") in results and (zsel, "After") in results:
        zsc = A.smoothness_change(results[(zsel, "Before")]["SRI"], results[(zsel, "After")]["SRI"])
        k4.metric("SC% (this zone)", f"{zsc:+.1f}%")
    st.markdown(f"**Recommendation for {zsel} ({A.ZONES[zsel]}), {ssel}:** {A.RECOMMENDATIONS[zm['Class']]}")
    if (zsel, ssel) in details:
        dz = details[(zsel, ssel)]
        st.caption(f"Roughness source: {dz['source']} · {dz['metrics']['Points']:,} points")
        h1, h2 = st.columns(2)
        r_um = dz["rough"][np.isfinite(dz["rough"])] * 1000
        hist = go.Figure(go.Histogram(x=r_um, nbinsx=80, marker_color=AFTER_COL))
        hist.update_layout(height=330, xaxis_title="Roughness (µm)", yaxis_title="Points",
                           margin=dict(l=10, r=10, t=10, b=10))
        h1.markdown("**Roughness histogram**")
        h1.plotly_chart(hist, width="stretch", key=f"hist_{zsel}_{ssel}")
        if dz["xyz"] is not None:
            xyz = dz["xyz"]
            k = min(len(xyz), 30000)
            sel = np.random.default_rng(1).choice(len(xyz), k, replace=False)
            rr = dz["rough"] if len(dz["rough"]) == len(xyz) else None
            marker = dict(size=1.5)
            if rr is not None:
                marker.update(color=rr[sel] * 1000, colorscale="Viridis", colorbar=dict(title="µm"),
                              cmin=0, cmax=float(np.nanpercentile(rr * 1000, 98)))
            elif dz["rgb"] is not None:
                marker.update(color=[f"rgb({a},{b},{c})" for a, b, c in dz["rgb"][sel]])
            f3 = go.Figure(go.Scatter3d(x=xyz[sel, 0], y=xyz[sel, 1], z=xyz[sel, 2], mode="markers", marker=marker))
            f3.update_layout(height=330, margin=dict(l=0, r=0, t=0, b=0), scene=dict(aspectmode="data"))
            h2.markdown("**3D roughness map**")
            h2.plotly_chart(f3, width="stretch", key=f"map3d_{zsel}_{ssel}")

    st.subheader("Whole-hand recommendation")
    final = states[-1]
    st.markdown(f"**Whole hand ({final}):** {pill(summ[final]['Class'], summ[final]['Colour'])}",
                unsafe_allow_html=True)
    st.write(A.RECOMMENDATIONS[summ[final]["Class"]])
    care = [(z, m) for z, m in zone_metrics(final).items() if m["SHI"] < 60]
    if care:
        st.markdown("**Zones that need extra care:**")
        for z, m in care:
            st.markdown(f"- {z} ({A.ZONES[z]}), SHI {m['SHI']:.0f}: {A.RECOMMENDATIONS[m['Class']]}")
    st.caption("General skincare guidance based on surface roughness only. This is not a medical diagnosis.")

# =============================================================== METHOD
with tab_method:
    s = A.SETTINGS
    st.subheader("Formulas")
    st.markdown(f"""
- **Roughness** = distance from each point to the best-fit plane of its neighbours within {s['radius_mm']} mm
- **SRI (µm)** = RMS of roughness × 1000
- **TV (µm²)** = RMS² − mean²
- **SHI** = 100 × [1 − ({s['w_sri']} × SRI / {s['sri_max']:g} + {1 - s['w_sri']:.1f} × TV / {s['tv_max']:g})]
- **SC%** = (SRI before − SRI after) / SRI before × 100  (positive = smoother after moisturizer)
""")
    st.subheader("SHI classes")
    st.dataframe(pd.DataFrame({"SHI": ["80 - 100", "60 - 79", "40 - 59", "below 40"],
                               "Class": ["Smooth", "Mild", "Moderate", "Severe"],
                               "Recommendation": [A.RECOMMENDATIONS[c] for c in ["Smooth", "Mild", "Moderate", "Severe"]]}),
                 hide_index=True, width="stretch")


# =============================================================== PDF report
def make_pdf():
    from fpdf import FPDF

    def t(x):
        return str(x).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 8, "Hand Skin Roughness Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, f"Date: {datetime.date.today():%d %B %Y}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 11)
    for s_ in states:
        pdf.cell(0, 6, t(f"Whole-hand SHI ({s_}): {summ[s_]['SHI']:.1f} ({summ[s_]['Class']}), "
                         f"mean SRI {summ[s_]['SRI']:.1f} µm"), new_x="LMARGIN", new_y="NEXT")
    if sc_all is not None:
        pdf.cell(0, 6, t(f"Whole-hand smoothness change (SC%): {sc_all:+.1f}%"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    x0 = pdf.get_x()
    for s_, img in heat_imgs.items():
        buf = io.BytesIO()
        im = img.copy()
        im.thumbnail((500, 500))
        im.save(buf, format="PNG")
        buf.seek(0)
        y = pdf.get_y()
        pdf.image(buf, x=x0, y=y, w=55)
        pdf.set_xy(x0, y + 55 * im.size[1] / im.size[0] + 1)
        pdf.set_font("Helvetica", "", 8)
        pdf.cell(55, 4, s_, align="C")
        pdf.set_xy(x0 + 62, y)
        x0 += 62
    pdf.set_xy(10, pdf.get_y() + 85)
    cols = [("Zone", 12), ("Area", 40), ("SRI B", 17), ("SRI A", 17), ("SHI B", 15), ("SHI A", 15),
            ("Class B", 20), ("Class A", 20), ("SC%", 16), ("Noise?", 14)]
    pdf.set_font("Helvetica", "B", 8)
    for n, w in cols:
        pdf.cell(w, 6, n, border=1, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)

    def f1(v):
        return "-" if v is None or pd.isna(v) else f"{v:.1f}"
    for _, r in df.iterrows():
        vals = [r["Zone"], r["Area"], f1(r["SRI Before (µm)"]), f1(r["SRI After (µm)"]), f1(r["SHI Before"]),
                f1(r["SHI After"]), r["Class Before"], r["Class After"],
                "-" if "SC%" not in r or pd.isna(r.get("SC%")) else f"{r['SC%']:+.1f}",
                r.get("Above noise?", "-") if isinstance(r.get("Above noise?"), str) else "-"]
        for (n, w), v in zip(cols, vals):
            pdf.cell(w, 6, t(v), border=1, align="C")
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, "Recommendation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, t(A.RECOMMENDATIONS[summ[final]["Class"]]), new_x="LMARGIN", new_y="NEXT")
    for z, m in care:
        pdf.multi_cell(0, 5, t(f"- {z} ({A.ZONES[z]}), SHI {m['SHI']:.0f}: {A.RECOMMENDATIONS[m['Class']]}"),
                       new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, t("SRI in µm. SC% positive = smoother after moisturizer. Roughness radius 0.5 mm. "
                           "General skincare guidance based on surface roughness only; not a medical diagnosis."),
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


st.divider()
st.download_button("Download PDF report", data=make_pdf(), file_name="Hand_Skin_Roughness_Report.pdf",
                   mime="application/pdf")
