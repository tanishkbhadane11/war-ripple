"""
app.py — WarRipple Global: Russia-Ukraine Impact Dashboard
==========================================================
Streamlit entry point. Thin orchestrator: all logic lives in src/.
Run:  streamlit run app.py
"""

import logging
import sys

import pandas as pd
import streamlit as st

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("warripple")

# ── page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="WarRipple Global: Russia-Ukraine Impact",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── local imports ──────────────────────────────────────────────────────────────
from src.config import (
    CONFLICT_PHASE_ENC,
    COUNTRY_LIST,
    COUNTRY_PROFILES,
    GEO_REGION_ENC,
    MODEL_PATHS,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    RUS_UKR_DEPENDENCY,
)
from src.predict import (
    compute_composite,
    get_dependency,
    get_geo_enc,
    load_models,
    predict,
)
from src.utils import (
    build_choropleth,
    build_dependency_bar,
    build_energy_timeline,
    build_gauge,
    build_prob_bar,
    build_radar,
    risk_color,
    badge_class,
)

# ═══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, html, body, [class*="css"] { font-family: 'Inter', sans-serif; box-sizing: border-box; }

/* ── Base ── */
.stApp { background: #0a0e17; }
.main .block-container { padding: 0 2rem 3rem; max-width: 1400px; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0d1117 0%, #0f1f3d 50%, #130d1a 100%);
    border: 1px solid #21262d;
    border-radius: 20px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(88,166,255,0.07) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 50%, rgba(255,71,87,0.07) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.2rem; font-weight: 900; line-height: 1.1; margin: 0 0 0.5rem;
    background: linear-gradient(90deg, #58a6ff 0%, #bf91f3 50%, #ff6b81 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-subtitle { font-size: 0.92rem; color: #8b949e; margin: 0 0 1.2rem; }
.hero-pills { display: flex; gap: 0.6rem; flex-wrap: wrap; }
.pill {
    background: #21262d; border: 1px solid #30363d;
    border-radius: 999px; padding: 0.3rem 0.85rem;
    font-size: 0.75rem; font-weight: 600; color: #8b949e;
    display: inline-flex; align-items: center; gap: 0.35rem;
}
.pill-accent { color: #58a6ff; border-color: #1f4070; background: #0d1f3c; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #21262d;
}
section[data-testid="stSidebar"] .stMarkdown h2 { color: #e6edf3; font-size: 1rem; font-weight: 700; }
.sidebar-country-card {
    background: linear-gradient(135deg, #161b22, #1a2030);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin: 0.6rem 0 0.8rem;
}
.sidebar-risk-tag {
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.07em; color: #8b949e;
}
.sidebar-crisis { font-size: 0.82rem; color: #e6edf3; margin-top: 0.35rem; line-height: 1.5; }

/* ── Metric cards ── */
.card {
    background: linear-gradient(135deg, #161b22, #1a2030);
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s, transform 0.2s, box-shadow 0.2s;
}
.card:hover {
    border-color: #58a6ff44;
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}
.card-title {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.09em;
    text-transform: uppercase; color: #8b949e; margin-bottom: 0.45rem;
}
.card-value { font-size: 1.65rem; font-weight: 800; line-height: 1; }
.card-sub   { font-size: 0.78rem; color: #8b949e; margin-top: 0.35rem; line-height: 1.5; }

/* ── KPI stat cards ── */
.kpi-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.kpi {
    flex: 1; min-width: 140px;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.kpi-num  { font-size: 2rem; font-weight: 900; line-height: 1; }
.kpi-lbl  { font-size: 0.7rem; color: #8b949e; text-transform: uppercase;
             letter-spacing: 0.07em; margin-top: 0.3rem; }

/* ── Domain cards row ── */
.domain-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    height: 100%;
    transition: border-color 0.2s, transform 0.2s;
}
.domain-card:hover { border-color: #58a6ff55; transform: translateY(-2px); }

/* ── Score badge ── */
.score-badge {
    display: inline-block; padding: 0.4rem 1.1rem;
    border-radius: 999px; font-weight: 800; font-size: 1.15rem; margin-top: 0.5rem;
}
.badge-high   { background:#ff475718; color:#ff4757; border:1px solid #ff4757; }
.badge-medium { background:#ffa50218; color:#ffa502; border:1px solid #ffa502; }
.badge-low    { background:#2ed57318; color:#2ed573; border:1px solid #2ed573; }

/* ── Risk colours ── */
.risk-high   { color: #ff4757; }
.risk-medium { color: #ffa502; }
.risk-low    { color: #2ed573; }

/* ── Section headers ── */
.section-header {
    font-size: 0.68rem; font-weight: 800; letter-spacing: 0.12em;
    text-transform: uppercase; color: #58a6ff;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #21262d;
    margin: 1.4rem 0 0.9rem;
}

/* ── Scenario snapshot cards ── */
.snap-card {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s, transform 0.2s;
    cursor: default;
}
.snap-card:hover {
    border-color: #30363d;
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.25);
}
.snap-flag { font-size: 1.6rem; line-height: 1; margin-bottom: 0.4rem; }
.snap-name { font-size: 0.8rem; font-weight: 700; color: #8b949e;
              text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 0.3rem; }
.snap-score { font-size: 2.2rem; font-weight: 900; line-height: 1; }
.snap-pills { display:flex; gap:0.4rem; flex-wrap:wrap; margin-top:0.5rem; }
.snap-pill {
    font-size: 0.68rem; font-weight: 600; color: #8b949e;
    background: #21262d; border-radius: 999px; padding: 0.18rem 0.55rem;
}

/* ── Pulse animation for high risk ── */
@keyframes pulse-red {
    0%   { box-shadow: 0 0 0 0  rgba(255,71,87,0.55); }
    70%  { box-shadow: 0 0 0 12px rgba(255,71,87,0); }
    100% { box-shadow: 0 0 0 0  rgba(255,71,87,0); }
}
.pulse { animation: pulse-red 2s infinite; border-radius: 14px; }

/* ── Tabs ── */
.stTabs [role="tab"] {
    font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.87rem; color: #8b949e;
}
.stTabs [aria-selected="true"] { color: #58a6ff !important; }

/* ── Data table ── */
.stDataFrame { border: 1px solid #30363d; border-radius: 10px; overflow: hidden; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white; font-weight: 700; border: none;
    border-radius: 10px; padding: 0.55rem 1.1rem;
    transition: opacity 0.15s, transform 0.15s;
    font-size: 0.9rem;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }

/* ── Text overrides for dark mode ── */
h1, h2, h3, h4, p, li, label { color: #e6edf3 !important; }
.stCaption, small { color: #8b949e !important; }

/* ── Comparison mode side-by-side ── */
.compare-header {
    font-size: 0.7rem; font-weight: 800; text-transform: uppercase;
    letter-spacing: 0.1em; padding: 0.4rem 0.8rem;
    border-radius: 6px; margin-bottom: 0.8rem; display: inline-block;
}
.compare-a { background: #0d1f3c; color: #58a6ff; border: 1px solid #1f4070; }
.compare-b { background: #1a0d1f; color: #bf91f3; border: 1px solid #4a1f70; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading ML models…")
def _load_models():
    try:
        return load_models(), True, None
    except FileNotFoundError as exc:
        return None, False, str(exc)


_bundles, models_loaded, _load_err = _load_models()
if models_loaded:
    energy_bundle, economy_bundle, food_bundle = _bundles


# ── Cached prediction wrapper ─────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cached_predict(intensity, ctype_enc, oil, trade, food, fert, geo):
    return predict(intensity, ctype_enc, oil, trade, food, fert, geo,
                   energy_bundle, economy_bundle, food_bundle)


# ── Pre-compute all country risk scores for the choropleth ────────────────────
@st.cache_data(show_spinner=False)
def compute_all_scores() -> dict:
    """Returns {iso_code: risk_score} for all countries in the dependency matrix."""
    scores = {}
    for country, profile in COUNTRY_PROFILES.items():
        oil, trade, food, fert = get_dependency(country)
        geo = get_geo_enc(country)
        try:
            r = cached_predict(3, 3, oil, trade, food, fert, geo)
            scores[profile["iso"]] = r["risk_score"]
        except Exception:
            scores[profile["iso"]] = 0.0
    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# HERO BANNER
# ═══════════════════════════════════════════════════════════════════════════════
n_countries = len(COUNTRY_LIST)
avg_score   = round(sum(compute_all_scores().values()) / len(compute_all_scores()), 1) if models_loaded else "N/A"

st.markdown(f"""
<div class="hero">
  <div class="hero-title">🌍 WarRipple Global</div>
  <div style="font-size:1rem;font-weight:600;color:#c9d1d9;margin-bottom:0.3rem;">
    Russia-Ukraine War · Global Economic Impact Predictor
  </div>
  <div class="hero-subtitle">
    ML-powered analysis of how Russia-Ukraine tensions ripple through
    energy, food, currency, and market systems worldwide
  </div>
  <div class="hero-pills">
    <span class="pill pill-accent">🤖 XGBoost + Random Forest</span>
    <span class="pill pill-accent">📊 {n_countries} Countries Analysed</span>
    <span class="pill">⚡ Avg Risk Score: {avg_score} / 10</span>
    <span class="pill">🛢️ Energy · 🌾 Food · 💱 Currency · 📈 Market</span>
    <span class="pill">85% LOO-CV Accuracy</span>
  </div>
</div>
""", unsafe_allow_html=True)

if not models_loaded:
    st.error(f"⚠️ Models not found — run `python train_all.py` first.\n\nDetail: {_load_err}")
    st.code("python train_all.py", language="bash")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# TOP-LEVEL KPI ROW
# ═══════════════════════════════════════════════════════════════════════════════
all_scores = compute_all_scores()
scores_list = list(all_scores.values())
high_risk_n = sum(1 for s in scores_list if s >= RISK_HIGH_THRESHOLD)
med_risk_n  = sum(1 for s in scores_list if RISK_MEDIUM_THRESHOLD <= s < RISK_HIGH_THRESHOLD)
low_risk_n  = sum(1 for s in scores_list if s < RISK_MEDIUM_THRESHOLD)
max_country = max(all_scores, key=all_scores.get) if all_scores else "N/A"
max_flag    = COUNTRY_PROFILES.get(max_country, {}).get("flag", "")

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(f"""<div class="kpi"><div class="kpi-num" style="color:#ff4757;">{high_risk_n}</div>
<div class="kpi-lbl">🔴 High Risk Countries</div></div>""", unsafe_allow_html=True)
k2.markdown(f"""<div class="kpi"><div class="kpi-num" style="color:#ffa502;">{med_risk_n}</div>
<div class="kpi-lbl">🟡 Medium Risk Countries</div></div>""", unsafe_allow_html=True)
k3.markdown(f"""<div class="kpi"><div class="kpi-num" style="color:#2ed573;">{low_risk_n}</div>
<div class="kpi-lbl">🟢 Low Risk Countries</div></div>""", unsafe_allow_html=True)
k4.markdown(f"""<div class="kpi"><div class="kpi-num" style="color:#58a6ff;">{avg_score}</div>
<div class="kpi-lbl">📊 Average Risk Score</div></div>""", unsafe_allow_html=True)
k5.markdown(f"""<div class="kpi"><div class="kpi-num" style="font-size:1.6rem;">{max_flag} {max_country}</div>
<div class="kpi-lbl">⁉️ Highest Risk Country</div></div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs([
    "🔮 Country Impact Predictor",
    "🗺️ World Risk Map",
])


# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR  (shared across Tab 1)
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌍 Russia-Ukraine Impact")
    st.caption("Analyse any country's exposure to the conflict")

    selected_country = st.selectbox(
        "Impacted Country",
        options=COUNTRY_LIST,
        index=COUNTRY_LIST.index("Germany"),
        key="sidebar_country",
    )

    profile = COUNTRY_PROFILES.get(selected_country, {})
    flag    = profile.get("flag", "🏳")
    prim    = profile.get("primary_risk", "")
    crisis  = profile.get("crisis", "")
    prim_colors = {
        "Energy": "#ff4757", "Food": "#2ed573", "Fertilizer": "#ffa502",
        "Market": "#58a6ff", "Trade": "#bf91f3",
    }
    prim_col = prim_colors.get(prim, "#8b949e")

    st.markdown(f"""
<div class="sidebar-country-card">
  <div class="sidebar-risk-tag" style="color:{prim_col};">
    Primary Risk: {prim}
  </div>
  <div class="sidebar-crisis">{flag} {crisis}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## ⚙️ Scenario Settings")

    tension_level = st.selectbox(
        "Conflict Phase",
        options=list(CONFLICT_PHASE_ENC.keys()),
        index=0,
        key="sidebar_ctype",
    )
    ctype_enc = CONFLICT_PHASE_ENC[tension_level]

    intensity = st.select_slider(
        "Intensity",
        options=[1, 2, 3], value=3,
        format_func=lambda x: {1: "Low", 2: "Medium", 3: "High"}[x],
        key="sidebar_intensity",
    )

    # Comparison mode toggle
    st.markdown("---")
    compare_mode = st.toggle("⚖️ Compare Two Countries", value=False, key="compare_mode")
    if compare_mode:
        compare_country = st.selectbox(
            "Compare Against",
            options=[c for c in COUNTRY_LIST if c != selected_country],
            key="compare_country",
        )

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Impact", type="primary", key="predict_btn")

    # Auto-fetched dependency preview
    oil_dep, trade_dep, food_dep, fert_dep = get_dependency(selected_country)
    geo_enc = get_geo_enc(selected_country)

    st.markdown("**Dependency on Russia/Ukraine**")
    st.caption("Oil/Gas · Trade · Food/Wheat · Fertilizer")
    dc1, dc2, dc3, dc4 = st.columns(4)
    dc1.metric("Oil",  f"{int(oil_dep*100)}%")
    dc2.metric("Trade",f"{int(trade_dep*100)}%")
    dc3.metric("Food", f"{int(food_dep*100)}%")
    dc4.metric("Fert.",f"{int(fert_dep*100)}%")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1: Country Impact Predictor
# ════════════════════════════════════════════════════════════════════════════════
with tab1:

    if predict_btn:
        logger.info("Prediction requested: country=%s phase=%s intensity=%d",
                    selected_country, tension_level, intensity)

        with st.spinner(f"Running ML models for {flag} {selected_country}…"):
            r = cached_predict(intensity, ctype_enc, oil_dep, trade_dep, food_dep, fert_dep, geo_enc)

        # ── Comparison mode ────────────────────────────────────────────────────
        if compare_mode:
            c_oil, c_trade, c_food, c_fert = get_dependency(compare_country)
            c_geo = get_geo_enc(compare_country)
            rc = cached_predict(intensity, ctype_enc, c_oil, c_trade, c_food, c_fert, c_geo)
            c_profile = COUNTRY_PROFILES.get(compare_country, {})
            c_flag = c_profile.get("flag", "🏳")

            st.markdown(f"### ⚖️ Comparison: {flag} {selected_country}  vs  {c_flag} {compare_country}")

            col_a, col_b = st.columns(2)
            for col, country, res, label, css in [
                (col_a, selected_country, r, "Country A", "compare-a"),
                (col_b, compare_country, rc, "Country B", "compare-b"),
            ]:
                with col:
                    c_profile2 = COUNTRY_PROFILES.get(country, {})
                    st.markdown(f'<span class="compare-header {css}">{c_profile2.get("flag","🏳")} {country} — {label}</span>',
                                unsafe_allow_html=True)
                    st.plotly_chart(build_gauge(res["risk_score"], f"{country} Risk"), width='stretch')
                    bc = badge_class(res["risk_score"])
                    st.markdown(f"""
<div class="card">
  <div class="card-title">Risk Score</div>
  <span class="score-badge {bc}">{res['risk_score']} / 10</span>
  <div class="card-sub" style="margin-top:0.6rem;">
    ⚡ Energy: {res['oil_change']:+.1f}% &nbsp;|&nbsp;
    💱 Currency: {res['currency_label']} &nbsp;|&nbsp;
    🌾 Food: {res['food_label']}
  </div>
</div>""", unsafe_allow_html=True)
            st.stop()

        # ── Single country results ─────────────────────────────────────────────
        st.markdown(f"### {flag} Impact Analysis — {selected_country} · {tension_level}")

        rc_badge = badge_class(r["risk_score"])
        pulse    = "pulse" if r["risk_score"] >= RISK_HIGH_THRESHOLD else ""

        g_col, s_col = st.columns([1, 2])
        with g_col:
            st.plotly_chart(build_gauge(r["risk_score"], f"{selected_country} Risk Score"),
                            width='stretch')
        with s_col:
            st.markdown(f"""
<div class="card {pulse}">
  <div class="card-title">Overall Country Risk Score</div>
  <span class="score-badge {rc_badge}">{r['risk_score']} / 10</span><br><br>
  <div style="color:#e6edf3;font-size:0.9rem;line-height:2;">
    <b>Country:</b> {flag} {selected_country} &nbsp;|&nbsp;
    <b>Phase:</b> {tension_level} &nbsp;|&nbsp;
    <b>Intensity:</b> {["","Low","Medium","High"][intensity]}<br>
    <b>Composite Dependency:</b> {r['composite']}<br>
    <b>Primary Crisis:</b> {crisis}
  </div>
</div>""", unsafe_allow_html=True)

        # ── Radar + Bar ────────────────────────────────────────────────────────
        col_r, col_d = st.columns(2)
        with col_r:
            st.markdown('<div class="section-header">Dependency Radar</div>', unsafe_allow_html=True)
            st.plotly_chart(build_radar(oil_dep, trade_dep, food_dep, fert_dep, r["composite"]),
                            width='stretch')
        with col_d:
            st.markdown('<div class="section-header">Dependency by Category</div>', unsafe_allow_html=True)
            st.plotly_chart(build_dependency_bar(oil_dep, trade_dep, food_dep, fert_dep, selected_country),
                            width='stretch')

        # ── Domain cards ───────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Domain Impact Predictions</div>', unsafe_allow_html=True)
        d1, d2, d3, d4 = st.columns(4)

        oil_col = risk_color(abs(r["oil_change"]) / 5)
        with d1:
            st.markdown(f"""
<div class="domain-card">
  <div class="card-title">🛢️ Energy — Global Price Δ</div>
  <div class="card-value" style="color:{oil_col};">{r['oil_change']:+.1f}%</div>
  <div class="card-sub">Brent Crude / TTF Gas estimate</div>
</div>""", unsafe_allow_html=True)

        cc = "#ff4757" if r["currency_label"] == "Depreciate" else "#2ed573"
        mc = "#ff4757" if r["market_label"]   == "Fall"       else "#2ed573"
        with d2:
            st.markdown(f"""
<div class="domain-card">
  <div class="card-title">💱 Currency Depreciation Risk</div>
  <div class="card-value" style="color:{cc};font-size:1.25rem;">{r['currency_label']}</div>
  <div class="card-title" style="margin-top:0.8rem;">📈 Local Market Disruption</div>
  <div class="card-value" style="color:{mc};font-size:1.25rem;">{r['market_label']}</div>
</div>""", unsafe_allow_html=True)

        fc   = {"High": "#ff4757", "Medium": "#ffa502", "Low": "#2ed573"}[r["food_label"]]
        comm = ", ".join(r["commodities"]) or "No major disruption"
        with d3:
            st.markdown(f"""
<div class="domain-card">
  <div class="card-title">🌾 Inflation / Food Risk</div>
  <div class="card-value" style="color:{fc};font-size:1.25rem;">{r['food_label']}</div>
  <div class="card-sub">{comm}</div>
</div>""", unsafe_allow_html=True)

        frc   = {"High": "#ff4757", "Medium": "#ffa502", "Low": "#2ed573"}[r["fert_risk"]]
        fcomm = {"High": "Urea · Potash · Phosphate", "Medium": "Urea · Potash", "Low": "Minimal impact"}[r["fert_risk"]]
        with d4:
            st.markdown(f"""
<div class="domain-card">
  <div class="card-title">🧪 Fertilizer Supply Risk</div>
  <div class="card-value" style="color:{frc};font-size:1.25rem;">{r['fert_risk']}</div>
  <div class="card-sub">{fcomm}</div>
</div>""", unsafe_allow_html=True)

        # ── Confidence charts ──────────────────────────────────────────────────
        st.markdown('<div class="section-header">Prediction Confidence</div>', unsafe_allow_html=True)
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            lbs = [r["CURRENCY_LABELS"][c] for c in r["currency_classes"]]
            st.plotly_chart(build_prob_bar(lbs, r["currency_probs"], "Currency Direction",
                            ["#ff4757", "#2ed573", "#58a6ff"][:len(lbs)]), width='stretch')
        with pc2:
            lbs = [r["MARKET_LABELS"][c] for c in r["market_classes"]]
            st.plotly_chart(build_prob_bar(lbs, r["market_probs"], "Market Impact",
                            ["#ff4757", "#2ed573", "#58a6ff"][:len(lbs)]), width='stretch')
        with pc3:
            lbs = [r["RISK_LABELS"][c] for c in r["food_classes"]]
            st.plotly_chart(build_prob_bar(lbs, r["food_probs"], "Food Risk",
                            ["#2ed573", "#ffa502", "#ff4757"][:len(lbs)]), width='stretch')

    else:
        # ── Crisis Snapshot cards ───────────────────────────────────────────────
        st.markdown('<div class="section-header">⚡ Pre-loaded Crisis Snapshots</div>',
                    unsafe_allow_html=True)
        st.caption("Select a country in the sidebar and click **Predict Impact** for full analysis")

        SCENARIOS = [
            ("Germany",    "Active War",           3, "Gas crisis — 65% Russian gas"),
            ("Egypt",      "Active War",           3, "Wheat crisis — 80% wheat from zone"),
            ("Brazil",     "Sanctions Escalation", 2, "Fertilizer crunch — 65% Russian potash"),
            ("Turkey",     "Active War",           2, "Grain blockade — Black Sea transit hub"),
            ("Japan",      "Sanctions Escalation", 2, "LNG squeeze — Sakhalin-2 exposure"),
            ("USA",        "Continued Tension",    2, "Inflation surge + LNG export windfall"),
            ("Lebanon",    "Active War",           3, "Food collapse — 85% wheat imported"),
            ("India",      "Sanctions Escalation", 2, "Fertilizer shock + discounted oil"),
            ("Indonesia",  "Active War",           2, "Wheat import disruption"),
        ]

        cols = st.columns(3)
        for i, (country, ct, ci, blurb) in enumerate(SCENARIOS):
            o, t, f, fr = get_dependency(country)
            geo = get_geo_enc(country)
            r_sc = cached_predict(ci, CONFLICT_PHASE_ENC[ct], o, t, f, fr, geo)
            score = r_sc["risk_score"]
            col   = risk_color(score)
            bc    = badge_class(score)
            pflag = COUNTRY_PROFILES.get(country, {}).get("flag", "🏳")

            with cols[i % 3]:
                st.markdown(f"""
<div class="snap-card">
  <div class="snap-flag">{pflag}</div>
  <div class="snap-name">{country}</div>
  <div class="snap-score" style="color:{col};">{score}<span style="font-size:1rem;color:#8b949e;font-weight:400;">/10</span></div>
  <div class="snap-pills">
    <span class="snap-pill">⚡ {r_sc['oil_change']:+.0f}%</span>
    <span class="snap-pill">💱 {r_sc['currency_label']}</span>
    <span class="snap-pill">🌾 {r_sc['food_label']}</span>
    <span class="snap-pill">🧪 {r_sc['fert_risk']}</span>
  </div>
  <div class="card-sub" style="margin-top:0.6rem;font-size:0.75rem;">{blurb}</div>
</div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2: World Risk Map
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🗺️ Global Risk Choropleth — Russia-Ukraine War Impact")
    st.caption("Active War · High Intensity · Color = ML-predicted risk score (0–10)")

    st.plotly_chart(build_choropleth(all_scores), width='stretch')

    # Sortable risk league table
    st.markdown('<div class="section-header">Country Risk League Table</div>', unsafe_allow_html=True)
    league_rows = []
    for country, score in sorted(all_scores.items(), key=lambda x: -x[1]):
        # find country name by iso
        cname = next((c for c, p in COUNTRY_PROFILES.items() if p["iso"] == country), country)
        pf    = COUNTRY_PROFILES.get(cname, {})
        o, t, f, fr = get_dependency(cname)
        league_rows.append({
            "Rank":     None,
            "Flag":     pf.get("flag", ""),
            "Country":  cname,
            "Risk Score": score,
            "Primary Risk": pf.get("primary_risk", ""),
            "Energy Dep.": f"{int(o*100)}%",
            "Food Dep.":   f"{int(f*100)}%",
            "Fert. Dep.":  f"{int(fr*100)}%",
            "Crisis":      pf.get("crisis",""),
        })
    league_df = pd.DataFrame(league_rows).reset_index(drop=True)
    league_df["Rank"] = range(1, len(league_df) + 1)
    st.dataframe(league_df, width='stretch', hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;
            gap:0.5rem;color:#8b949e;font-size:0.78rem;">
  <span>🌍 <b>WarRipple Global</b> &nbsp;·&nbsp; Russia-Ukraine Impact Dashboard</span>
  <span>
    Models: XGBoost + Random Forest &nbsp;·&nbsp;
    Data: IEA · FAO · UN Comtrade · World Bank &nbsp;·&nbsp;
    UI: Streamlit
  </span>
</div>
""", unsafe_allow_html=True)
