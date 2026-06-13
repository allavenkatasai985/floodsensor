"""
app.py  —  FloodSense AI v2.0
Run:  streamlit run app.py
"""

import os, pickle, json, datetime
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data_preprocessing import FEATURE_COLS

# ── auto-train if pkl missing ─────────────────────────────────────────────────
def _ensure_artefacts():
    if not (os.path.exists("flood_model.pkl") and os.path.exists("scaler.pkl")):
        with st.spinner("First run: training model (~20 sec)…"):
            from model_training import (generate_dataset, preprocess,
                                        save_artefacts, train_model, save_model)
            df = generate_dataset()
            Xtr,Xte,ytr,yte,sc,dfc = preprocess(df)
            save_artefacts(sc, dfc)
            m = train_model(Xtr, ytr)
            save_model(m)

@st.cache_resource
def load_artefacts():
    _ensure_artefacts()
    with open("flood_model.pkl","rb") as f: model  = pickle.load(f)
    with open("scaler.pkl",     "rb") as f: scaler = pickle.load(f)
    df = pd.read_csv("flood_data.csv")
    metrics = json.load(open("model_metrics.json")) if os.path.exists("model_metrics.json") else {}
    return model, scaler, df, metrics

# ── weather helper ────────────────────────────────────────────────────────────
def fetch_weather(city, api_key):
    r = requests.get(
        f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric",
        timeout=8)
    r.raise_for_status()
    d = r.json()
    return {
        "Rainfall_mm":      round(d.get("rain",{}).get("1h",0)*24, 2),
        "Temperature_C":    round(d["main"]["temp"], 2),
        "Humidity_pct":     round(d["main"]["humidity"], 2),
        "Wind_Speed_kmh":   round(d["wind"]["speed"]*3.6, 2),
        "Cloud_Cover_pct":  round(d["clouds"]["all"], 2),
        "Pressure_hPa":     round(d["main"]["pressure"], 2),
        "city_name":        d.get("name", city),
        "country":          d["sys"]["country"],
        "description":      d["weather"][0]["description"].title(),
    }

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="FloodSense AI", page_icon="🌊",
                   layout="wide", initial_sidebar_state="expanded")

# ── session state ─────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state: st.session_state.dark_mode = True
if "history"   not in st.session_state: st.session_state.history   = []

dark = st.session_state.dark_mode

# ── CSS ───────────────────────────────────────────────────────────────────────
BG      = "linear-gradient(160deg,#020c1b,#0a1628,#050e20)" if dark else "linear-gradient(160deg,#e8f4fd,#f0f8ff,#ddeeff)"
TEXT    = "#e2f4fd"   if dark else "#0a1628"
CARD    = "rgba(255,255,255,0.04)" if dark else "rgba(255,255,255,0.85)"
BORDER  = "rgba(255,255,255,0.08)" if dark else "rgba(14,165,233,0.25)"
SUB     = "#64b5d9"   if dark else "#0369a1"
SBG     = "rgba(10,22,40,0.95)"    if dark else "rgba(219,239,255,0.95)"
SBORDER = "rgba(56,189,248,0.2)"   if dark else "rgba(14,165,233,0.3)"
ICARD   = "rgba(14,165,233,0.07)"  if dark else "rgba(14,165,233,0.12)"
ICTEXT  = "#bae6fd" if dark else "#0c4a6e"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
html,body,*{{font-family:'Space Grotesk',sans-serif!important;}}
html,body,.stApp,.main,.block-container,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"],
[data-testid="stMainBlockContainer"],
section[data-testid="stMain"]{{background:{BG}!important;}}
[data-testid="stSidebar"],[data-testid="stSidebar"]>div,
[data-testid="stSidebarContent"]{{background:{SBG}!important;border-right:1px solid {SBORDER}!important;}}
html,body,p,span,label,div,li,td,th,h1,h2,h3,h4,h5,h6,
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,
[data-testid="stSidebar"] p{{color:{TEXT}!important;}}
[data-testid="stSlider"] span,[data-testid="stSlider"] p,
[data-testid="stSlider"] div{{color:{TEXT}!important;}}
[data-testid="stTabs"] button p,[data-testid="stTabs"] button span{{color:{TEXT}!important;}}
[data-testid="stTabs"] [aria-selected="true"] p{{color:#38bdf8!important;}}
[data-testid="metric-container"]{{background:{CARD}!important;border:1px solid {BORDER}!important;border-radius:12px!important;padding:16px!important;backdrop-filter:blur(12px)!important;}}
[data-testid="stMetricValue"],[data-testid="stMetricLabel"]{{color:{TEXT}!important;}}
hr{{border-color:{BORDER}!important;}}
.stButton>button{{background:linear-gradient(135deg,#0ea5e9,#0284c7)!important;color:white!important;border:none!important;border-radius:10px!important;font-weight:600!important;padding:.6rem 1.5rem!important;transition:all .2s!important;box-shadow:0 4px 20px rgba(14,165,233,.35)!important;}}
.stButton>button:hover{{transform:translateY(-2px);box-shadow:0 8px 30px rgba(14,165,233,.5)!important;}}
[data-testid="stTextInput"] input{{background:{CARD}!important;color:{TEXT}!important;border:1px solid {BORDER}!important;border-radius:8px!important;}}
.risk-badge{{display:inline-block;border-radius:50px;padding:8px 24px;font-weight:700;font-size:1.15rem;letter-spacing:1px;margin-top:8px;}}
.badge-low{{background:rgba(34,197,94,.15);border:2px solid #22c55e;color:#4ade80!important;}}
.badge-med{{background:rgba(234,179,8,.15);border:2px solid #eab308;color:#facc15!important;}}
.badge-high{{background:rgba(239,68,68,.15);border:2px solid #ef4444;color:#f87171!important;}}
.icard{{background:{ICARD};border-left:3px solid #0ea5e9;border-radius:0 10px 10px 0;padding:14px 18px;margin:8px 0;font-size:.93rem;color:{ICTEXT}!important;}}
.icard *{{color:{ICTEXT}!important;}}
</style>
""", unsafe_allow_html=True)

# ── load ──────────────────────────────────────────────────────────────────────
model, scaler, df, saved_metrics = load_artefacts()

# ── HEADER + TOGGLE ───────────────────────────────────────────────────────────
c_title, c_toggle = st.columns([5, 1])
with c_title:
    st.markdown(f"""
    <div style="padding:1.2rem 0 .4rem">
      <h1 style="font-size:2.5rem;font-weight:700;margin:0;color:{TEXT}">
        🌊 FloodSense <span style="color:#38bdf8">AI</span>
        <span style="font-size:.85rem;font-weight:400;color:{SUB};margin-left:10px">v2.0</span>
      </h1>
      <p style="color:{SUB};margin:.3rem 0 0">ML Flood Risk Prediction · Ensemble Model · Live Weather · 8 Features</p>
    </div>""", unsafe_allow_html=True)
with c_toggle:
    st.markdown("<div style='padding-top:1.8rem'></div>", unsafe_allow_html=True)
    toggle_label = "☀️ Light" if dark else "🌙 Dark"
    if st.button(toggle_label, key="theme_toggle"):
        st.session_state.dark_mode = not dark
        st.rerun()

st.divider()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌡️ Environmental Inputs")
    st.markdown("---")
    st.markdown("### 🌐 Live Weather (optional)")
    owm_key  = st.text_input("OpenWeatherMap API Key", type="password", placeholder="Free key from openweathermap.org")
    city_inp = st.text_input("City Name", placeholder="e.g. Mumbai")
    if st.button("🔄 Fetch Live Weather", key="fetch_wx"):
        if owm_key and city_inp:
            with st.spinner("Fetching…"):
                try:
                    lw = fetch_weather(city_inp.strip(), owm_key.strip())
                    st.session_state["live_weather"] = lw
                    st.success(f"✅ {lw['city_name']}, {lw['country']} — {lw['description']}")
                except Exception as e:
                    st.error(f"❌ {e}")
        else:
            st.warning("Enter API key and city.")

    st.markdown("---")
    st.markdown("### 🎛️ Manual Inputs")

    def _lw(k, fb):
        return float(st.session_state.get("live_weather", {}).get(k, fb))

    rainfall      = st.slider("💧 Rainfall (mm/day)",    0.0, 300.0, _lw("Rainfall_mm",    80.0), 0.5)
    temperature   = st.slider("🌡️ Temperature (°C)",     10.0,  45.0, _lw("Temperature_C",  28.0), 0.5)
    humidity      = st.slider("💨 Humidity (%)",          20.0, 100.0, _lw("Humidity_pct",   65.0), 0.5)
    river_level   = st.slider("🌊 River Level (m)",       0.0,  15.0, 4.0,  0.1)
    soil_moisture = st.slider("🌱 Soil Moisture (%)",     0.0, 100.0, 50.0, 0.5)
    wind_speed    = st.slider("🌬️ Wind Speed (km/h)",     0.0, 120.0, _lw("Wind_Speed_kmh", 20.0), 0.5)
    cloud_cover   = st.slider("☁️ Cloud Cover (%)",       0.0, 100.0, _lw("Cloud_Cover_pct",40.0), 0.5)
    pressure      = st.slider("🔵 Pressure (hPa)",      970.0,1030.0, _lw("Pressure_hPa", 1013.0), 0.5)

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Flood Risk", key="predict")

# ── PREDICT ───────────────────────────────────────────────────────────────────
input_df     = pd.DataFrame([[rainfall, temperature, humidity, river_level,
                               soil_moisture, wind_speed, cloud_cover, pressure]],
                             columns=FEATURE_COLS)
scaled_input = pd.DataFrame(scaler.transform(input_df), columns=FEATURE_COLS)
flood_prob   = model.predict_proba(scaled_input)[0][1]

if   flood_prob < 0.35: risk_label, badge_cls, gcol = "LOW RISK",    "badge-low",  "#22c55e"
elif flood_prob < 0.65: risk_label, badge_cls, gcol = "MEDIUM RISK", "badge-med",  "#eab308"
else:                   risk_label, badge_cls, gcol = "HIGH RISK",   "badge-high", "#ef4444"

if predict_btn:
    st.session_state.history.insert(0, {
        "Time": datetime.datetime.now().strftime("%H:%M:%S"),
        "Rainfall": rainfall, "River Level": river_level,
        "Soil Moisture": soil_moisture, "Wind": wind_speed,
        "Pressure": pressure,
        "Probability %": round(flood_prob*100, 1),
        "Risk": risk_label,
    })
    st.session_state.history = st.session_state.history[:20]

# ── ALERT BANNER ──────────────────────────────────────────────────────────────
if   flood_prob >= 0.65: st.error  ("🚨 **FLOOD ALERT** — High probability! Take immediate precautionary action.")
elif flood_prob >= 0.35: st.warning("⚠️ **FLOOD WATCH** — Moderate risk. Monitor conditions closely.")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Prediction","📊 Data Insights","🌐 Live Weather","📜 History","ℹ️ About"])

# ════════════════════════════════════════════════════════════
# TAB 1 — Prediction
# ════════════════════════════════════════════════════════════
with tab1:
    cl, cr = st.columns(2, gap="large")

    with cl:
        st.markdown("### Current Input Summary")
        items = {
            "💧 Rainfall":f"{rainfall:.1f} mm/day","🌡️ Temperature":f"{temperature:.1f} °C",
            "💨 Humidity":f"{humidity:.1f} %","🌊 River Level":f"{river_level:.2f} m",
            "🌱 Soil Moisture":f"{soil_moisture:.1f} %","🌬️ Wind Speed":f"{wind_speed:.1f} km/h",
            "☁️ Cloud Cover":f"{cloud_cover:.1f} %","🔵 Pressure":f"{pressure:.1f} hPa",
        }
        ca, cb = st.columns(2)
        for i,(k,v) in enumerate(items.items()):
            (ca if i%2==0 else cb).metric(k, v)

    with cr:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(flood_prob*100, 1),
            number={"suffix":"%","font":{"size":42,"color":TEXT}},
            gauge={
                "axis":{"range":[0,100],"tickcolor":"#38bdf8"},
                "bar":{"color":gcol,"thickness":0.25},
                "bgcolor":"rgba(0,0,0,0)",
                "steps":[
                    {"range":[0,35],"color":"rgba(34,197,94,.12)"},
                    {"range":[35,65],"color":"rgba(234,179,8,.12)"},
                    {"range":[65,100],"color":"rgba(239,68,68,.12)"},
                ],
                "threshold":{"line":{"color":gcol,"width":3},"value":flood_prob*100},
            },
            title={"text":"Flood Probability","font":{"color":SUB,"size":15}},
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                            height=280,margin=dict(l=20,r=20,t=40,b=10),font={"color":TEXT})
        st.plotly_chart(fig_g, use_container_width=True)
        st.markdown(f"<div style='text-align:center'><span class='risk-badge {badge_cls}'>{risk_label}</span></div>",
                    unsafe_allow_html=True)

    # Radar
    st.markdown("### Input Radar (8 features)")
    nv = [rainfall/300,temperature/45,humidity/100,river_level/15,
          soil_moisture/100,wind_speed/120,cloud_cover/100,(1030-pressure)/60]
    rl = ["Rainfall","Temperature","Humidity","River Level",
          "Soil Moisture","Wind Speed","Cloud Cover","Low Pressure"]
    fig_r = go.Figure(go.Scatterpolar(
        r=nv+[nv[0]], theta=rl+[rl[0]], fill="toself",
        fillcolor="rgba(14,165,233,0.18)",
        line=dict(color="#38bdf8",width=2), marker=dict(color="#38bdf8",size=7),
    ))
    fig_r.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True,range=[0,1],
                            gridcolor="rgba(255,255,255,0.08)",
                            tickfont=dict(color=SUB)),
            angularaxis=dict(tickfont=dict(color=TEXT,size=12),
                             gridcolor="rgba(255,255,255,0.06)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",height=400,margin=dict(l=50,r=50,t=30,b=30),
    )
    st.plotly_chart(fig_r, use_container_width=True)

    # Recommendations
    st.markdown("### 📋 Action Recommendations")
    if flood_prob < 0.35:
        recs=["✅ Conditions are normal. No immediate action required.",
              "📊 Continue routine environmental monitoring.",
              "🗂️ Keep emergency contact list updated."]
    elif flood_prob < 0.65:
        recs=["⚠️ Monitor river and rainfall levels hourly.",
              "🏠 Clear drainage systems and gutters.",
              "📦 Prepare emergency kit with essentials.",
              "📻 Stay updated on local weather broadcasts."]
    else:
        recs=["🚨 Evacuate low-lying areas immediately.",
              "🆘 Contact local disaster management authorities.",
              "🚧 Avoid crossing flooded roads or bridges.",
              "📱 Alert neighbours and share emergency contacts.",
              "💧 Store clean drinking water for 72+ hours."]
    for r in recs:
        st.markdown(f"<div class='icard'>{r}</div>", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 2 — Data Insights
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Dataset Overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Records",  f"{len(df):,}")
    c2.metric("Flood Events",   f"{df['Flood_Risk'].sum():,}")
    c3.metric("Flood Rate",     f"{df['Flood_Risk'].mean()*100:.1f}%")
    c4.metric("Features Used",  "8")

    tmpl = "plotly_dark" if dark else "plotly_white"
    layout_kw = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

    st.markdown("#### Rainfall vs Flood Risk")
    fig_box = px.box(df, x="Flood_Risk", y="Rainfall_mm",
                     color="Flood_Risk",
                     color_discrete_map={0:"#22c55e",1:"#ef4444"},
                     labels={"Flood_Risk":"Flood (0=No,1=Yes)","Rainfall_mm":"Rainfall (mm/day)"},
                     template=tmpl)
    fig_box.update_layout(**layout_kw, showlegend=False, height=350)
    st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("#### River Level vs Soil Moisture")
    smp = df.sample(min(800,len(df)), random_state=1)
    fig_sc = px.scatter(smp, x="River_Level_m", y="Soil_Moisture_pct",
                        color=smp["Flood_Risk"].map({0:"No Flood",1:"Flood"}),
                        color_discrete_map={"No Flood":"#22c55e","Flood":"#ef4444"},
                        opacity=0.65, template=tmpl,
                        labels={"River_Level_m":"River Level (m)","Soil_Moisture_pct":"Soil Moisture (%)"})
    fig_sc.update_layout(**layout_kw, height=380, legend_title_text="")
    st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("#### Wind Speed Distribution by Risk")
    fig_vl = px.violin(df, x="Flood_Risk", y="Wind_Speed_kmh",
                       color="Flood_Risk",
                       color_discrete_map={0:"#22c55e",1:"#ef4444"},
                       box=True, points=False, template=tmpl,
                       labels={"Wind_Speed_kmh":"Wind Speed (km/h)","Flood_Risk":"Flood Risk"})
    fig_vl.update_layout(**layout_kw, showlegend=False, height=340)
    st.plotly_chart(fig_vl, use_container_width=True)

    st.markdown("#### Correlation Heatmap (8 features)")
    corr = df[FEATURE_COLS].corr()
    fig_hm = px.imshow(corr, text_auto=".2f",
                       color_continuous_scale="Blues",
                       template=tmpl, aspect="auto", zmin=-1, zmax=1)
    fig_hm.update_layout(**layout_kw, height=450)
    st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("#### Sample Data")
    st.dataframe(df.head(10), use_container_width=True)
    st.download_button("⬇️ Download Full Dataset (CSV)",
                       df.to_csv(index=False).encode(),
                       file_name="flood_data.csv", mime="text/csv")

# ════════════════════════════════════════════════════════════
# TAB 3 — Live Weather
# ════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🌐 Live Weather Integration")
    st.markdown("<div class='icard'>Enter your free <b>OpenWeatherMap API key</b> in the sidebar, type a city, and click <b>Fetch Live Weather</b>. Sliders auto-populate with real-time data.</div>", unsafe_allow_html=True)

    if "live_weather" in st.session_state:
        lw = st.session_state["live_weather"]
        st.markdown(f"### 📍 {lw['city_name']}, {lw['country']}  —  {lw['description']}")
        wc1,wc2,wc3,wc4 = st.columns(4)
        wc1.metric("🌡️ Temperature", f"{lw['Temperature_C']} °C")
        wc2.metric("💨 Humidity",    f"{lw['Humidity_pct']} %")
        wc3.metric("🌬️ Wind Speed",  f"{lw['Wind_Speed_kmh']} km/h")
        wc4.metric("🔵 Pressure",    f"{lw['Pressure_hPa']} hPa")
        wc5,wc6 = st.columns(2)
        wc5.metric("☁️ Cloud Cover",    f"{lw['Cloud_Cover_pct']} %")
        wc6.metric("💧 Est. Rainfall",  f"{lw['Rainfall_mm']} mm")
        st.info("River Level and Soil Moisture are not provided by weather APIs — set them manually in the sidebar.")
    else:
        st.markdown("<div class='icard' style='text-align:center;padding:2.5rem;'><h3 style='color:#38bdf8'>No live data yet</h3><p>Use the sidebar to fetch weather for any city. Get a free API key at openweathermap.org</p></div>", unsafe_allow_html=True)

    st.markdown("### 🗝️ How to Get a Free API Key")
    for s in [("1️⃣ Sign up","Go to openweathermap.org and create a free account."),
               ("2️⃣ API Keys","Profile → API Keys tab."),
               ("3️⃣ Copy","Copy the default key (active within 10 min of signup)."),
               ("4️⃣ Paste","Paste it into the sidebar field and fetch any city.")]:
        st.markdown(f"<div class='icard'><b>{s[0]}</b> — {s[1]}</div>", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TAB 4 — History
# ════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 📜 Prediction History")
    if not st.session_state.history:
        st.info("No predictions yet. Press **🔍 Predict Flood Risk** in the sidebar to log entries.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)

        def colour_risk(val):
            if "HIGH"   in str(val): return "background-color:rgba(239,68,68,.25)"
            if "MEDIUM" in str(val): return "background-color:rgba(234,179,8,.25)"
            return "background-color:rgba(34,197,94,.15)"

        try:
            styled = hist_df.style.map(colour_risk, subset=["Risk"])
        except AttributeError:
            styled = hist_df.style.applymap(colour_risk, subset=["Risk"])

        st.dataframe(styled, use_container_width=True)
        st.download_button("⬇️ Export History (CSV)",
                           hist_df.to_csv(index=False).encode(),
                           file_name="prediction_history.csv", mime="text/csv")

        if len(hist_df) > 1:
            st.markdown("#### Probability Trend")
            tmpl = "plotly_dark" if dark else "plotly_white"
            fig_tr = px.line(hist_df[::-1].reset_index(drop=True),
                             y="Probability %", markers=True,
                             color_discrete_sequence=["#38bdf8"], template=tmpl)
            fig_tr.add_hline(y=65, line_dash="dash", line_color="#ef4444",
                             annotation_text="High Risk")
            fig_tr.add_hline(y=35, line_dash="dash", line_color="#eab308",
                             annotation_text="Medium Risk")
            fig_tr.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                 plot_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(fig_tr, use_container_width=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

# ════════════════════════════════════════════════════════════
# TAB 5 — About
# ════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 🤖 How the Model Works")
    for s in [
        ("1️⃣ Data","10 000 synthetic samples, 8 features, seasonal monsoon weighting, ~3% injected missing values."),
        ("2️⃣ Preprocessing","Median imputation + StandardScaler normalisation."),
        ("3️⃣ Split","80/20 train-test with stratification."),
        ("4️⃣ Ensemble","Random Forest (200 trees) + Gradient Boosting (150 est.) via soft voting 2:1."),
        ("5️⃣ Risk Levels","< 35% → Low · 35–65% → Medium · > 65% → High with live alert banners."),
        ("6️⃣ Live Weather","Optional OpenWeatherMap API fills 6 of 8 features automatically."),
    ]:
        st.markdown(f"<div class='icard'><b>{s[0]}</b> — {s[1]}</div>", unsafe_allow_html=True)

    st.markdown("### 📐 Feature Importance")
    rf_est = model.named_estimators_["rf"]
    imp_df = pd.DataFrame({"Feature":FEATURE_COLS,"Importance":rf_est.feature_importances_})\
               .sort_values("Importance", ascending=True)
    fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                     color="Importance",
                     color_continuous_scale=["#0ea5e9","#38bdf8","#7dd3fc"],
                     template="plotly_dark" if dark else "plotly_white")
    fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          height=360, showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

    if saved_metrics:
        st.markdown("### 📋 Model Performance")
        cols = st.columns(len(saved_metrics))
        for col,(k,v) in zip(cols, saved_metrics.items()):
            col.metric(k, f"{v*100:.1f}%")

    st.markdown("### 🌊 Risk Classification Table")
    st.table(pd.DataFrame({
        "Risk Level":["🟢 Low","🟡 Medium","🔴 High"],
        "Probability":["0–35%","35–65%","65–100%"],
        "Action":["Normal monitoring","Heightened vigilance","Immediate precautions"],
    }))
    st.markdown("<div class='icard'><b>FloodSense AI v2.0</b> · Built for Innovathon 2K26 · Dataset is synthetic; replace with real IMD/CWC sensor data for production.</div>", unsafe_allow_html=True)