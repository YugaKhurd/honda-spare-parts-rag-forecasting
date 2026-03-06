"""
Week 4 — Honda Spare Parts RAG Dashboard
Run: streamlit run app/streamlit_app.py
"""

import sys
import os
import json
import warnings
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Paths & env ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

def load_env():
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip('"').strip("'")

load_env()

import streamlit as st

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Honda Parts Intelligence",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark Honda-inspired theme */
.stApp {
    background: #0a0e1a;
    color: #e8eaf0;
}

section[data-testid="stSidebar"] {
    background: #0d1225 !important;
    border-right: 1px solid #1e2a45;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #0d1225 0%, #1a2744 50%, #0d1225 100%);
    border: 1px solid #e63946;
    border-radius: 12px;
    padding: 28px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(230,57,70,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.main-header h1 {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 4px 0;
    letter-spacing: 1px;
}
.main-header p {
    color: #8892a4;
    margin: 0;
    font-size: 0.95rem;
    font-weight: 300;
}
.honda-badge {
    display: inline-block;
    background: #e63946;
    color: white;
    font-family: 'Rajdhani', sans-serif;
    font-weight: 700;
    font-size: 0.75rem;
    letter-spacing: 2px;
    padding: 3px 10px;
    border-radius: 3px;
    margin-bottom: 10px;
}

/* Metric cards */
.metric-card {
    background: #0d1225;
    border: 1px solid #1e2a45;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #e63946; }
.metric-value {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #e63946;
    line-height: 1;
}
.metric-label {
    color: #8892a4;
    font-size: 0.78rem;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-top: 6px;
}

/* Chat bubbles */
.user-bubble {
    background: #1a2744;
    border: 1px solid #2a3d66;
    border-radius: 12px 12px 2px 12px;
    padding: 14px 18px;
    margin: 10px 0;
    color: #c8d0e0;
    font-size: 0.95rem;
    max-width: 85%;
    margin-left: auto;
}
.assistant-bubble {
    background: #0d1225;
    border: 1px solid #1e2a45;
    border-left: 3px solid #e63946;
    border-radius: 2px 12px 12px 12px;
    padding: 16px 20px;
    margin: 10px 0;
    color: #d0d8e8;
    font-size: 0.93rem;
    line-height: 1.7;
    max-width: 92%;
}
.source-tag {
    display: inline-block;
    background: #111827;
    border: 1px solid #1e2a45;
    color: #4a9eff;
    font-size: 0.72rem;
    padding: 2px 8px;
    border-radius: 4px;
    margin: 4px 3px 0 0;
}

/* Section headers */
.section-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #ffffff;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding-bottom: 8px;
    border-bottom: 1px solid #1e2a45;
    margin-bottom: 16px;
}

/* Quick question pills */
.pill-container { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }

/* Streamlit overrides */
div[data-testid="stTextInput"] input {
    background: #0d1225 !important;
    border: 1px solid #2a3d66 !important;
    border-radius: 8px !important;
    color: #e8eaf0 !important;
    font-size: 0.95rem !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #e63946 !important;
    box-shadow: 0 0 0 2px rgba(230,57,70,0.15) !important;
}
.stButton > button {
    background: #e63946 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    padding: 0.5rem 1.4rem !important;
}
.stButton > button:hover {
    background: #c0303b !important;
    transform: translateY(-1px);
}
.stSelectbox > div > div {
    background: #0d1225 !important;
    border-color: #2a3d66 !important;
    color: #e8eaf0 !important;
}
div[data-testid="stMarkdownContainer"] h3 {
    font-family: 'Rajdhani', sans-serif;
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

# ── Data loaders (cached) ─────────────────────────────────────
@st.cache_data
def load_data():
    clean  = pd.read_csv(BASE_DIR / "data/processed/honda_cleaned.csv", parse_dates=["date"])
    monthly = pd.read_csv(BASE_DIR / "data/processed/honda_monthly.csv", parse_dates=["date"])
    return clean, monthly

@st.cache_data
def load_forecasts():
    fc_path = BASE_DIR / "data/processed/forecasts/forecast_summary.json"
    if fc_path.exists():
        with open(fc_path) as f:
            return json.load(f)
    return {}

@st.cache_resource
def load_rag():
    try:
        from pipeline.qa_chain import ask, retrieve_context
        return ask, retrieve_context
    except Exception as e:
        return None, None

def safe_val(v):
    if isinstance(v, list): return int(sum(v))
    return int(v)

# ── Load everything ───────────────────────────────────────────
df, df_monthly = load_data()
forecasts      = load_forecasts()
ask_fn, _      = load_rag()

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="honda-badge">HONDA INDIA</div>', unsafe_allow_html=True)
    st.markdown("### 🚗 Parts Intelligence")
    st.markdown('<p style="color:#8892a4;font-size:0.82rem;">RAG + Forecasting Dashboard</p>', unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["💬 Ask AI", "📊 Sales Overview", "🔮 Forecasts", "🏎️ By Car Model"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown('<p class="section-title">Dataset Info</p>', unsafe_allow_html=True)

    total_units = int(df["quantity"].sum())
    unique_parts = df["part_name"].nunique()
    date_min = df["date"].min().strftime("%b %Y")
    date_max = df["date"].max().strftime("%b %Y")

    st.markdown(f"""
    <div style="color:#8892a4;font-size:0.82rem;line-height:2;">
    📅 {date_min} → {date_max}<br>
    📦 {unique_parts:,} unique parts<br>
    🔢 {total_units:,} total units<br>
    🚘 {df['car_model'].nunique()} car models
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="honda-badge">AI POWERED</div>
    <h1>🚗 Honda Parts Intelligence</h1>
    <p>RAG-powered demand forecasting · 4 years · 161,000+ transactions · XGBoost + Prophet + Claude AI</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{total_units/1e6:.2f}M</div><div class="metric-label">Total Units Sold</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{unique_parts:,}</div><div class="metric-label">Unique Parts</div></div>', unsafe_allow_html=True)
with k3:
    monsoon_pct = int(df[df["season"]=="Monsoon"]["quantity"].sum() / df["quantity"].sum() * 100)
    st.markdown(f'<div class="metric-card"><div class="metric-value">{monsoon_pct}%</div><div class="metric-label">Monsoon Share</div></div>', unsafe_allow_html=True)
with k4:
    top_model = df.groupby("car_model")["quantity"].sum().idxmax()
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="font-size:1.1rem">{top_model}</div><div class="metric-label">Top Car Model</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# PAGE: ASK AI
# ─────────────────────────────────────────────────────────────
if "💬 Ask AI" in page:
    st.markdown('<p class="section-title">Ask the AI Analyst</p>', unsafe_allow_html=True)

    # Quick question buttons
    QUICK_QS = [
        "Why is engine oil diesel demand high in monsoon?",
        "Which Honda model needs the most spare parts?",
        "What is the 6-month forecast for R-134A AC gas?",
        "Which parts should we stock before monsoon season?",
        "How is compressor oil demand trending?",
    ]

    st.markdown("**Quick questions:**")
    cols = st.columns(3)
    for i, q in enumerate(QUICK_QS):
        if cols[i % 3].button(f"💡 {q[:40]}...", key=f"quick_{i}"):
            st.session_state["pending_q"] = q

    st.markdown("---")

    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Input
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "Ask anything about Honda spare parts...",
            value=st.session_state.pop("pending_q", ""),
            placeholder="e.g. Why is brake pad demand rising in monsoon?",
            label_visibility="collapsed",
            key="chat_input"
        )
    with col_btn:
        send = st.button("Ask →", use_container_width=True)

    if (send or user_input) and user_input.strip():
        question = user_input.strip()

        with st.spinner("🔍 Retrieving context & generating answer..."):
            if ask_fn:
                answer = ask_fn(question, verbose=False)
            else:
                answer = "⚠️ RAG pipeline not loaded. Check that qa_chain.py is accessible."

        st.session_state.chat_history.append({"q": question, "a": answer})

    # Display chat history (newest first)
    for chat in reversed(st.session_state.chat_history):
        st.markdown(f'<div class="user-bubble">🧑 {chat["q"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="assistant-bubble">🤖 {chat["a"]}</div>', unsafe_allow_html=True)
        st.markdown('<div style="margin-bottom:8px"><span class="source-tag">ChromaDB</span><span class="source-tag">XGBoost Forecast</span><span class="source-tag">Claude AI</span></div>', unsafe_allow_html=True)

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat"):
            st.session_state.chat_history = []
            st.rerun()

# ─────────────────────────────────────────────────────────────
# PAGE: SALES OVERVIEW
# ─────────────────────────────────────────────────────────────
elif "📊 Sales Overview" in page:
    st.markdown('<p class="section-title">Sales Overview</p>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Monthly Trend", "🏆 Top Parts", "🌦️ Seasonal"])

    with tab1:
        monthly_rev = df.groupby(df["date"].dt.to_period("M"))["quantity"].sum().reset_index()
        monthly_rev["date"] = monthly_rev["date"].dt.to_timestamp()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly_rev["date"], y=monthly_rev["quantity"],
            mode="lines+markers", name="Units Sold",
            line=dict(color="#e63946", width=2.5),
            marker=dict(size=4),
            fill="tozeroy", fillcolor="rgba(230,57,70,0.08)"
        ))
        fig.update_layout(
            title="Monthly Units Sold (Jun 2020 – Mar 2024)",
            paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
            font=dict(color="#8892a4"), height=380,
            xaxis=dict(gridcolor="#1e2a45", title=""),
            yaxis=dict(gridcolor="#1e2a45", title="Units"),
            title_font=dict(color="#ffffff", family="Rajdhani", size=16),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        n = st.slider("Show top N parts", 5, 25, 15)
        top_parts = df.groupby("part_name")["quantity"].sum().sort_values(ascending=True).tail(n)
        fig = go.Figure(go.Bar(
            x=top_parts.values, y=top_parts.index,
            orientation="h", marker_color="#e63946",
            marker_line=dict(width=0),
        ))
        fig.update_layout(
            paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
            font=dict(color="#8892a4"), height=max(400, n * 28),
            xaxis=dict(gridcolor="#1e2a45", title="Total Units"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=11)),
            title="Top Parts by Total Quantity",
            title_font=dict(color="#ffffff", family="Rajdhani", size=16),
            margin=dict(l=220)
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        season_data = df.groupby("season")["quantity"].sum().reset_index()
        season_order = ["Summer", "Monsoon", "Post-Monsoon", "Winter"]
        season_data["season"] = pd.Categorical(season_data["season"], categories=season_order, ordered=True)
        season_data = season_data.sort_values("season")
        colors = ["#f4a261", "#2a9d8f", "#457b9d", "#264653"]
        fig = go.Figure(go.Bar(
            x=season_data["season"], y=season_data["quantity"],
            marker_color=colors, marker_line=dict(width=0),
        ))
        fig.update_layout(
            paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
            font=dict(color="#8892a4"), height=360,
            xaxis=dict(gridcolor="rgba(0,0,0,0)"),
            yaxis=dict(gridcolor="#1e2a45", title="Units"),
            title="Units Sold by Season",
            title_font=dict(color="#ffffff", family="Rajdhani", size=16),
        )
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# PAGE: FORECASTS
# ─────────────────────────────────────────────────────────────
elif "🔮 Forecasts" in page:
    st.markdown('<p class="section-title">6-Month Demand Forecasts</p>', unsafe_allow_html=True)

    if not forecasts:
        st.warning("No forecast data found. Run `python forecasting/train_models.py` first.")
    else:
        parts_with_fc = list(forecasts.keys())
        selected_part = st.selectbox("Select a part to view forecast", parts_with_fc)
        fc = forecasts[selected_part]

        col1, col2 = st.columns(2)

        for model_name, col in [("xgboost", col1), ("prophet", col2)]:
            with col:
                model_fc = fc.get(model_name, {})
                if not model_fc:
                    st.info(f"No {model_name} forecast available.")
                    continue

                try:
                    months = list(model_fc.keys())
                    values = [safe_val(v) for v in model_fc.values()]
                    total  = sum(values)

                    fig = go.Figure()

                    # Historical (last 12 months)
                    hist = df_monthly[df_monthly["part_name"] == selected_part].sort_values("date").tail(12)
                    if not hist.empty:
                        fig.add_trace(go.Scatter(
                            x=hist["date"], y=hist["total_qty"],
                            name="Historical", mode="lines+markers",
                            line=dict(color="#8892a4", width=1.5),
                            marker=dict(size=4)
                        ))

                    # Forecast
                    fig.add_trace(go.Bar(
                        x=months, y=values,
                        name=f"{model_name.title()} Forecast",
                        marker_color="#e63946" if model_name == "xgboost" else "#4a9eff",
                        opacity=0.85
                    ))

                    fig.update_layout(
                        title=f"{model_name.title()} — {selected_part[:30]}",
                        paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
                        font=dict(color="#8892a4"), height=340,
                        xaxis=dict(gridcolor="#1e2a45"),
                        yaxis=dict(gridcolor="#1e2a45", title="Units"),
                        title_font=dict(color="#ffffff", family="Rajdhani", size=14),
                        legend=dict(bgcolor="rgba(0,0,0,0)"),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{total:,}</div><div class="metric-label">6-Month Total ({model_name.title()})</div></div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Chart error: {e}")

# ─────────────────────────────────────────────────────────────
# PAGE: BY CAR MODEL
# ─────────────────────────────────────────────────────────────
elif "🏎️ By Car Model" in page:
    st.markdown('<p class="section-title">Sales by Car Model</p>', unsafe_allow_html=True)

    model_totals = df.groupby("car_model")["quantity"].sum().sort_values(ascending=False)
    fig = px.bar(
        x=model_totals.index, y=model_totals.values,
        labels={"x": "Model", "y": "Units Sold"},
        color=model_totals.values,
        color_continuous_scale=["#1a2744", "#e63946"],
    )
    fig.update_layout(
        paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
        font=dict(color="#8892a4"), height=380,
        xaxis=dict(gridcolor="rgba(0,0,0,0)", tickangle=30),
        yaxis=dict(gridcolor="#1e2a45"),
        title="Total Units by Honda Model",
        title_font=dict(color="#ffffff", family="Rajdhani", size=16),
        coloraxis_showscale=False,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Drill-down
    st.markdown("---")
    st.markdown('<p class="section-title">Model Drill-Down</p>', unsafe_allow_html=True)
    selected_model = st.selectbox("Select a car model", model_totals.index.tolist())

    col_a, col_b = st.columns(2)
    model_df = df[df["car_model"] == selected_model]

    with col_a:
        top_parts = model_df.groupby("part_name")["quantity"].sum().sort_values(ascending=True).tail(10)
        fig2 = go.Figure(go.Bar(
            x=top_parts.values, y=top_parts.index,
            orientation="h", marker_color="#e63946"
        ))
        fig2.update_layout(
            title=f"Top Parts — {selected_model}",
            paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
            font=dict(color="#8892a4"), height=360,
            xaxis=dict(gridcolor="#1e2a45"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=10)),
            title_font=dict(color="#ffffff", family="Rajdhani", size=14),
            margin=dict(l=180)
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        monthly_model = model_df.groupby(model_df["date"].dt.to_period("M"))["quantity"].sum().reset_index()
        monthly_model["date"] = monthly_model["date"].dt.to_timestamp()
        fig3 = go.Figure(go.Scatter(
            x=monthly_model["date"], y=monthly_model["quantity"],
            fill="tozeroy", line=dict(color="#4a9eff", width=2),
            fillcolor="rgba(74,158,255,0.08)"
        ))
        fig3.update_layout(
            title=f"Monthly Trend — {selected_model}",
            paper_bgcolor="#0d1225", plot_bgcolor="#0d1225",
            font=dict(color="#8892a4"), height=360,
            xaxis=dict(gridcolor="#1e2a45"),
            yaxis=dict(gridcolor="#1e2a45", title="Units"),
            title_font=dict(color="#ffffff", family="Rajdhani", size=14),
        )
        st.plotly_chart(fig3, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:30px 0 10px;color:#2a3d66;font-size:0.78rem;letter-spacing:1px;">
HONDA PARTS INTELLIGENCE · RAG + TIME SERIES · BUILT WITH PYTHON
</div>
""", unsafe_allow_html=True)