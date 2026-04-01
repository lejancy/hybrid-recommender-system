"""
app.py  ─  Hybrid Recommendation System
────────────────────────────────────────
Streamlit-based UI for the end-to-end recommendation system.

Author : Hybrid RecSys Project
Version: 1.0.0

Run:
    streamlit run app.py
"""

import os
import sys
import time
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu  # pip install streamlit-option-menu

# ── local modules ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import utils
from data_processing import run_pipeline
from model import HybridRecommender, save_model, load_model, MODEL_PATH

logging.basicConfig(level=logging.WARNING)

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch · Hybrid Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  h1, h2, h3               { font-family: 'DM Serif Display', serif; }

  /* ── Palette ── */
  :root {
    --bg:       #0d1117;
    --surface:  #161b22;
    --border:   #30363d;
    --accent:   #f78166;
    --accent2:  #79c0ff;
    --text:     #e6edf3;
    --muted:    #8b949e;
  }

  /* ── Layout ── */
  .main .block-container { padding: 2rem 3rem; max-width: 1400px; }
  .stApp { background: var(--bg); color: var(--text); }

  /* ── Cards ── */
  .rec-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 0.9rem;
    transition: border-color .2s, transform .15s;
  }
  .rec-card:hover { border-color: var(--accent); transform: translateY(-2px); }
  .rec-title  { font-family:'DM Serif Display',serif; font-size:1.05rem; color:var(--text); margin:0 0 .25rem; }
  .rec-meta   { font-size:.8rem; color:var(--muted); margin:0 0 .4rem; }
  .rec-genres { font-size:.78rem; }
  .tag {
    display:inline-block; padding:2px 9px; border-radius:20px;
    font-size:.72rem; margin-right:4px; margin-bottom:2px;
    border: 1px solid var(--border);
  }
  .tag-hybrid       { background:#2d333b; border-color:#f78166; color:#f78166; }
  .tag-collaborative{ background:#2d333b; border-color:#79c0ff; color:#79c0ff; }
  .tag-content      { background:#2d333b; border-color:#56d364; color:#56d364; }
  .tag-cold_start   { background:#2d333b; border-color:#e3b341; color:#e3b341; }

  /* ── Metric pill ── */
  .metric-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: .6rem 1rem;
    text-align: center;
  }
  .metric-val  { font-size:1.6rem; font-weight:600; color:var(--accent); }
  .metric-lbl  { font-size:.75rem; color:var(--muted); }

  /* ── Score bar ── */
  .score-bar-wrap { background:#21262d; border-radius:4px; height:6px; width:100%; }
  .score-bar      { background: linear-gradient(90deg,#f78166,#ffa657); border-radius:4px; height:6px; }

  /* ── Explanation box ── */
  .expl-box {
    background:#161b22; border-left:3px solid var(--accent2);
    padding:.5rem .8rem; border-radius:0 6px 6px 0;
    font-size:.8rem; color:var(--muted); margin-top:.4rem;
  }

  /* ── Login form ── */
  .login-card {
    background: var(--surface); border:1px solid var(--border);
    border-radius:16px; padding:2.5rem; max-width:420px; margin:3rem auto;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] { background: var(--surface) !important; }

  /* ── Hide streamlit chrome ── */
  #MainMenu, footer, header { visibility:hidden; }
  .stDeployButton          { display:none; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Session helpers
# ──────────────────────────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "logged_in":   False,
        "username":    "",
        "user_id":     None,
        "user_name":   "Guest",
        "data":        None,
        "model":       None,
        "model_ready": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ──────────────────────────────────────────────────────────────────────────────
# Data / model loading (cached)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load data + model once; cache in memory."""
    data = run_pipeline()
    if MODEL_PATH.exists():
        model = load_model()
    else:
        model = HybridRecommender(alpha=0.6, min_cf_ratings=5, cf_mode="item")
        model.fit(
            data["ui_matrix"],
            data["movies_df"],
            data["feature_matrix"],
            data["train_df"],
        )
        save_model(model)
    return data, model


# ──────────────────────────────────────────────────────────────────────────────
# Auth screen
# ──────────────────────────────────────────────────────────────────────────────

def show_login():
    st.markdown("""
    <div style='text-align:center;padding:2rem 0 1rem'>
      <span style='font-size:3rem'>🎬</span>
      <h1 style='font-size:2.4rem;margin:.4rem 0'>CineMatch</h1>
      <p style='color:#8b949e'>Hybrid AI-Powered Movie Recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    col = st.columns([1, 1.4, 1])[1]
    with col:
        with st.form("login_form"):
            st.markdown("**Sign in**")
            username = st.text_input("Username", placeholder="e.g. demo")
            password = st.text_input("Password", type="password", placeholder="password")
            submitted = st.form_submit_button("Continue →", use_container_width=True)

            if submitted:
                user = utils.authenticate(username, password)
                if user:
                    st.session_state.logged_in = True
                    st.session_state.username  = user["username"]
                    st.session_state.user_id   = user["userId"]
                    st.session_state.user_name = user["name"]
                    st.rerun()
                else:
                    st.error("Invalid credentials. Try: demo / demo")

        st.markdown(
            "<p style='font-size:.8rem;color:#8b949e;text-align:center'>"
            "Demo accounts: alice/alice123 · bob/bob456 · demo/demo</p>",
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar(data):
    with st.sidebar:
        st.markdown(f"""
        <div style='padding:.8rem 0'>
          <div style='font-size:1.5rem'>🎬 CineMatch</div>
          <div style='font-size:.8rem;color:#8b949e'>Hybrid Recommender</div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # User info
        st.markdown(f"""
        <div style='background:#21262d;border-radius:8px;padding:.7rem .9rem;margin-bottom:1rem'>
          <div style='font-size:.85rem;color:#e6edf3'>👤 {st.session_state.user_name}</div>
          <div style='font-size:.75rem;color:#8b949e'>@{st.session_state.username} · ID #{st.session_state.user_id}</div>
        </div>
        """, unsafe_allow_html=True)

        # Nav
        page = option_menu(
            menu_title=None,
            options=["🏠 Home", "🎯 Recommendations", "🔍 Explore", "📊 Analytics", "⚙️ Settings"],
            icons=["house","stars","search","bar-chart","gear"],
            default_index=0,
            styles={
                "container":       {"background-color": "#161b22", "padding": "0"},
                "icon":            {"color": "#8b949e", "font-size": "14px"},
                "nav-link":        {"font-size": "13px", "text-align": "left", "color": "#e6edf3", "padding": "8px 12px"},
                "nav-link-selected":{"background-color": "#2d333b", "color": "#f78166"},
            },
        )

        st.divider()

        # Stats
        stats = data["eda_stats"]
        st.markdown("**Dataset**")
        st.markdown(f"""
        <div style='font-size:.78rem;color:#8b949e;line-height:1.8'>
          🎬 {stats['n_movies']:,} movies<br>
          👥 {stats['n_users']:,} users<br>
          ⭐ {stats['n_ratings']:,} ratings<br>
          📉 {stats['sparsity_pct']}% sparse
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        if st.button("🚪 Sign out", use_container_width=True):
            for k in ["logged_in","username","user_id","user_name"]:
                st.session_state[k] = False if k=="logged_in" else ""
            st.rerun()

    return page.split(" ", 1)[-1]   # strip emoji prefix


# ──────────────────────────────────────────────────────────────────────────────
# Recommendation card renderer
# ──────────────────────────────────────────────────────────────────────────────

def render_rec_card(rec: dict, rank: int):
    tag_cls = f"tag-{rec['source']}"
    score_pct = int(rec["score"] * 100)
    stars = utils.star_rating(rec["avg_rating"])
    runtime = utils.format_runtime(rec.get("runtime_min", 0))

    genre_tags = "".join(
        f'<span class="tag">{g.strip()}</span>'
        for g in rec["genres"].split("·") if g.strip()
    )

    source_label = rec["source"].replace("_", " ").title()

    st.markdown(f"""
    <div class="rec-card">
      <div style="display:flex;justify-content:space-between;align-items:flex-start">
        <div style="flex:1">
          <p class="rec-title">{rank}. {rec['title']} <span style="color:#8b949e;font-size:.85rem">({rec.get('year','N/A')})</span></p>
          <p class="rec-meta">
            🎬 {rec.get('director','Unknown')} &nbsp;·&nbsp;
            {stars} ({rec['avg_rating']}) &nbsp;·&nbsp;
            🌍 {rec.get('language','EN')} &nbsp;·&nbsp;
            ⏱ {runtime}
          </p>
          <div class="rec-genres">{genre_tags}</div>
        </div>
        <div style="text-align:right;min-width:90px">
          <span class="tag {tag_cls}">{source_label}</span><br>
          <span style="font-size:1.1rem;font-weight:600;color:#f78166">{score_pct}%</span>
          <div class="score-bar-wrap" style="margin-top:4px">
            <div class="score-bar" style="width:{score_pct}%"></div>
          </div>
        </div>
      </div>
      {f'<div class="expl-box">💡 {rec["explanation"]}</div>' if rec.get("explanation") else ""}
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────────────

def page_home(data, model):
    stats = data["eda_stats"]
    st.markdown("## 👋 Welcome back, " + st.session_state.user_name)
    st.markdown("Your personalised AI movie recommendations, powered by hybrid collaborative + content-based filtering.")

    # KPI row
    kpis = [
        ("🎬", f"{stats['n_movies']:,}", "Movies"),
        ("👥", f"{stats['n_users']:,}", "Users"),
        ("⭐", f"{stats['avg_rating']}", "Avg Rating"),
        ("📉", f"{stats['sparsity_pct']}%", "Matrix Sparsity"),
    ]
    cols = st.columns(4)
    for col, (icon, val, lbl) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="metric-pill">
              <div style="font-size:1.4rem">{icon}</div>
              <div class="metric-val">{val}</div>
              <div class="metric-lbl">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Quick recs preview
    st.markdown("### 🎯 Quick Picks for You")
    uid = st.session_state.user_id
    with st.spinner("Generating recommendations …"):
        recs = model.recommend(uid, n=3)

    cols = st.columns(3)
    for col, rec in zip(cols, recs):
        with col:
            st.markdown(f"""
            <div class="rec-card">
              <p class="rec-title">{rec['title']}</p>
              <p class="rec-meta">{rec['year']} · {rec['avg_rating']}★</p>
              <div>{rec['genres']}</div>
              <div style="margin-top:.5rem">
                <span class="tag tag-{rec['source']}">{rec['source']}</span>
                <span style="color:#f78166;float:right;font-weight:600">{int(rec['score']*100)}%</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Rating distribution chart
    st.markdown("### 📊 Rating Distribution")
    rd = stats["rating_dist"]
    fig = px.bar(
        x=list(rd.keys()), y=list(rd.values()),
        labels={"x": "Rating", "y": "Count"},
        color_discrete_sequence=["#f78166"],
    )
    fig.update_layout(
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        font_color="#e6edf3", showlegend=False,
        margin=dict(l=0,r=0,t=10,b=0), height=260,
    )
    st.plotly_chart(fig, use_container_width=True)


def page_recommendations(data, model):
    st.markdown("## 🎯 Personalised Recommendations")

    movies_df = data["movies_df"]
    all_genres = sorted(set(
        g for genres in movies_df["genres"].str.split("|") for g in genres if g
    ))
    all_movies = sorted(movies_df["title"].tolist())

    # ── Control panel ────────────────────────────────────────────────────────
    with st.expander("⚙️ Recommendation Settings", expanded=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            selected_movies = st.multiselect(
                "Movies you've enjoyed (optional)",
                options=all_movies,
                default=[],
                placeholder="Select movies to seed recommendations …",
            )
        with c2:
            n_recs = st.slider("Number of recommendations", 5, 20, 10)
            alpha  = st.slider("CF weight (vs Content)", 0.0, 1.0, 0.6, 0.05,
                               help="0 = pure content-based, 1 = pure collaborative")
        with c3:
            genre_filter = st.multiselect("Filter by genre", all_genres)
            show_scores  = st.checkbox("Show score breakdown", value=True)

    # ── Generate ─────────────────────────────────────────────────────────────
    uid = st.session_state.user_id
    with st.spinner("Computing hybrid recommendations …"):
        t0 = time.perf_counter()

        if selected_movies:
            # Map titles → movie IDs
            liked_ids = movies_df[movies_df["title"].isin(selected_movies)]["movieId"].tolist()
            recs      = model.cb.recommend(liked_ids, n=n_recs * 2, exclude_ids=liked_ids)
            recs      = model._enrich(
                [{"movieId": r["movieId"], "score": r["score"],
                  "cf_score": 0.0, "cb_score": r["score"],
                  "source": "content", "similar_to": r.get("similar_to")}
                 for r in recs],
                user_id=uid,
            )
        else:
            recs = model.recommend(uid, n=n_recs * 2, alpha_override=alpha)

        elapsed = time.perf_counter() - t0

    # Genre filter
    if genre_filter:
        recs = [
            r for r in recs
            if any(g in r["genres"] for g in genre_filter)
        ]
    recs = recs[:n_recs]

    st.markdown(
        f"<p style='color:#8b949e;font-size:.82rem'>Generated {len(recs)} recommendations in {elapsed*1000:.0f}ms</p>",
        unsafe_allow_html=True,
    )

    # Source breakdown
    sources = pd.Series([r["source"] for r in recs]).value_counts()
    source_cols = st.columns(len(sources))
    colour_map  = {"hybrid": "#f78166", "collaborative": "#79c0ff",
                   "content": "#56d364", "cold_start": "#e3b341"}
    for col, (src, cnt) in zip(source_cols, sources.items()):
        with col:
            c = colour_map.get(src, "#8b949e")
            st.markdown(
                f"<div style='background:#161b22;border:1px solid {c};border-radius:8px;"
                f"padding:.4rem .8rem;text-align:center'>"
                f"<span style='color:{c};font-weight:600'>{cnt}</span>"
                f"<span style='color:#8b949e;font-size:.78rem'> {src}</span></div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Render cards ──────────────────────────────────────────────────────────
    if not recs:
        st.info("No recommendations found for the selected filters.")
        return

    for rank, rec in enumerate(recs, 1):
        render_rec_card(rec, rank)

        if show_scores and (rec.get("cf_score", 0) or rec.get("cb_score", 0)):
            with st.expander("Score breakdown", expanded=False):
                cf_s = rec.get("cf_score", 0)
                cb_s = rec.get("cb_score", 0)
                fig  = go.Figure(go.Bar(
                    x=["Collaborative", "Content-Based", "Hybrid"],
                    y=[cf_s, cb_s, rec["score"]],
                    marker_color=["#79c0ff", "#56d364", "#f78166"],
                    text=[f"{v:.3f}" for v in [cf_s, cb_s, rec["score"]]],
                    textposition="outside",
                ))
                fig.update_layout(
                    height=180, margin=dict(l=0,r=0,t=10,b=0),
                    plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                    font_color="#e6edf3", showlegend=False,
                    yaxis=dict(range=[0, 1.1]),
                )
                st.plotly_chart(fig, use_container_width=True)


def page_explore(data, model):
    st.markdown("## 🔍 Explore Movies")

    movies_df = data["movies_df"]
    all_genres = sorted(set(
        g for genres in movies_df["genres"].str.split("|") for g in genres if g
    ))

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        query = st.text_input("Search by title or director", placeholder="e.g. Nolan …")
    with c2:
        genre_pick = st.selectbox("Genre", ["All"] + all_genres)
    with c3:
        sort_by = st.selectbox("Sort by", ["avg_rating", "popularity", "year"])

    filtered = movies_df.copy()
    if query:
        filtered = filtered[
            filtered["title"].str.contains(query, case=False, na=False) |
            filtered["director"].str.contains(query, case=False, na=False)
        ]
    if genre_pick != "All":
        filtered = filtered[filtered["genres"].str.contains(genre_pick, na=False)]
    filtered = filtered.sort_values(sort_by, ascending=False).head(50)

    st.markdown(f"<p style='color:#8b949e;font-size:.82rem'>{len(filtered)} results</p>", unsafe_allow_html=True)

    for _, row in filtered.head(20).iterrows():
        stars   = utils.star_rating(row["avg_rating"])
        runtime = utils.format_runtime(row.get("runtime_min", 0))
        genre_tags = "".join(
            f'<span class="tag">{g.strip()}</span>'
            for g in str(row["genres"]).split("|") if g.strip()
        )
        st.markdown(f"""
        <div class="rec-card">
          <div style="display:flex;justify-content:space-between">
            <div>
              <p class="rec-title">{row['title']} <span style="color:#8b949e;font-size:.85rem">({int(row['year']) if pd.notna(row['year']) else 'N/A'})</span></p>
              <p class="rec-meta">🎬 {row.get('director','?')} &nbsp;·&nbsp; {stars} &nbsp;·&nbsp; ⏱ {runtime} &nbsp;·&nbsp; 🌍 {row.get('language','?')}</p>
              <div>{genre_tags}</div>
            </div>
            <div style="text-align:right">
              <div style="font-size:.85rem;color:#f78166">★ {row['avg_rating']:.1f}</div>
              <div style="font-size:.75rem;color:#8b949e">pop: {row['popularity']:.0f}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(f"Similar to this →", key=f"sim_{row['movieId']}"):
            sims = model.cb.get_similar_movies(int(row["movieId"]), n=5)
            if sims:
                for s in sims:
                    sm = movies_df[movies_df["movieId"] == s["movieId"]]
                    if not sm.empty:
                        st.write(f"  • {sm.iloc[0]['title']}  ({s['similarity']:.3f})")


def page_analytics(data, model):
    st.markdown("## 📊 System Analytics")

    stats     = data["eda_stats"]
    movies_df = data["movies_df"]
    ratings_df= data["ratings_df"]

    # ── Model evaluation ──────────────────────────────────────────────────────
    st.markdown("### 🏆 Model Performance")
    with st.spinner("Running evaluation (sample of 50 users) …"):
        from utils import evaluate_model
        results = evaluate_model(model, data["test_df"], k=10, n_users=50)

    metric_cols = st.columns(4)
    metric_data = [
        ("Precision@10",  results.get("precision@10", 0),  "Of recommended items, how many were relevant"),
        ("Recall@10",     results.get("recall@10",    0),  "Of all relevant items, how many were found"),
        ("NDCG@10",       results.get("ndcg@10",      0),  "Ranking quality (higher = better ordering)"),
        ("F1@10",         results.get("f1@10",        0),  "Harmonic mean of precision and recall"),
    ]
    for col, (lbl, val, tip) in zip(metric_cols, metric_data):
        with col:
            st.metric(lbl, f"{val:.4f}", help=tip)

    st.caption(f"Evaluated on {results.get('n_evaluated', 0)} users  ·  Relevance threshold: ★ ≥ 3.5")

    st.markdown("---")

    # ── Genre distribution ────────────────────────────────────────────────────
    st.markdown("### 🎭 Genre Distribution")
    genre_counts = stats["top_genres"]
    fig = px.bar(
        x=list(genre_counts.values()), y=list(genre_counts.keys()),
        orientation="h", color_discrete_sequence=["#79c0ff"],
        labels={"x": "Count", "y": "Genre"},
    )
    fig.update_layout(
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        font_color="#e6edf3", height=350,
        margin=dict(l=0,r=0,t=10,b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Rating heatmap (decade × genre) ───────────────────────────────────────
    st.markdown("### 🌡️ Average Rating by Decade & Language")
    movies_df2 = movies_df.copy()
    movies_df2["decade"] = (movies_df2["year"] // 10 * 10).astype(str) + "s"
    heat = movies_df2.groupby(["decade","language"])["avg_rating"].mean().unstack(fill_value=0).round(2)
    fig2 = px.imshow(
        heat, color_continuous_scale="RdYlGn",
        labels=dict(color="Avg ★"), aspect="auto",
    )
    fig2.update_layout(
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        font_color="#e6edf3", height=300, margin=dict(l=0,r=0,t=10,b=0),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── Ratings per user histogram ─────────────────────────────────────────────
    st.markdown("### 👥 Ratings per User")
    rpu = ratings_df.groupby("userId").size()
    fig3 = px.histogram(
        rpu, nbins=40, color_discrete_sequence=["#56d364"],
        labels={"value": "Ratings", "count": "Users"},
    )
    fig3.update_layout(
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        font_color="#e6edf3", height=260, margin=dict(l=0,r=0,t=10,b=0), showlegend=False,
    )
    st.plotly_chart(fig3, use_container_width=True)


def page_settings(data, model):
    st.markdown("## ⚙️ Settings")

    st.markdown("### 🧠 Model Configuration")
    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider(
            "Hybrid weight (α) — CF vs Content",
            0.0, 1.0, 0.6, 0.05,
            help="0 = pure content-based | 1 = pure collaborative"
        )
        n_neighbors = st.slider("CF neighbours", 5, 100, 30)
    with col2:
        cf_mode = st.radio("Collaborative mode", ["item", "user"])
        min_cf  = st.slider("Min ratings for CF path", 3, 20, 5)

    if st.button("🔄 Retrain with new settings", type="primary"):
        with st.spinner("Retraining …"):
            new_model = HybridRecommender(
                alpha=alpha, min_cf_ratings=min_cf,
                n_neighbors=n_neighbors, cf_mode=cf_mode,
            )
            new_model.fit(
                data["ui_matrix"], data["movies_df"],
                data["feature_matrix"], data["train_df"],
            )
            save_model(new_model)
            st.cache_resource.clear()
        st.success("Model retrained and saved! Refresh to apply.")

    st.markdown("---")
    st.markdown("### ℹ️ System Info")
    st.json({
        "model_path":      str(MODEL_PATH),
        "model_exists":    MODEL_PATH.exists(),
        "model_size_mb":   round(os.path.getsize(MODEL_PATH) / 1e6, 2) if MODEL_PATH.exists() else 0,
        "dataset_ratings": data["eda_stats"]["n_ratings"],
        "dataset_movies":  data["eda_stats"]["n_movies"],
        "dataset_users":   data["eda_stats"]["n_users"],
    })

    st.markdown("---")
    st.markdown("### 🗑️ Clear Cache")
    if st.button("Clear model cache"):
        st.cache_resource.clear()
        st.info("Cache cleared. Reload the page to reinitialise.")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    init_session()

    if not st.session_state.logged_in:
        show_login()
        return

    # Load data + model
    with st.spinner("🚀 Loading model and datasets …"):
        data, model = load_pipeline()

    page = render_sidebar(data)

    if   page == "Home":            page_home(data, model)
    elif page == "Recommendations": page_recommendations(data, model)
    elif page == "Explore":         page_explore(data, model)
    elif page == "Analytics":       page_analytics(data, model)
    elif page == "Settings":        page_settings(data, model)


if __name__ == "__main__":
    main()
