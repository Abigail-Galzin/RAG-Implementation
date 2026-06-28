"""
WorldCup Oracle — Streamlit Web Interface.
Provides an interactive UI for match prediction, ELO rankings,
and tournament simulation with real-time visualization.
"""
import streamlit as st
import json
import sys
import os
import time
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

st.set_page_config(
    page_title="WorldCup Oracle 2026",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
  
  .oracle-header {
    background: linear-gradient(135deg, #0a0a1a 0%, #1a1a3e 50%, #0d2847 100%);
    border-radius: 16px;
    padding: 2rem;
    margin-bottom: 2rem;
    border: 1px solid rgba(255,215,0,0.3);
    text-align: center;
  }
  .oracle-header h1 { color: #FFD700; font-size: 2.5rem; margin: 0; letter-spacing: -1px; }
  .oracle-header p { color: #aab4be; margin: 0.5rem 0 0; font-size: 1rem; }
  
  .prob-card {
    background: linear-gradient(135deg, #0d1b2a, #1a2f4e);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
  }
  .prob-card .team-name { color: #e8ecf0; font-size: 1.1rem; font-weight: 600; }
  .prob-card .prob-pct { color: #FFD700; font-size: 2.8rem; font-weight: 700; font-family: 'JetBrains Mono'; }
  .prob-card .label { color: #6c7a8a; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; }
  
  .draw-card {
    background: linear-gradient(135deg, #1a1a2e, #2d2d4e);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
  }
  .draw-card .prob-pct { color: #c0c0c0; font-size: 2.2rem; font-weight: 700; font-family: 'JetBrains Mono'; }
  
  .factor-chip {
    display: inline-block;
    background: rgba(255,215,0,0.12);
    border: 1px solid rgba(255,215,0,0.3);
    color: #FFD700;
    border-radius: 20px;
    padding: 4px 12px;
    margin: 4px;
    font-size: 0.85rem;
  }
  
  .confidence-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .conf-high { background: #0d4f2c; color: #22c55e; border: 1px solid #22c55e; }
  .conf-medium { background: #4a3000; color: #f59e0b; border: 1px solid #f59e0b; }
  .conf-low { background: #4a0d0d; color: #ef4444; border: 1px solid #ef4444; }
  
  .metric-box {
    background: #0d1421;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
  }
  .metric-box .metric-val { color: #e8ecf0; font-size: 1.4rem; font-weight: 700; font-family: 'JetBrains Mono'; }
  .metric-box .metric-lbl { color: #5a6a7a; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.5px; }
</style>
""", unsafe_allow_html=True)


# ── Initialize Oracle ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_oracle():
    from agents.oracle_agent import WorldCupOracle
    oracle = WorldCupOracle()
    return oracle


def load_oracle_with_progress():
    if "oracle_ready" not in st.session_state:
        with st.spinner("🔧 Initializing WorldCup Oracle..."):
            messages = []
            progress_bar = st.progress(0)
            status = st.empty()
            steps = [
                "Loading ELO engine...", "Loading Form analyzer...",
                "Loading H2H analyzer...", "Training ML predictor...",
                "Initializing vector store...", "Ingesting match history...",
                "Ingesting news context...", "Ingesting team profiles...",
                "Initializing Monte Carlo simulator...", "✅ Oracle fully initialized"
            ]
            step_count = [0]

            def progress_cb(msg):
                step_count[0] += 1
                pct = min(step_count[0] / len(steps), 1.0)
                progress_bar.progress(pct)
                status.text(f"⚙ {msg}")
                messages.append(msg)

            oracle = get_oracle()
            oracle.initialize(progress_callback=progress_cb)
            progress_bar.progress(1.0)
            status.text("✅ Ready!")
            time.sleep(0.5)
            progress_bar.empty()
            status.empty()
            st.session_state["oracle_ready"] = True
            return oracle
    else:
        return get_oracle()


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="oracle-header">
  <h1>🏆 WorldCup Oracle 2026</h1>
  <p>Hybrid ML + RAG prediction system · ELO · Form · H2H · Monte Carlo · AI Fusion</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔮 Oracle Mode")
    mode = st.radio("Select Mode", [
        "⚽ Match Prediction",
        "📊 ELO Rankings",
        "🎲 Tournament Simulation",
    ], index=0)

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    mc_sims = st.slider("Monte Carlo simulations", 1000, 10000, 5000, step=1000)
    show_components = st.checkbox("Show component breakdown", value=True)
    show_rag = st.checkbox("Show RAG context", value=False)

    st.markdown("---")
    st.markdown("""
    <div style='color: #5a6a7a; font-size: 0.75rem;'>
    <b>Architecture:</b><br>
    • ELO Rating Engine<br>
    • Form Analyzer (weighted)<br>
    • H2H Historical DB<br>
    • XGBoost ML Predictor<br>
    • Monte Carlo Simulator<br>
    • ChromaDB Vector Store<br>
    • Claude AI Fusion Layer
    </div>
    """, unsafe_allow_html=True)

# ── Main Content ───────────────────────────────────────────────────────────────
oracle = load_oracle_with_progress()

# ── MATCH PREDICTION MODE ──────────────────────────────────────────────────────
if "Match Prediction" in mode:
    st.markdown("## ⚽ Match Prediction")

    col1, col2, col3 = st.columns([2, 0.5, 2])
    with col1:
        team_a = st.selectbox("Team A", options=sorted([
            "Brazil", "Argentina", "France", "Germany", "Spain", "England",
            "Portugal", "Netherlands", "Belgium", "Italy", "Croatia", "Uruguay",
            "Colombia", "Denmark", "Switzerland", "Senegal", "Morocco", "Japan",
            "USA", "Mexico", "South Korea", "Poland", "Canada", "Australia",
            "Ecuador", "Nigeria", "Serbia", "Turkey", "Austria"
        ]), index=1)
    with col2:
        st.markdown("<br><br><div style='text-align:center;font-size:1.5rem;color:#FFD700'>VS</div>", unsafe_allow_html=True)
    with col3:
        team_b = st.selectbox("Team B", options=sorted([
            "Brazil", "Argentina", "France", "Germany", "Spain", "England",
            "Portugal", "Netherlands", "Belgium", "Italy", "Croatia", "Uruguay",
            "Colombia", "Denmark", "Switzerland", "Senegal", "Morocco", "Japan",
            "USA", "Mexico", "South Korea", "Poland", "Canada", "Australia",
            "Ecuador", "Nigeria", "Serbia", "Turkey", "Austria"
        ]), index=3)

    extra_context = st.text_area(
        "Additional context (optional)",
        placeholder="e.g., 'Messi is doubtful, this is a knockout stage match at a neutral venue'",
        height=80
    )

    if st.button("🔮 Generate Prediction", type="primary", use_container_width=True):
        if team_a == team_b:
            st.error("Please select two different teams.")
        else:
            query = f"Predict {team_a} vs {team_b} in World Cup 2026"
            if extra_context:
                query += f". Context: {extra_context}"

            with st.spinner(f"Analyzing {team_a} vs {team_b}..."):
                result = oracle.predict(query)

            if "error" in result:
                st.error(f"❌ {result['error']}")
            else:
                # ── Probability Display ──
                st.markdown("### 📊 Prediction")
                pc1, pc2, pc3 = st.columns(3)

                p_a = result.get("p_win_a", 0)
                p_d = result.get("p_draw", 0)
                p_b = result.get("p_win_b", 0)

                with pc1:
                    st.markdown(f"""
                    <div class="prob-card">
                      <div class="label">Win</div>
                      <div class="team-name">{team_a}</div>
                      <div class="prob-pct">{p_a:.0%}</div>
                    </div>""", unsafe_allow_html=True)
                with pc2:
                    st.markdown(f"""
                    <div class="draw-card">
                      <div class="label" style="color:#888">Draw</div>
                      <div class="prob-pct">{p_d:.0%}</div>
                    </div>""", unsafe_allow_html=True)
                with pc3:
                    st.markdown(f"""
                    <div class="prob-card">
                      <div class="label">Win</div>
                      <div class="team-name">{team_b}</div>
                      <div class="prob-pct">{p_b:.0%}</div>
                    </div>""", unsafe_allow_html=True)

                # ── Confidence & Outcome ──
                st.markdown("<br>", unsafe_allow_html=True)
                conf = result.get("confidence", "medium")
                conf_class = f"conf-{conf}"
                outcome = result.get("predicted_outcome", "N/A")

                mc1, mc2 = st.columns(2)
                with mc1:
                    st.markdown(f"**Predicted Outcome:** {outcome}")
                    st.markdown(f'<span class="confidence-badge {conf_class}">Confidence: {conf}</span>', unsafe_allow_html=True)
                with mc2:
                    bet = result.get("recommended_bet", "")
                    if bet:
                        st.info(f"💡 **Recommendation:** {bet}")

                # ── Key Factors ──
                factors = result.get("key_factors", [])
                if factors:
                    st.markdown("**🔑 Key Factors:**")
                    chips = " ".join(f'<span class="factor-chip">{f}</span>' for f in factors)
                    st.markdown(chips, unsafe_allow_html=True)

                # ── Soft Factor Adjustment ──
                adj = result.get("soft_factor_adjustment", "")
                if adj:
                    st.markdown(f"**🔄 Context Adjustment:** _{adj}_")

                # ── Component Breakdown ──
                if show_components and "_components" in result:
                    st.markdown("---")
                    st.markdown("### 🔬 Component Breakdown")
                    comps = result["_components"]

                    tab1, tab2, tab3, tab4 = st.tabs(["ELO", "Form", "H2H", "Monte Carlo"])
                    with tab1:
                        elo = comps.get("elo", {})
                        ec1, ec2 = st.columns(2)
                        ec1.metric(f"{team_a} ELO", f"{elo.get('elo_a', 'N/A'):.0f}")
                        ec2.metric(f"{team_b} ELO", f"{elo.get('elo_b', 'N/A'):.0f}")
                        st.caption(f"ELO advantage: {elo.get('elo_advantage', 0):+.0f} points")

                    with tab2:
                        form = comps.get("form", {})
                        fa = form.get("team_a", {})
                        fb = form.get("team_b", {})
                        fc1, fc2 = st.columns(2)
                        fc1.metric(f"{team_a} Form", f"{fa.get('form_score', 0):.0f}/100",
                                   delta=fa.get("form_string", ""))
                        fc2.metric(f"{team_b} Form", f"{fb.get('form_score', 0):.0f}/100",
                                   delta=fb.get("form_string", ""))

                    with tab3:
                        h2h = comps.get("h2h", {})
                        if h2h.get("total_matches", 0) > 0:
                            hc1, hc2, hc3 = st.columns(3)
                            hc1.metric(f"{team_a} Wins", h2h.get("wins_a", 0))
                            hc2.metric("Draws", h2h.get("draws", 0))
                            hc3.metric(f"{team_b} Wins", h2h.get("wins_b", 0))
                            st.caption(f"Dominant team: **{h2h.get('dominant_team', 'Balanced')}**")
                        else:
                            st.info("No H2H records found.")

                    with tab4:
                        mc = comps.get("monte_carlo", {})
                        mcc1, mcc2, mcc3 = st.columns(3)
                        mcc1.metric(f"{team_a} Win", f"{mc.get('p_win_a', 0):.1%}")
                        mcc2.metric("Draw", f"{mc.get('p_draw', 0):.1%}")
                        mcc3.metric(f"{team_b} Win", f"{mc.get('p_win_b', 0):.1%}")
                        st.caption(f"Based on {mc.get('simulations', 0):,} Monte Carlo simulations")

                # ── RAG Context ──
                if show_rag:
                    st.markdown("---")
                    st.markdown("### 📚 RAG Context Retrieved")
                    st.caption(f"Retrieval hits: {result.get('retrieval_hits', 0)}")
                    st.json(result.get("_components", {}))


# ── ELO RANKINGS MODE ─────────────────────────────────────────────────────────
elif "ELO Rankings" in mode:
    st.markdown("## 📊 ELO Power Rankings")
    st.caption("Derived from replay of full match history using dynamic ELO algorithm")

    top_n = st.slider("Show top N teams", 10, 48, 20)
    rankings = oracle.get_elo_rankings(top_n)

    for i, (team, elo) in enumerate(rankings, 1):
        bar_pct = (elo - 1400) / (2200 - 1400)
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"#{i}"
        cols = st.columns([0.5, 2.5, 4, 1])
        cols[0].markdown(f"**{medal}**")
        cols[1].markdown(f"**{team}**")
        cols[2].progress(min(bar_pct, 1.0))
        cols[3].markdown(f"`{elo:.0f}`")


# ── TOURNAMENT SIMULATION MODE ────────────────────────────────────────────────
elif "Tournament Simulation" in mode:
    st.markdown("## 🎲 2026 World Cup Simulation")

    if st.button(f"▶ Run {mc_sims:,} Simulations", type="primary"):
        with st.spinner(f"Running {mc_sims:,} Monte Carlo simulations..."):
            from tools.monte_carlo import MonteCarloSimulator
            from tools.elo import EloEngine
            elo = EloEngine(os.path.join("src", "data", "match_history.csv"))
            elo.compute_all()
            sim = MonteCarloSimulator(elo.ratings, n_simulations=mc_sims)
            results = sim.run()

        st.markdown("### 🏆 Championship Probabilities")
        st.caption(f"Based on {mc_sims:,} full tournament simulations")

        # Top 16
        top16 = list(results.items())[:16]
        for team, probs in top16:
            p_champ = probs.get("champion", 0)
            p_final = probs.get("final", 0)
            p_sf = probs.get("semifinal", 0)
            cols = st.columns([2, 2, 1, 1, 1])
            cols[0].markdown(f"**{team}**")
            cols[1].progress(min(p_champ * 10, 1.0))
            cols[2].markdown(f"🏆 `{p_champ:.1%}`")
            cols[3].markdown(f"Final `{p_final:.1%}`")
            cols[4].markdown(f"SF `{p_sf:.1%}`")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#3a4a5a;font-size:0.75rem;'>
WorldCup Oracle 2026 · Hybrid ML + RAG Architecture · 
ELO · XGBoost · ChromaDB · Monte Carlo · Claude AI
</div>
""", unsafe_allow_html=True)
