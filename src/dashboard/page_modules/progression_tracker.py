"""Student Progression Tracker page."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

PITCH    = "#34D87E"
BALL     = "#F0614A"
SKY      = "#5EADF5"
GOLD     = "#F5C842"
FG_MUTED = "#7A90B4"
BORDER   = "#2B3A55"
FG       = "#DDE8F8"

SHOT_CLASSES     = ["cover_drive","defensive","flick","hook","late_cut","lofted","pull","square_cut","straight_drive","sweep"]
DELIVERY_CLASSES = ["outswing","inswing","off_spin","leg_spin","yorker","bouncer","slower_ball","seam_straight"]
ALL_SKILLS       = SHOT_CLASSES + DELIVERY_CLASSES


def _get_tracker():
    try:
        from src.progression.session_tracker import SessionTracker
        return SessionTracker()
    except Exception:
        return None


def _demo_sessions(student_name: str) -> list:
    import random; rng = random.Random(hash(student_name) % 1000)
    sessions = []
    for si in range(10):
        for skill in ["cover_drive", "defensive", "outswing", "yorker"]:
            base = 38 + si * 5 + rng.gauss(0, 4)
            sessions.append({
                "date":          f"2025-0{(si % 9)+1}-01",
                "skill":         skill,
                "overall_score": float(np.clip(base, 0, 100)),
                "phase_scores":  {
                    "Setup/Guard":     float(np.clip(base-4, 0, 100)),
                    "Backlift/Load":   float(np.clip(base+2, 0, 100)),
                    "Contact/Release": float(np.clip(base-2, 0, 100)),
                    "Follow-Through":  float(np.clip(base+3, 0, 100)),
                },
                "notes": "",
            })
    return sessions


def render(match_id: str = "", config: dict = {}):
    try:
        from src.dashboard.theme import inject_theme
        inject_theme()
    except Exception:
        pass

    st.markdown("""
    <h1 style="font-family:'Rajdhani',sans-serif;font-size:32px;font-weight:700">
      📈 Student Progression Tracker
    </h1>
    <p style="color:var(--fg-muted,#7A90B4);margin-top:-8px">
      Track skill mastery over coaching sessions. Predicts match readiness and
      time to competitive level using CatBoost + Random Forest stacking.
    </p>
    """, unsafe_allow_html=True)

    tracker = _get_tracker()
    if tracker:
        student_list = tracker.get_student_list() or ["Demo Student"]
    else:
        student_list = ["Demo Student", "Arjun Sharma", "Priya Patel"]

    col_sel, col_info = st.columns([1, 2])
    with col_sel:
        student_name = st.selectbox("Select Student", student_list)
        if tracker:
            sessions = tracker.get_sessions(student_name)
        else:
            sessions = _demo_sessions(student_name)
        st.caption(f"Loaded {len(sessions)} sessions")

    with col_info:
        mastered = len(set(s["skill"] for s in sessions if s["overall_score"] >= 80))
        attempted = len(set(s["skill"] for s in sessions))
        ca, cb, cc = st.columns(3)
        ca.metric("Sessions",          len(sessions))
        cb.metric("Skills Attempted",  attempted)
        cc.metric("Skills Mastered",   mastered)

    # Readiness prediction
    st.markdown("---")
    try:
        from src.progression.readiness_predictor import ReadinessPredictor
        result = ReadinessPredictor().predict(sessions)
    except Exception as e:
        result = {"status": "insufficient_data", "sessions_needed": 3}

    if result["status"] == "insufficient_data":
        st.info(f"Need {result.get('sessions_needed', 3)} more sessions before readiness prediction is available.")
    else:
        score = result["match_readiness_score"]
        weeks = result["weeks_to_competitive"]
        band  = result["readiness_band"]
        sc    = PITCH if score >= 75 else GOLD if score >= 50 else BALL

        st.markdown(f"""
        <div style="background:var(--surface,#141928);border:1px solid var(--border,#2B3A55);
                    border-radius:12px;padding:24px;display:flex;gap:32px;align-items:center;flex-wrap:wrap">
          <div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:72px;font-weight:700;
                        color:{sc};line-height:1">{score:.0f}<span style="font-size:32px">%</span></div>
            <div style="color:var(--fg-muted,#7A90B4);font-size:14px">Match Readiness</div>
          </div>
          <div style="border-left:1px solid var(--border,#2B3A55);padding-left:32px">
            <div style="font-family:'Rajdhani',sans-serif;font-size:28px;font-weight:700;color:{FG}">
              {'Ready Now!' if score >= 85 else f'~{weeks:.0f} weeks'}
            </div>
            <div style="color:{FG_MUTED};font-size:13px">to competitive level</div>
            <div style="margin-top:8px">
              <span style="background:rgba(52,216,126,0.15);color:#34D87E;
                           padding:3px 10px;border-radius:4px;font-size:12px;font-weight:600">{band}</span>
            </div>
          </div>
          <div style="flex:1;min-width:200px">
            <div style="font-size:13px;color:{FG_MUTED};margin-bottom:8px">Skills Progress</div>
            <div style="font-size:12px;color:#34D87E;margin-bottom:4px">✅ Mastered: {', '.join(result.get('mastered_skills', [])) or '—'}</div>
            <div style="font-size:12px;color:#F0614A">🎯 Blocking: {', '.join(result.get('blocking_skills', [])) or 'None'}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Skill mastery heatmap
    st.markdown("### 🔥 Skill Similarity Heatmap")
    from collections import defaultdict
    skill_by_session: dict[str, list] = defaultdict(list)
    for s in sorted(sessions, key=lambda x: x.get("date", "")):
        skill_by_session[s["skill"]].append(s["overall_score"])

    max_sessions = max((len(v) for v in skill_by_session.values()), default=1)
    skills_present = [sk for sk in ALL_SKILLS if sk in skill_by_session]
    mat = np.full((len(skills_present), max_sessions), np.nan)
    for i, sk in enumerate(skills_present):
        vals = skill_by_session[sk]
        mat[i, :len(vals)] = vals

    fig_h = go.Figure(go.Heatmap(
        z=mat,
        x=[f"S{i+1}" for i in range(max_sessions)],
        y=skills_present,
        colorscale=[[0, BALL], [0.3, GOLD], [0.55, GOLD], [0.8, PITCH], [1.0, PITCH]],
        zmin=0, zmax=100,
        text=np.where(np.isnan(mat), "", mat.astype(int).astype(str)),
        texttemplate="%{text}", textfont=dict(size=9),
    ))
    fig_h.update_layout(title="Skill Scores Across Sessions", paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", height=max(320, len(skills_present)*22),
                         xaxis=dict(gridcolor=BORDER), yaxis=dict(gridcolor=BORDER, tickfont=dict(size=10)),
                         margin=dict(t=40, b=20))
    st.plotly_chart(fig_h, width='stretch')

    # Learning velocity
    st.markdown("### 🚀 Learning Velocity")
    velocities = []
    for sk in skills_present:
        scores = skill_by_session[sk]
        if len(scores) >= 2:
            slope = float(np.polyfit(range(len(scores)), scores, 1)[0])
        else:
            slope = 0.0
        velocities.append({"skill": sk, "score_slope": slope})
    if velocities:
        df_v = pd.DataFrame(velocities).sort_values("score_slope", ascending=True)
        fig_v = px.bar(df_v, x="score_slope", y="skill", orientation="h",
                       color="score_slope", color_continuous_scale=[[0, BALL], [0.5, GOLD], [1.0, PITCH]],
                       title="Score Improvement per Session")
        fig_v.add_vline(x=0, line_color=BORDER)
        fig_v.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=max(280, len(skills_present)*20))
        st.plotly_chart(fig_v, width='stretch')
    else:
        st.info("No skill data available yet — log some sessions below.")

    # Trajectory projection
    st.markdown("### 📉 Trajectory Projection")
    try:
        from src.progression.trajectory_engine import TrajectoryEngine
        traj = TrajectoryEngine().project(sessions)
        session_means = traj["session_means"]
        projected     = traj["projected"]
        proj_x        = traj["sessions_projected"]
    except Exception:
        session_means = [np.mean([s["overall_score"] for s in sessions if True]) for _ in range(min(len(sessions)//4, 10))]
        projected = []; proj_x = []

    if session_means:
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(y=session_means, mode="lines+markers", name="Actual",
                                    line=dict(color=PITCH, width=2), marker=dict(size=6)))
        if projected:
            fig_t.add_trace(go.Scatter(x=proj_x, y=projected, mode="lines", name="Projected",
                                        line=dict(color=SKY, width=2, dash="dash")))
        fig_t.add_hline(y=80, line_dash="dot", line_color=PITCH, annotation_text="Match Ready (80%)")
        fig_t.add_hline(y=60, line_dash="dot", line_color=GOLD,  annotation_text="Good (60%)")
        fig_t.update_layout(xaxis_title="Session", yaxis_title="Mean Score %",
                             yaxis=dict(range=[0, 105]),
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             legend=dict(font=dict(color=FG_MUTED)), height=280)
        st.plotly_chart(fig_t, width='stretch')

    # Session logger
    st.markdown("### ➕ Log New Session")
    with st.form("log_session_form"):
        c1, c2, c3 = st.columns(3)
        with c1: skill = st.selectbox("Skill", ALL_SKILLS)
        with c2: score = st.number_input("Score (0–100)", 0.0, 100.0, 65.0)
        with c3: date  = st.date_input("Date")
        p1 = st.slider("Setup/Guard",      0, 100, 60)
        p2 = st.slider("Backlift/Load",    0, 100, 65)
        p3 = st.slider("Contact/Release",  0, 100, 62)
        p4 = st.slider("Follow-Through",   0, 100, 68)
        notes_in = st.text_input("Notes")
        submitted = st.form_submit_button("Save Session", type="primary")
        if submitted:
            if tracker:
                tracker.log_session(
                    student_name=student_name, skill=skill, overall_score=float(score),
                    phase_scores={"Setup/Guard": p1, "Backlift/Load": p2,
                                  "Contact/Release": p3, "Follow-Through": p4},
                    date=str(date), notes=notes_in,
                )
                st.success(f"Session logged — {skill} — {score:.0f}%")
                st.rerun()
            else:
                st.info("SessionTracker not available — install SQLite dependencies.")
