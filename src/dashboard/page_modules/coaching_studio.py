"""Coaching Studio page — real pipeline: VideoIngestor → Pose → Align → Score → Recommend."""
from __future__ import annotations
import pathlib
import numpy as np
import streamlit as st

_PHASES         = ["Setup/Guard", "Backlift", "Downswing + Contact", "Follow-Through"]
_BOWLING_PHASES = ["Run-Up", "Load/Coil", "Release", "Follow-Through"]

_PRO_POSES_DIR = pathlib.Path("data/pro_poses/bowling")

PITCH    = "#34D87E"
BALL     = "#F0614A"
SKY      = "#5EADF5"
GOLD     = "#F5C842"
FG_MUTED = "#7A90B4"
BORDER   = "#2B3A55"


# ── Page entry point ──────────────────────────────────────────────────────────

def render(match_id: str = "", config: dict = {}):
    try:
        from src.dashboard.theme import inject_theme
        inject_theme()
    except Exception:
        pass

    st.markdown("""
    <h1 style="font-family:'Rajdhani',sans-serif;font-size:32px;font-weight:700">
      🏏 Coaching Studio
    </h1>
    <p style="color:var(--fg-muted,#7A90B4);margin-top:-8px">
      Upload video(s) — AI extracts pose, aligns sequences, scores every phase,
      tells you exactly what to adopt, what to skip.
    </p>
    """, unsafe_allow_html=True)

    # ── Student upload first so we can auto-detect action type ──────────────
    st.markdown("#### Upload Videos")
    upload_col, detect_col = st.columns([3, 2])
    with upload_col:
        stu_file_early = st.file_uploader(
            "Student video (upload first for auto-detect)",
            type=["mp4", "mov", "avi", "mkv"],
            key="stu_upload",
        )
    with detect_col:
        if stu_file_early:
            detect_clicked = st.button("🔍 Auto-detect Action", key="auto_detect_btn")
            if detect_clicked or st.session_state.get("_auto_detect_done"):
                if detect_clicked:
                    detection = _auto_detect_action(stu_file_early)
                    st.session_state["_auto_detect"] = detection
                    st.session_state["_auto_detect_done"] = True
                detection = st.session_state.get("_auto_detect", {})
                if detection:
                    role = detection.get("role", "batting").lower()
                    shot = detection.get("shot", "")
                    conf = detection.get("role_conf", 0)
                    color = PITCH if conf >= 0.6 else GOLD
                    st.markdown(
                        f'<div style="background:#141928;border:1px solid {color};'
                        f'border-radius:8px;padding:10px;margin-top:4px">'
                        f'<b style="color:{color}">Detected: {role.title()}</b>'
                        f'<span style="color:{FG_MUTED};font-size:12px"> ({conf:.0%})</span><br>'
                        f'<span style="color:{FG_MUTED};font-size:12px">Shot: {shot}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    # Set action_type default from detection
                    st.session_state["_detected_action_type"] = role if role in ("batting", "bowling") else "batting"

    detected_default = st.session_state.get("_detected_action_type", "batting")
    default_idx = ["batting", "bowling"].index(detected_default) if detected_default in ["batting", "bowling"] else 0

    action_type = st.radio(
        "Action type",
        ["batting", "bowling"],
        index=default_idx,
        format_func=lambda x: "Batting 🏏" if x == "batting" else "Bowling 🎯",
        horizontal=True,
        key="action_type_radio",
    )

    st.markdown("---")
    col_pro, col_stu = st.columns(2)

    # ── Pro input ─────────────────────────────────────────────────────────────
    with col_pro:
        st.subheader("🟢 Pro Reference")
        pro_name = st.text_input("Pro player name", value="Virat Kohli", key="pro_name_input")

        if action_type == "bowling":
            npy_files = sorted(_PRO_POSES_DIR.glob("*.npy")) if _PRO_POSES_DIR.exists() else []
            if npy_files:
                chosen_npy = st.selectbox(
                    "Pro Bowler Reference",
                    options=[f.stem for f in npy_files],
                    key="pro_npy_sel",
                )
                st.caption(f"Pre-extracted pose: `{chosen_npy}.npy`")
                pro_file = None
                pro_npy_path = _PRO_POSES_DIR / f"{chosen_npy}.npy"
            else:
                st.info("No pre-built references found — upload a pro video instead.")
                pro_file = st.file_uploader(
                    "Pro bowling video", type=["mp4", "mov", "avi", "mkv"], key="pro_upload"
                )
                pro_npy_path = None
                if pro_file:
                    st.video(pro_file)
        else:
            pro_file = st.file_uploader(
                "Pro batting video", type=["mp4", "mov", "avi", "mkv"], key="pro_upload"
            )
            pro_npy_path = None
            if pro_file:
                st.video(pro_file)

    # ── Student input ─────────────────────────────────────────────────────────
    with col_stu:
        st.subheader("🔴 Student")
        stu_name = st.text_input("Student name", value="Student", key="stu_name_input")
        # File was already uploaded above; reuse it
        stu_file = stu_file_early
        if stu_file:
            st.video(stu_file)

    # ── Dataset reference panels ──────────────────────────────────────────────
    with st.expander("📸 JUCricket Reference Actions", expanded=False):
        _render_ju_cricket_references(action_type)

    if action_type == "bowling":
        with st.expander("📊 Bowl Release Dataset Stats", expanded=False):
            _render_bowl_release_stats()

    # ── Analyse button ────────────────────────────────────────────────────────
    analyse = st.button("⚡ Analyse & Compare", type="primary")

    if analyse:
        _student_ready = stu_file is not None
        _pro_ready     = (pro_npy_path is not None) or (pro_file is not None)

        if not _student_ready:
            st.warning("Please upload a student video.")
            st.stop()
        if not _pro_ready:
            st.warning("Please provide a pro reference (video or pre-built .npy).")
            st.stop()

        # Invalidate cache when inputs change
        cache_key = (
            action_type,
            pro_name,
            stu_name,
            str(pro_npy_path),
            id(pro_file),
            id(stu_file),
        )
        if st.session_state.get("_coaching_cache_key") != cache_key:
            st.session_state.pop("coaching_result", None)
            st.session_state.pop("analysis_done",   None)
            st.session_state["_coaching_cache_key"] = cache_key

        if not st.session_state.get("analysis_done"):
            with st.spinner("Running coaching pipeline…"):
                try:
                    result = _run_real_pipeline(
                        pro_file      = pro_file,
                        pro_npy_path  = pro_npy_path,
                        stu_file      = stu_file,
                        pro_name      = pro_name,
                        stu_name      = stu_name,
                        action_type   = action_type,
                    )
                    st.session_state["coaching_result"] = result
                    st.session_state["analysis_done"]   = True
                except Exception as exc:
                    st.error(f"Pipeline error: {exc}")
                    st.stop()

    if st.session_state.get("analysis_done"):
        _render_results()


# ── CLIP auto-detection ───────────────────────────────────────────────────────
import logging as _logging
logger = _logging.getLogger(__name__)


def _auto_detect_action(stu_file) -> dict:
    """
    Sample frames from the student video, run CLIP zero-shot role + shot detection.
    Returns {role, role_conf, shot, shot_conf, role_votes}.
    """
    try:
        from src.coaching.video_ingestor import VideoIngestor
        from src.models.ju_cricket_classifier import get_classifier

        ingestor = VideoIngestor(target_fps=5, max_frames=30)
        stu_file.seek(0)
        ingest   = ingestor.ingest(stu_file.read(), "student")
        frames   = ingest["frames"]

        clf    = get_classifier()
        result = clf.classify_frames(frames, sample_every=3)
        return result
    except Exception as exc:
        logger.warning("Auto-detect failed: %s", exc)
        return {}


# ── Real pipeline ─────────────────────────────────────────────────────────────

def _run_real_pipeline(
    pro_file,
    pro_npy_path,
    stu_file,
    pro_name: str,
    stu_name: str,
    action_type: str,
) -> dict:
    from src.coaching.video_ingestor        import VideoIngestor
    from src.coaching.pose_extractor        import PoseExtractor
    from src.preprocessing.pose_preprocessor import PosePreprocessor
    from src.preprocessing.feature_engineer  import FeatureEngineer
    from src.coaching.sequence_aligner       import SequenceAligner
    from src.coaching.similarity_engine      import SimilarityEngine
    from src.coaching.recommendation_engine  import RecommendationEngine

    ingestor    = VideoIngestor()
    extractor   = PoseExtractor()
    preprocessor = PosePreprocessor()
    engineer    = FeatureEngineer()
    aligner     = SequenceAligner()
    scorer      = SimilarityEngine()
    recommender = RecommendationEngine()

    # ── Pro landmarks ─────────────────────────────────────────────────────────
    if pro_npy_path is not None:
        # Pre-extracted: shape (N, 33, 3) — already normalized
        pro_landmarks = np.load(str(pro_npy_path))
    else:
        pro_ingest  = ingestor.ingest(pro_file.read(), "pro")
        pro_pose    = extractor.extract(pro_ingest["frames"])
        pro_clean   = preprocessor.clean(pro_pose["landmarks"], pro_pose["visibility_mask"])
        pro_landmarks = preprocessor.normalize_to_body(pro_clean)

    # ── Student landmarks ─────────────────────────────────────────────────────
    stu_file.seek(0)
    stu_ingest    = ingestor.ingest(stu_file.read(), "student")
    stu_frames_raw = stu_ingest["frames"]
    stu_pose      = extractor.extract(stu_frames_raw)
    stu_clean     = preprocessor.clean(stu_pose["landmarks"], stu_pose["visibility_mask"])
    stu_landmarks = preprocessor.normalize_to_body(stu_clean)

    # ── Features (joint angles + derivatives) ────────────────────────────────
    pro_feats = engineer.compute_all_features(pro_landmarks)
    stu_feats = engineer.compute_all_features(stu_landmarks)
    pro_angles = pro_feats["joint_angles"]
    stu_angles = stu_feats["joint_angles"]

    # ── Release-frame detection (bowling only) ────────────────────────────────
    release_frame = None
    if action_type == "bowling":
        release_frame = aligner.find_release_frame(stu_frames_raw)
        if release_frame is not None:
            logger.info("Release frame: %d", release_frame)

    # ── Align + phase segment ─────────────────────────────────────────────────
    alignment   = aligner.align(pro_angles, stu_angles)
    pro_phases  = aligner.segment_phases(pro_angles, action_type)
    stu_phases  = aligner.segment_phases(stu_angles, action_type)

    # ── Similarity + recommendations ─────────────────────────────────────────
    similarity = scorer.compute_similarity(
        pro_angles, stu_angles,
        alignment["path"],
        pro_phases, stu_phases,
        action_type,
    )
    pro_means  = {k: float(v.mean()) for k, v in pro_angles.items()}
    stu_means  = {k: float(v.mean()) for k, v in stu_angles.items()}
    recs = recommender.generate(
        similarity, action_type, pro_name,
        pro_means, stu_means,
        {}, {},
    )

    return {
        "pro_name":        pro_name,
        "stu_name":        stu_name,
        "action_type":     action_type,
        "similarity":      similarity,
        "recommendations": recs,
        "pro_angles":      {k: v.tolist() for k, v in pro_angles.items()},
        "stu_angles":      {k: v.tolist() for k, v in stu_angles.items()},
        "dtw_distance":    alignment["dtw_distance"],
        "alignment_ratio": alignment["alignment_ratio"],
        "pro_landmarks":   pro_landmarks,
        "stu_landmarks":   stu_landmarks,
        "stu_frames":      stu_frames_raw,
        "release_frame":   release_frame,           # int or None
        "delivery_type":   recs.get("delivery_type"),  # str or None
    }


# ── Results renderer ──────────────────────────────────────────────────────────

def _render_results():
    import plotly.graph_objects as go

    res   = st.session_state["coaching_result"]
    sim   = res["similarity"]
    recs  = res["recommendations"]
    score = sim["overall_score"]
    score_color = PITCH if score >= 75 else GOLD if score >= 55 else BALL

    delivery_type  = res.get("delivery_type")
    release_frame  = res.get("release_frame")

    # Build optional delivery / release badges
    delivery_badge = ""
    if delivery_type:
        delivery_badge = (
            f'<span style="background:#F0614A22;border:1px solid #F0614A55;border-radius:6px;'
            f'padding:2px 8px;font-size:12px;color:#F0614A;margin-left:12px">'
            f'🎳 {delivery_type.replace("_"," ").title()}</span>'
        )
    else:
        delivery_badge = (
            '<span style="color:var(--fg-muted,#7A90B4);font-size:11px;margin-left:12px">'
            'Delivery classification unavailable</span>'
        )

    release_badge = ""
    if release_frame is not None:
        release_badge = (
            f'<span style="color:var(--fg-muted,#7A90B4);font-size:11px;margin-left:12px">'
            f'Release frame: {release_frame}</span>'
        )

    st.markdown(f"""
    <div style="background:var(--surface,#141928);border:1px solid var(--border,#2B3A55);
                border-radius:12px;padding:20px;margin-bottom:16px">
      <span style="font-family:'Rajdhani',sans-serif;font-size:56px;font-weight:700;color:{score_color}">{score:.0f}%</span>
      <span style="color:var(--fg-muted,#7A90B4);margin-left:12px">{recs.get('overall_verdict','')}</span>
      {delivery_badge}
      <br>
      <span style="color:var(--fg-muted,#7A90B4);font-size:11px">
        DTW distance: {res.get('dtw_distance', 0):.2f} · alignment: {res.get('alignment_ratio', 0):.0%}
      </span>
      {release_badge}
    </div>
    """, unsafe_allow_html=True)

    # Phase tiles
    phases = sim.get("phase_scores", {})
    cols   = st.columns(len(phases))
    for col, (pname, pscore) in zip(cols, phases.items()):
        clr = PITCH if pscore >= 75 else GOLD if pscore >= 55 else BALL
        col.markdown(f"""
        <div style="background:var(--surface,#141928);border:1px solid {clr};border-radius:8px;
                    padding:12px;text-align:center">
          <div style="font-size:24px;font-weight:700;color:{clr}">{pscore:.0f}%</div>
          <div style="font-size:11px;color:var(--fg-muted,#7A90B4)">{pname}</div>
        </div>""", unsafe_allow_html=True)

    # Recommendations
    st.markdown("---")
    tab_adopt, tab_good, tab_skip = st.tabs(["✅ Adopt", "👍 Keep", "⛔ Skip"])
    with tab_adopt:
        if not recs.get("adopt"):
            st.info("No major issues found!")
        for item in recs.get("adopt", []):
            with st.expander(f"**{item['headline']}** — Score: {item['score']:.0f}%"):
                st.write(item["detail"])
                if item.get("drill"):
                    st.info(f"**Drill:** {item['drill']}")
    with tab_good:
        for item in recs.get("good", []):
            st.success(item.get("message", ""))
    with tab_skip:
        for item in recs.get("skip", []):
            st.warning(item.get("message", ""))

    # Frame similarity curve
    st.markdown("### Frame Similarity Curve")
    frame_sim = sim.get("frame_similarity_curve", [])
    if frame_sim:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=frame_sim, mode="lines", name="Similarity %",
                                  line=dict(color=SKY, width=2), fill="tozeroy",
                                  fillcolor="rgba(94,173,245,0.12)"))
        fig.add_hline(y=80, line_dash="dot", line_color=PITCH, annotation_text="Good (80%)")
        fig.add_hline(y=60, line_dash="dot", line_color=GOLD,  annotation_text="OK (60%)")
        fig.update_layout(xaxis_title="Frame", yaxis_title="Similarity %",
                           yaxis=dict(range=[0, 105]),
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=240)
        st.plotly_chart(fig, width='stretch')

    # Joint angle charts
    st.markdown("### Joint Angle Comparison")
    col1, col2 = st.columns(2)
    angle_pairs = [("right_elbow_angle", "Elbow"), ("right_knee_angle", "Knee"),
                   ("trunk_lean_angle",  "Trunk Lean"), ("shoulder_angle", "Shoulder")]
    for (akey, label), col in zip(angle_pairs, [col1, col2, col1, col2]):
        pro_a = res["pro_angles"].get(akey, [])
        stu_a = res["stu_angles"].get(akey, [])
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=list(pro_a), name="Pro",     line=dict(color=PITCH, width=2)))
        fig.add_trace(go.Scatter(y=list(stu_a), name="Student", line=dict(color=BALL,  width=2, dash="dash")))
        fig.update_layout(title=label, height=200, showlegend=True,
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(t=30, b=20, l=20, r=20))
        col.plotly_chart(fig, width='stretch')

    if recs.get("top_priority_drill"):
        st.markdown(f"""
        <div style="border:2px solid {GOLD};border-radius:10px;padding:16px;margin-top:16px">
          <b style="color:{GOLD}">🎯 Top Priority Drill</b><br>
          {recs['top_priority_drill']}
        </div>""", unsafe_allow_html=True)

    # ── AQA body-part quality scores ────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Body Part Quality Scores")
    st.caption("Scores from AQA kinematics model (UJ CricketVision architecture). 1–10 scale; 10 = excellent.")
    _render_quality_scores(res)

    # ── CricShot shot classification ────────────────────────────────────────
    if res.get("action_type") == "batting" and res.get("stu_frames"):
        st.markdown("---")
        st.markdown("### Shot Classification (CricShot10k)")
        _render_cricshot_result(res["stu_frames"])

    # Download report
    try:
        from src.coaching.report_generator import ReportGenerator
        pdf = ReportGenerator().generate(
            res["stu_name"], res["pro_name"], res["action_type"], sim, recs
        )
        st.download_button(
            "📄 Download PDF Report", data=pdf,
            file_name=f"coaching_{res['stu_name'].replace(' ', '_')}.pdf",
            mime="application/pdf",
        )
    except Exception:
        pass


# ── AQA body-part quality scores ─────────────────────────────────────────────

def _render_quality_scores(res: dict) -> None:
    """Radar + bar chart of body-part quality scores using the AQA heuristic scorer."""
    try:
        import plotly.graph_objects as go
        from src.models.action_quality_assessor import get_quality_scorer, BODY_PARTS
    except ImportError:
        st.info("Action quality assessor not available.")
        return

    pro_lm = res.get("pro_landmarks")
    stu_lm = res.get("stu_landmarks")
    if pro_lm is None or stu_lm is None:
        st.info("Pose landmarks not available for quality scoring.")
        return

    scorer = get_quality_scorer(learned=False)
    cmp    = scorer.score_comparison(pro_lm, stu_lm)

    pro_vals = [cmp[p]["pro"]     for p in BODY_PARTS]
    stu_vals = [cmp[p]["student"] for p in BODY_PARTS]

    # Radar chart
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=pro_vals + [pro_vals[0]], theta=BODY_PARTS + [BODY_PARTS[0]],
        fill="toself", name="Pro", line=dict(color=PITCH, width=2),
        fillcolor="rgba(52,216,126,0.15)"
    ))
    fig.add_trace(go.Scatterpolar(
        r=stu_vals + [stu_vals[0]], theta=BODY_PARTS + [BODY_PARTS[0]],
        fill="toself", name="Student", line=dict(color=BALL, width=2, dash="dash"),
        fillcolor="rgba(240,97,74,0.10)"
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        paper_bgcolor="rgba(0,0,0,0)", height=320, showlegend=True,
        margin=dict(t=20, b=20, l=20, r=20),
    )
    st.plotly_chart(fig, width='stretch')

    # Grade table
    cols = st.columns(len(BODY_PARTS))
    grade_colors = {"A": PITCH, "B": SKY, "C": GOLD, "D": BALL, "F": "#FF4444"}
    for col, part in zip(cols, BODY_PARTS):
        d = cmp[part]
        clr = grade_colors.get(d["grade"], FG_MUTED)
        col.markdown(f"""
        <div style="text-align:center;padding:8px;border:1px solid {clr};border-radius:8px">
          <div style="font-size:22px;font-weight:700;color:{clr}">{d['grade']}</div>
          <div style="font-size:11px;color:var(--fg-muted,#7A90B4)">{part}</div>
          <div style="font-size:10px;color:var(--fg-muted,#7A90B4)">
            Pro {d['pro']:.1f} · Stu {d['student']:.1f}
          </div>
        </div>""", unsafe_allow_html=True)


# ── CricShot shot classification panel ───────────────────────────────────────

def _render_cricshot_result(frames: list) -> None:
    """Show top-3 shot predictions from CricShot10k classifier for student batting clip."""
    try:
        import plotly.graph_objects as go
        from src.models.cricshot_classifier import get_cricshot_classifier
    except ImportError:
        st.info("CricShot10k classifier not available.")
        return

    with st.spinner("Classifying batting shot…"):
        clf  = get_cricshot_classifier()
        top3 = clf.top_k(frames, k=3)

    st.caption("Shot predictions based on CricShot10k (EfficientNetV2-S + GRU, 89% accuracy).")
    labels = [t[0] for t in top3]
    confs  = [t[1] * 100 for t in top3]

    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(
        x=confs, y=labels, orientation="h",
        marker_color=[PITCH, SKY, FG_MUTED],
        text=[f"{c:.1f}%" for c in confs], textposition="auto",
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 100], title="Confidence %"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=160, margin=dict(t=10, b=20, l=10, r=10),
    )
    st.plotly_chart(fig, width='stretch')


# ── JUCricket reference image panel ──────────────────────────────────────────

def _render_ju_cricket_references(action_type: str) -> None:
    try:
        from src.data_utils.ju_cricket_loader import get_reference_images, get_taxonomy, dataset_stats
    except ImportError:
        st.info("JUCricket loader not available.")
        return

    stats = dataset_stats()
    if not stats.get("available"):
        st.info("JUCricket sample images not found — expected at data/JUCricket-main/")
        return

    taxonomy = get_taxonomy()
    role     = action_type.title()
    st.caption(
        f"**JUCricket benchmark** — {stats['total_dataset_images']:,} images · "
        f"{stats['roles']} roles · 20+ sub-actions. "
        f"Showing {len(taxonomy.get(role, []))} {role.lower()} action(s)."
    )

    refs      = get_reference_images(action_type)
    available = {label: imgs for label, imgs in refs.items() if imgs}
    if not available:
        st.info(f"No sample images found for {role} in JU-Cricket_pictures/.")
        return

    cols = st.columns(min(4, len(available)))
    for col, (label, imgs) in zip(cols, available.items()):
        with col:
            st.markdown(f"**{label}**")
            st.image(str(imgs[0]), width='stretch')


# ── Bowl Release dataset stats panel ─────────────────────────────────────────

def _render_bowl_release_stats() -> None:
    try:
        from src.data_utils.bowl_release_loader import split_summary, aggregate_bowling_stats, list_videos
        import plotly.graph_objects as go
    except ImportError:
        st.info("Bowl Release loader not available.")
        return

    try:
        summary = split_summary()
        agg     = aggregate_bowling_stats()
    except Exception as exc:
        st.warning(f"Could not load Bowl Release dataset: {exc}")
        return

    st.caption(
        f"**Cricket Bowl Release Challenge** — {summary['total_videos']} match clips · "
        f"{summary['total_bowl_releases']} annotated releases · "
        f"{len(summary.get('camera_angles', {}))} camera angles"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Videos", summary["total_videos"])
    with col2:
        st.metric("Bowl Releases", summary["total_bowl_releases"])
    with col3:
        train_info = summary.get("by_set", {}).get("train", {})
        st.metric("Train Releases", train_info.get("releases", "—"))

    if agg:
        c1, c2 = st.columns(2)
        with c1:
            bt = agg.get("bowling_type", {})
            if bt:
                fig = go.Figure(go.Bar(x=list(bt.keys()), y=list(bt.values()), marker_color=SKY))
                fig.update_layout(title="Bowling Type", height=220,
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   margin=dict(t=30, b=20, l=20, r=20))
                st.plotly_chart(fig, width='stretch')
        with c2:
            bh = agg.get("bowler_hand", {})
            if bh:
                fig = go.Figure(go.Pie(labels=list(bh.keys()), values=list(bh.values()),
                                        marker=dict(colors=[PITCH, GOLD, BALL]), hole=0.4))
                fig.update_layout(title="Bowler Hand", height=220,
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   margin=dict(t=30, b=20, l=20, r=20))
                st.plotly_chart(fig, width='stretch')

    try:
        df = list_videos()
        with st.expander("Video list"):
            st.dataframe(df, width='stretch', hide_index=True)
    except Exception:
        pass
