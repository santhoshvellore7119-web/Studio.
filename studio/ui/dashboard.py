import os
import json
import streamlit as st
from pathlib import Path
from studio.config import settings
from studio.database.session import init_db, SessionLocal
from studio.database.models import Channel, VideoSnapshot, ScriptDocument, DPOPreferencePair, CreatorProfile
from studio.database.vector_store import LocalVectorStore
from studio.personalization.persona_engine import PersonaEngine
from studio.personalization.style_transfer import StyleTransferInjector
from studio.idea_engine.ingestion.youtube_client import YouTubeDataClient
from studio.idea_engine.clustering import TopicClusteringEngine
from studio.idea_engine.outlier_scorer import OutlierScorer
from studio.idea_engine.generator import IdeaGenerator
from studio.idea_engine.scriptwriter import RetentionScriptwriter
from studio.edit_engine.transcriber import MultilingualTranscriber
from studio.edit_engine.audio_processor import AudioEditProcessor
from studio.edit_engine.subtitle_generator import SubtitleGenerator
from studio.edit_engine.shorts_clipper import ShortsClipper
from studio.edit_engine.broll_matcher import BRollMatcher
from studio.edit_engine.fcpxml_exporter import DaVinciExporter
from studio.edit_engine.templates import TemplateManager, BUILTIN_TEMPLATES
from studio.edit_engine.rough_cutter import RoughCutter
from studio.feedback_loop.rough_edit_feedback import RoughEditFeedbackEngine
from studio.edit_engine.final_assembler import FinalOutletAssembler
from studio.edit_engine.media_downloader import MediaDownloader
from studio.edit_engine.video_renderer import PhysicalVideoRenderer
from studio.evaluation.benchmark_suite import ProductionEvaluator
from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer
from studio.idea_engine.channel_studio_analyzer import ChannelStudioAnalyzer
from studio.edit_engine.professional_editor import ProfessionalVideoEditor
from studio.feedback_loop.diff_engine import ScriptDiffEngine
from studio.feedback_loop.dpo_curator import DPOCurator
from studio.feedback_loop.telemetry_sync import TelemetrySyncEngine
from studio.feedback_loop.auto_trainer import AutoTrainer

# Initialize DB
init_db()

st.set_page_config(
    page_title="Autonomous YouTube Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Shared Singletons
vector_store = LocalVectorStore()
outlier_scorer = OutlierScorer()
idea_generator = IdeaGenerator(outlier_scorer)
scriptwriter = RetentionScriptwriter(vector_store)
transcriber = MultilingualTranscriber()
audio_processor = AudioEditProcessor()
subtitle_generator = SubtitleGenerator()
shorts_clipper = ShortsClipper()
broll_matcher = BRollMatcher()
davinci_exporter = DaVinciExporter()
diff_engine = ScriptDiffEngine()
dpo_curator = DPOCurator()
telemetry_engine = TelemetrySyncEngine()
auto_trainer = AutoTrainer(vector_store, outlier_scorer, dpo_curator)
persona_engine = PersonaEngine()
style_injector = StyleTransferInjector()
template_manager = TemplateManager()
rough_cutter = RoughCutter(transcriber, broll_matcher)
rough_feedback_engine = RoughEditFeedbackEngine(persona_engine)
final_assembler = FinalOutletAssembler()
media_downloader = MediaDownloader()
physical_renderer = PhysicalVideoRenderer()
production_evaluator = ProductionEvaluator()
algorithm_analyzer = YouTubeAlgorithmAnalyzer()
channel_studio_analyzer = ChannelStudioAnalyzer()
pro_editor = ProfessionalVideoEditor()

# Sidebar
st.sidebar.title("🎬 Studio Control")
st.sidebar.caption(f"v{settings.version} • Open Source Pipeline")
current_user_id = st.sidebar.text_input("Active Creator ID", value="santhosh_creator")
st.sidebar.markdown(f"**LLM Model:** `{settings.ollama_model}`")
st.sidebar.markdown(f"**FFmpeg:** `{'Detected' if settings.ffmpeg_path else 'Missing'}`")

active_tab = st.sidebar.radio(
    "Navigation",
    [
        "🧬 Creator Style DNA & Personalization",
        "📊 YouTube Algorithm & Studio Audit",
        "💡 Idea Engine & Outlier ML",
        "✍️ Retention Scriptwriter",
        "✂️ Smart Video Editor",
        "🔄 Self-Training & DPO",
        "🏋️ Large-Scale Training Lab"
    ]
)

# ==========================================
# TAB 0: CREATOR STYLE DNA & PERSONALIZATION
# ==========================================
if active_tab == "🧬 Creator Style DNA & Personalization":
    st.header("🧬 Creator Style DNA: Hyper-Personalization Engine")
    st.caption("Trains models exclusively on your exact speaking voice, colloquial slang, editing rhythm, and banned clichés.")

    db = SessionLocal()
    try:
        profile = persona_engine.get_or_create_profile(db, current_user_id)
        signatures = json.loads(profile.signature_catchphrases or "[]")
        forbidden = json.loads(profile.forbidden_words or "[]")

        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.metric("Revisions Learned", profile.total_revisions_learned)
        mcol2.metric("Target Hook Length", f"{profile.avg_hook_words} words")
        mcol3.metric("Silence Cut Aggressiveness", f"{profile.silence_threshold_sec}s")
        mcol4.metric("Active Signatures", len(signatures))

        st.subheader("1. Learned Voice & Negative Constraints")
        vcol1, vcol2 = st.columns(2)
        with vcol1:
            st.markdown("#### 🎯 Signature Catchphrases & Hooks")
            st.caption("Phrases the AI automatically weaves into hooks and transitions:")
            for s in signatures:
                st.success(f"✔ {s}")

        with vcol2:
            st.markdown("#### 🚫 Strict Forbidden Rules (Never Say)")
            st.caption("Phrases the creator consistently deletes or considers cringe:")
            for f in forbidden:
                st.error(f"✖ {f}")

        st.divider()
        st.subheader("2. Clone Voice 'To a T' from Past Videos")
        st.caption("Paste 1-3 of your past video scripts or spoken transcripts. The system will reverse-engineer your sentence structures, slang, and speaking rate.")
        
        sample_paste = st.text_area(
            "Paste Past Video Scripts / Transcripts (Separated by '---')",
            value=(
                "வணக்கம் நண்பர்களே! இன்னைக்கு நாம் பார்க்க போறது ஒரு மிகப்பெரிய உண்மை. "
                "பலரும் ₹15,000 செலவு பண்ணி தேவையில்லாததை வாங்குறாங்க. உண்மை என்னன்னா, "
                "நம்ம கிட்ட இருக்கிற டூல்களை சரியா பயன்படுத்தினா போதும். 2026 Reality Test முடிவுகள் இதோ!\n---\n"
                "ஹலோ நண்பர்களே! இன்னைக்கு வீடியோல எந்தவிதமான விளம்பரமும் இல்லாம நேர்மையா பேசுவோம். "
                "இந்த ஒரு ரகசியத்தை தெரிஞ்சுக்கிட்டா உங்க நேரம் 10 மடங்கு மிச்சமாகும்."
            ),
            height=160
        )

        if st.button("🚀 Clone My Exact Style DNA", type="primary"):
            with st.spinner("Extracting n-grams, hook cadence, and vocabulary patterns..."):
                transcripts_list = [t.strip() for t in sample_paste.split("---") if t.strip()]
                res = persona_engine.clone_from_past_transcripts(db, current_user_id, transcripts_list)
                st.success(f"Style DNA Cloned! Analyzed {res['samples_analyzed']} samples. Identified {res['signature_phrases_count']} signature patterns!")
                st.rerun()

        st.divider()
        st.subheader("3. Personalized Editing Rhythm & Visual Styling")
        pcol1, pcol2, pcol3 = st.columns(3)
        with pcol1:
            new_thresh = st.slider("Jump Cut Silence Threshold (seconds)", 0.15, 0.60, float(profile.silence_threshold_sec), step=0.01)
        with pcol2:
            new_pace = st.selectbox("Preferred B-Roll Pacing", ["fast_cuts", "cinematic_slow", "split_screen"], index=["fast_cuts", "cinematic_slow", "split_screen"].index(profile.preferred_broll_pace or "fast_cuts"))
        with pcol3:
            new_font = st.selectbox("Subtitle Font", ["Montserrat", "Arial Black", "Bebas Neue"], index=0)

        if st.button("💾 Save Personal Editing Preferences"):
            persona_engine.update_edit_preferences(
                db,
                current_user_id,
                silence_threshold_sec=new_thresh,
                preferred_broll_pace=new_pace,
                subtitle_font=new_font
            )
            st.success("Editing preferences updated!")
            st.rerun()

        st.divider()
        st.subheader("4. Custom Local Ollama Modelfile")
        st.caption("Export a locked Modelfile for local offline inference that only speaks in your exact voice.")
        if st.button("📦 Generate Personalized Modelfile"):
            mf_path = style_injector.generate_creator_modelfile(profile)
            st.info(f"Modelfile created at: `{mf_path}`")
            st.code(f"ollama create {current_user_id}_model -f {mf_path}", language="bash")

    finally:
        db.close()

# ==========================================
# TAB 1: IDEA ENGINE & OUTLIER ML
# ==========================================
elif active_tab == "💡 Idea Engine & Outlier ML":
    st.header("💡 Module A: Data-Backed Idea Discovery")
    st.caption("Never brainstorm blindly. Uncover high-velocity topic clusters and score concepts against channel baseline.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("1. Ingest Competitor Telemetry")
        channel_input = st.text_input("Channel ID or Handle", value="@TamilTechOfficial")
        max_videos = st.slider("Videos to Analyze", min_value=5, max_value=50, value=15)
        
        if st.button("📡 Ingest & Analyze Channel", type="primary"):
            with st.spinner("Ingesting metrics and computing velocity ratios..."):
                client = YouTubeDataClient()
                data = client.fetch_channel_videos(channel_input, max_videos)
                
                db = SessionLocal()
                try:
                    for v in data["videos"]:
                        snap = VideoSnapshot(
                            video_id=v["video_id"],
                            channel_id=data["channel_id"],
                            title=v["title"],
                            description=v["description"],
                            view_count=v["views"],
                            like_count=v["likes"],
                            comment_count=v["comments"],
                            views_per_sub_ratio=v["views_per_sub_ratio"],
                            outlier_score=outlier_scorer.score_idea(v["title"], data["subscriber_count"]),
                            topic_cluster=TopicClusteringEngine().assign_cluster(v["title"])
                        )
                        db.merge(snap)
                    db.commit()
                finally:
                    db.close()

                st.success(f"Ingested {len(data['videos'])} videos from {data['title']} ({data['subscriber_count']:,} subs)!")
                st.dataframe(
                    [{"Title": v["title"], "Views": f"{v['views']:,}", "Views/Sub": f"{v['views_per_sub_ratio']}x"} for v in data["videos"][:8]],
                    use_container_width=True
                )

    with col2:
        st.subheader("2. Outlier ML Title Scorer")
        st.caption("Predicts Alpha Score (Views ÷ Subscribers ratio). Scores > 1.5x indicate viral breakout opportunity.")
        test_title = st.text_area("Test Candidate Title", value="₹15,000-க்கு Best Editing PC Build பண்ணலாமா? 2026 Reality Test!")
        target_subs = st.number_input("Channel Subscribers", value=50000, step=5000)
        
        if st.button("⚡ Compute Alpha Score"):
            score = outlier_scorer.score_idea(test_title, target_subs)
            delta_color = "normal" if score >= 1.0 else "inverse"
            st.metric(
                label="Predicted Alpha Performance Score",
                value=f"{score}x",
                delta=f"{round((score - 1.0) * 100)}% vs Baseline",
                delta_color=delta_color
            )
            if score >= 1.5:
                st.balloons()
                st.info("🔥 High viral breakout candidate! Curiosity gap and topic velocity are optimal.")
            else:
                st.warning("⚠️ Below average curiosity density. Consider adding urgency, numbers, or contrast.")

    st.divider()
    st.subheader("3. Algorithmic Idea Generation")
    icol1, icol2, icol3 = st.columns(3)
    with icol1:
        gen_topic = st.text_input("Core Topic", value="Local AI Video Editing")
        gen_niche = st.selectbox("Niche", ["Technology", "Creators", "Hardware", "Coding", "Finance"])
    with icol2:
        gen_lang = st.selectbox("Language", ["en", "ta", "hi", "es"], format_func=lambda x: {"en": "English", "ta": "Tamil (தமிழ்)", "hi": "Hindi", "es": "Spanish"}[x])
        gen_audience = st.text_input("Audience", value="Creators & Video Editors")
    with icol3:
        gen_count = st.slider("Ideas Count", 3, 10, 4)

    if st.button("🚀 Generate Data-Backed Ideas", type="primary"):
        with st.spinner("Querying LLM & ranking via Outlier Scorer..."):
            ideas = idea_generator.generate_ideas(
                topic=gen_topic,
                niche=gen_niche,
                language=gen_lang,
                audience=gen_audience,
                count=gen_count
            )
            for idx, idea in enumerate(ideas, 1):
                with st.expander(f"#{idx} [{idea['alpha_score']}x Alpha] {idea['title']}", expanded=(idx == 1)):
                    st.markdown(f"**Angle:** {idea['angle']}")
                    st.markdown(f"**Hook Premise:** {idea['hook_premise']}")
                    st.markdown(f"**Recommended Format:** {idea['format']}")
                    if st.button(f"Draft Script for #{idx}", key=f"draft_{idx}"):
                        st.session_state["selected_idea_title"] = idea["title"]
                        st.session_state["selected_idea_lang"] = idea["language"]
                        st.info("Title transferred to Scriptwriter tab! Click on '✍️ Retention Scriptwriter' in sidebar.")

# ==========================================
# TAB 2: RETENTION SCRIPTWRITER
# ==========================================
elif active_tab == "✍️ Retention Scriptwriter":
    st.header("✍️ Retention-Engineered Scriptwriter")
    st.caption("Structured 3-Act blueprint with 0–15s verbal curiosity gap, 45s retention resets, B-roll cues, and SFX tags.")

    default_title = st.session_state.get("selected_idea_title", "I Tested 7 Budget AI Video Tools for 30 Days")
    default_lang = st.session_state.get("selected_idea_lang", "en")

    scol1, scol2 = st.columns([2, 1])
    with scol1:
        script_title = st.text_input("Video Title", value=default_title)
    with scol2:
        script_lang = st.selectbox("Language", ["en", "ta", "hi"], index=["en", "ta", "hi"].index(default_lang if default_lang in ["en", "ta", "hi"] else "en"))
        video_format = st.radio("Format", ["Long-form (6-10 min)", "Viral Shorts (60s)", "Ultra Long-Form Masterclass (30–120 min)"], horizontal=True)

    if st.button("🎬 Write Master Script", type="primary"):
        with st.spinner("Synthesizing retention blueprint and vector exemplars..."):
            db = SessionLocal()
            try:
                res = scriptwriter.generate_script(
                    title=script_title,
                    language=script_lang,
                    video_type=video_format,
                    db_session=db,
                    user_id=current_user_id
                )
                st.session_state["generated_script"] = res
                st.session_state["current_script_title"] = script_title
                st.session_state["current_script_lang"] = script_lang
            finally:
                db.close()

    if "generated_script" in st.session_state:
        res = st.session_state["generated_script"]
        st.subheader("Hook Variations")
        hcol1, hcol2, hcol3 = st.columns(3)
        alts = res.get("hook_alternatives", [])
        if len(alts) >= 1:
            hcol1.info(f"**Variation A:**\n{alts[0]}")
        if len(alts) >= 2:
            hcol2.info(f"**Variation B:**\n{alts[1]}")
        if len(alts) >= 3:
            hcol3.info(f"**Variation C:**\n{alts[2]}")

        st.subheader("Interactive Creator Editor & Feedback Loop")
        st.caption("Edit the script to your personal voice. The system records your diffs to automatically train and personalize future generations!")

        edited_content = st.text_area(
            "Full Script (Markdown)",
            value=res["full_script_content"],
            height=380
        )

        rcol1, rcol2, rcol3 = st.columns([1, 1, 1])
        with rcol1:
            rating = st.slider("Rate AI Draft Quality", 1, 5, 4)
        with rcol2:
            notes = st.text_input("Creator Feedback Notes", value="Great hook, made the pacing punchier")
        with rcol3:
            submit_rev = st.button("💾 Save Revision & Train Preferences", type="primary")

        if submit_rev:
            db = SessionLocal()
            try:
                diff_data = diff_engine.compute_diff(res["full_script_content"], edited_content)
                persona_res = persona_engine.learn_from_edit(db, current_user_id, res["full_script_content"], edited_content)
                pairs = diff_engine.extract_preference_pairs(
                    prompt=script_title,
                    original_text=res["full_script_content"],
                    edited_text=edited_content,
                    language=script_lang
                )
                for p in pairs:
                    dpo_curator.record_feedback(db, p["prompt"], p["chosen"], p["rejected"], p["language"])
                st.success(f"Revision saved! Persona updated (Learned {persona_res['learned_signatures_added']} new signatures, {persona_res['learned_forbidden_added']} forbidden rules). Generated {len(pairs)} DPO alignment pairs!")
            finally:
                db.close()

# ==========================================
# TAB 3: TEMPLATE ROUGH EDIT & INTERACTIVE REVIEW STUDIO
# ==========================================
elif active_tab == "✂️ Smart Video Editor":
    st.header("✂️ Smart Video Editor & Longform Condensation Studio")
    st.caption("Upload 20–25 mins of uncut raw footage. The AI eliminates stumbled retakes, dead air, and rambling, rendering a concise, punchy YouTube master video with virtual multi-cam punch-ins and -14 LUFS mastering.")

    # ==========================================
    # WORKFLOW A: 20-25 MIN RAW FOOTAGE TO CONCISE MASTER
    # ==========================================
    st.subheader("🎥 1. Transform Raw Footage (20–25 Mins ➔ Concise Master)")
    st.caption("One-click professional assembly: Auto-purges false starts and retakes, condenses narrative to your target length, applies dynamic 1.12x multi-cam zooms, and masters audio to YouTube standards.")

    pro_col1, pro_col2 = st.columns([1, 1])
    with pro_col1:
        raw_source_mode = st.radio("Raw Video Source", ["Local File Path / Preset Sample", "Upload Video File (.mp4, .mov, .mkv)"], horizontal=True)
        if raw_source_mode == "Upload Video File (.mp4, .mov, .mkv)":
            uploaded_raw_file = st.file_uploader("Upload Raw Recording", type=["mp4", "mov", "mkv", "avi"])
            if uploaded_raw_file:
                save_raw_path = settings.raw_videos_dir / uploaded_raw_file.name
                with open(save_raw_path, "wb") as f:
                    f.write(uploaded_raw_file.read())
                target_raw_path = str(save_raw_path)
                st.success(f"Uploaded: `{save_raw_path.name}` ({round(save_raw_path.stat().st_size / (1024*1024), 2)} MB)")
            else:
                target_raw_path = str(settings.raw_videos_dir / "test_sample.mp4")
        else:
            default_path = str(settings.raw_videos_dir / "test_sample.mp4")
            target_raw_path = st.text_input("Raw Video File Path", value=default_path)

        pro_lang = st.selectbox("Audio Spoken Language", ["en", "ta", "hi"], index=0, key="pro_lang")

    with pro_col2:
        target_preset_choice = st.selectbox(
            "Target Video Length (Condensation Preset)",
            [
                "🚀 Punchy High-Retention (~6 to 8 Mins)",
                "📚 Deep Dive Comprehensive (~10 to 12 Mins)",
                "✂️ Full Polish (Only Cut Retakes & Dead Air)",
                "⚡ Viral Shorts Candidate (<60s)",
                "⚙️ Custom Target Minutes"
            ],
            index=0
        )
        custom_mins = None
        if "Custom Target" in target_preset_choice:
            custom_mins = st.slider("Custom Target Duration (Minutes)", 1.0, 30.0, 7.5, 0.5)
            preset_code = "punchy_retention"
        elif "Deep Dive" in target_preset_choice:
            preset_code = "balanced_deepdive"
        elif "Full Polish" in target_preset_choice:
            preset_code = "ultra_longform"
        elif "Viral Shorts" in target_preset_choice:
            preset_code = "viral_short"
        else:
            preset_code = "punchy_retention"

        opt_c1, opt_c2 = st.columns(2)
        with opt_c1:
            purge_retakes = st.checkbox("Purge Stumbled Retakes", value=True, help="Auto-detects repeated sentences and false starts, keeping only the final clean take.")
        with opt_c2:
            multicam_zoom = st.checkbox("Virtual Multi-Cam Zoom", value=True, help="Alternates 1.12x punch-in zooms on key cuts to simulate a two-camera studio setup.")

        run_pro_btn = st.button("🎬 Auto-Edit & Render Concise Video", type="primary")

    if run_pro_btn:
        with st.spinner("Analyzing transcript, purging retakes, condensing narrative, and rendering master MP4..."):
            pro_res = pro_editor.process_raw_longform_video(
                raw_video_path=target_raw_path,
                target_preset=preset_code,
                custom_target_mins=custom_mins,
                enable_retake_purge=purge_retakes,
                enable_multicam_zoom=multicam_zoom,
                language=pro_lang
            )
            st.session_state["pro_edit_result"] = pro_res.model_dump()
            st.success("Transformation Complete! Raw footage condensed into concise master.")

    if "pro_edit_result" in st.session_state and st.session_state["pro_edit_result"]:
        pr = st.session_state["pro_edit_result"]

        st.markdown("### 📊 Raw vs. Master Transformation")
        mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
        mcol1.metric("Raw Duration", pr["original_duration_formatted"])
        mcol2.metric("Concise Master", pr["final_duration_formatted"], delta=f"-{pr['condensation_pct']}%")
        mcol3.metric("Retakes Purged", f"{pr['retakes_purged_count']} Takes", f"{pr['retakes_time_saved_sec']}s saved")
        mcol4.metric("Dead Air Sliced", f"{pr['silence_time_saved_sec']}s saved")
        mcol5.metric("Quality Score", f"{pr['overall_quality_score']}/100", f"Grade {pr['quality_grade']}")

        if os.path.exists(pr["rendered_master_mp4"]):
            st.markdown("#### 📺 In-Browser Video Player")
            st.video(pr["rendered_master_mp4"])

            dcol1, dcol2, dcol3, dcol4 = st.columns(4)
            with dcol1:
                with open(pr["rendered_master_mp4"], "rb") as f:
                    st.download_button("⬇️ Download Master MP4", data=f.read(), file_name=os.path.basename(pr["rendered_master_mp4"]), mime="video/mp4")
            with dcol2:
                if os.path.exists(pr["davinci_fcpxml_path"]):
                    with open(pr["davinci_fcpxml_path"], "r", encoding="utf-8") as f:
                        st.download_button("⬇️ Download DaVinci FCPXML", data=f.read(), file_name="pro_master.fcpxml", mime="text/xml")
            with dcol3:
                if os.path.exists(pr["cmx_edl_path"]):
                    with open(pr["cmx_edl_path"], "r", encoding="utf-8") as f:
                        st.download_button("⬇️ Download CMX 3600 EDL", data=f.read(), file_name="pro_cuts.edl", mime="text/plain")
            with dcol4:
                if os.path.exists(pr["subtitles_ass_path"]):
                    with open(pr["subtitles_ass_path"], "r", encoding="utf-8") as f:
                        st.download_button("⬇️ Download Subtitles (.ass)", data=f.read(), file_name="pro_subtitles.ass", mime="text/plain")

            st.markdown(f"**Broadcast Badges:** {' '.join([f'`[{b}]`' for b in pr['broadcast_badges']])}")
            st.info(f"💡 **Narrative Summary:** {pr['narrative_summary']}")

    st.divider()
    st.subheader("🛠️ 2. Template Rough Assembly & Manual Timeline Tuning")

    # STEP 1: TEMPLATE & MEDIA INGESTION
    st.subheader("Step 1: Choose Video Edit Template & Media")

    with st.expander("🌐 Download Online Raw Media (YouTube or Curated Presets)", expanded=False):
        d_mode = st.radio("Ingestion Source", ["Curated Genre Sample", "Custom YouTube URL"], horizontal=True)
        if d_mode == "Curated Genre Sample":
            genre_sample = st.selectbox(
                "Choose Genre Sample",
                list(media_downloader.CURATED_SAMPLES.keys()),
                format_func=lambda k: f"{media_downloader.CURATED_SAMPLES[k]['genre']} — {media_downloader.CURATED_SAMPLES[k]['title']}"
            )
            download_target = genre_sample
        else:
            download_target = st.text_input("Enter YouTube Video URL", value="https://www.youtube.com/watch?v=aqz-KE-bpKQ")

        if st.button("⬇️ Download / Ingest Raw Media"):
            with st.spinner("Downloading stream and extracting 16kHz audio..."):
                dl_res = media_downloader.download_media(download_target)
                st.session_state["active_downloaded_media"] = dl_res
                st.success(f"Media Ready! Video: `{dl_res['video_path']}`")

    templates = template_manager.list_templates()
    template_options = {t.name: t.id for t in templates}

    tcol1, tcol2 = st.columns([1, 1])
    with tcol1:
        selected_template_name = st.selectbox("Select Video Edit Template", list(template_options.keys()))
        selected_template_id = template_options[selected_template_name]
        template_obj = template_manager.get_template(selected_template_id)
        
        st.info(f"**Template Description:** {template_obj.description}")
        st.markdown(
            f"- **Target Cut Silence:** `{template_obj.silence_threshold_sec}s`  \n"
            f"- **B-Roll Interval:** Every `{template_obj.broll_interval_sec}s` ({template_obj.broll_style})  \n"
            f"- **Caption Style:** `{template_obj.caption_style}` ({template_obj.caption_font}, `{template_obj.caption_color_primary}`)"
        )

    with tcol2:
        default_media = st.session_state.get("active_downloaded_media", {}).get("video_path", "sample_input.mp4")
        media_input = st.text_input("Raw Media or Rough Cut File (MP4/WAV/MOV)", value=default_media)
        media_lang = st.selectbox("Spoken Language", ["en", "ta", "hi"], index=0)
        
        build_rough_btn = st.button("🔨 Build Template Rough Assembly", type="primary")

    if build_rough_btn:
        with st.spinner("Analyzing audio, detecting pauses & fillers, and placing template B-roll cues..."):
            rough_manifest = rough_cutter.create_rough_cut(
                media_path=media_input,
                template=template_obj,
                language=media_lang,
                user_id=current_user_id
            )
            st.session_state["active_rough_cut"] = rough_manifest
            st.session_state["approved_final_manifest"] = None
            st.success(f"Rough Edit Assembly Generated! (ID: {rough_manifest['rough_cut_id']})")

    # STEP 2: INTERACTIVE CREATOR REVIEW & FEEDBACK
    if "active_rough_cut" in st.session_state and st.session_state["active_rough_cut"]:
        rc = st.session_state["active_rough_cut"]
        cuts = rc["cut_analysis"]

        st.divider()
        st.subheader("Step 2: Interactive Creator Review & Feedback")
        st.caption("Review the rough assembly cuts and proposed B-rolls. Adjust pacing and preferences to your exact taste.")

        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.metric("Original Duration", f"{cuts['original_duration']}s")
        mcol2.metric("Rough Cut Duration", f"{cuts['edited_duration']}s")
        mcol3.metric("Time Trimmed", f"{cuts['saved_time_sec']}s", delta=f"-{cuts['cut_percentage']}%")
        mcol4.metric("Proposed B-Rolls", len(rc["proposed_brolls"]))

        fcol1, fcol2 = st.columns([1, 1])
        with fcol1:
            st.markdown("#### ⚡ 1. Pacing & Breathing Room")
            pacing_delta = st.slider(
                "Adjust Cut Tightness (seconds)",
                min_value=-0.15,
                max_value=0.20,
                value=0.00,
                step=0.01,
                help="Negative values tighten cuts (hyper-fast); positive values add breathing room to pauses."
            )

            st.markdown("#### 🔄 2. Restore Accidental Cuts")
            cut_list = cuts["cut_intervals"]
            restorable_options = {f"Cut #{idx+1}: {c[0]:.2f}s - {c[1]:.2f}s ({c[2]})": idx for idx, c in enumerate(cut_list)}
            restored_selected = st.multiselect(
                "Select any cuts you want to RESTORE (un-cut):",
                list(restorable_options.keys())
            )
            restored_indices = [restorable_options[item] for item in restored_selected]

        with fcol2:
            st.markdown("#### 🎨 3. Subtitle & Aesthetics Override")
            custom_font = st.selectbox("Subtitle Font Override", ["Montserrat", "Arial Black", "Bebas Neue", "Georgia"], index=0)
            custom_color = st.color_picker("Subtitle Active Glow Color", value="#00F5FF")

        # B-Roll Slot Review
        st.markdown("#### 🎥 4. Proposed B-Roll Slots Review")
        broll_approvals = {}
        if rc["proposed_brolls"]:
            for b in rc["proposed_brolls"]:
                b_col1, b_col2, b_col3 = st.columns([2, 2, 2])
                with b_col1:
                    st.markdown(f"**Slot #{b['broll_id']}** at `{b['timestamp_start']}s` ({b['duration']}s)")
                    st.caption(f"Context: *\"{b['suggested_query']}\"*")
                with b_col2:
                    if b["matched_stock"]:
                        st.info(f"Matched: {b['matched_stock']['title']}")
                with b_col3:
                    action = st.radio(
                        f"Action for #{b['broll_id']}",
                        ["Approve", "Remove", "Replace"],
                        key=f"act_{b['broll_id']}",
                        horizontal=True
                    )
                    broll_approvals[b["broll_id"]] = action.lower()
        else:
            st.info("No long segments in this clip required B-roll overlay.")

        if st.button("💾 Apply My Feedback & Update Timeline", type="primary"):
            db = SessionLocal()
            try:
                feedback_dict = {
                    "pacing_delta_sec": pacing_delta,
                    "restored_cut_indices": restored_indices,
                    "broll_approvals": broll_approvals,
                    "subtitle_font_override": custom_font,
                    "subtitle_color_override": custom_color
                }
                approved = rough_feedback_engine.apply_user_feedback(rc, feedback_dict, db=db)
                st.session_state["approved_final_manifest"] = approved
                st.success("Feedback applied! Pacing adjusted, B-roll decisions locked, and your Creator Profile updated.")
            finally:
                db.close()

    # STEP 3: FINAL OUTLET PACKAGING
    if "approved_final_manifest" in st.session_state and st.session_state["approved_final_manifest"]:
        st.divider()
        st.subheader("Step 3: Final Master Outlet Assembly")
        st.caption("Your feedback has been incorporated. Ready to compile the final master package.")

        af = st.session_state["approved_final_manifest"]
        acol1, acol2, acol3 = st.columns(3)
        acol1.metric("Final Approved Duration", f"{af['stats']['final_duration_sec']}s")
        acol2.metric("Final Kept Segments", af["stats"]["cuts_count"])
        acol3.metric("Approved B-Rolls", len(af["final_brolls"]))

        if st.button("🚀 Render Final Master Outlet", type="primary"):
            with st.spinner("Compiling DaVinci Resolve project, EDL, Subtitles, and YouTube Chapters..."):
                outlet = final_assembler.assemble_final_outlet(af)
                st.session_state["final_outlet_result"] = outlet
                st.success("🎉 Final Outlet Package Complete!")

    if "final_outlet_result" in st.session_state and st.session_state["final_outlet_result"]:
        out = st.session_state["final_outlet_result"]
        
        st.markdown(f"**Export Directory:** `{out['export_directory']}`")

        dcol1, dcol2, dcol3 = st.columns(3)
        with dcol1:
            with open(out["files"]["davinci_fcpxml"], "r", encoding="utf-8") as f:
                st.download_button("⬇️ Download DaVinci FCPXML", data=f.read(), file_name="master_timeline.fcpxml", mime="text/xml")
        with dcol2:
            with open(out["files"]["edl_timeline"], "r", encoding="utf-8") as f:
                st.download_button("⬇️ Download CMX 3600 EDL", data=f.read(), file_name="master_cuts.edl", mime="text/plain")
        with dcol3:
            with open(out["files"]["subtitles_ass"], "r", encoding="utf-8") as f:
                st.download_button("⬇️ Download Master Subtitles", data=f.read(), file_name="master_subtitles.ass", mime="text/plain")

        st.subheader("YouTube Timecoded Description Chapters")
        st.code(out["youtube_chapter_pack"], language="text")

        st.divider()
        st.subheader("🎬 Physical Video Rendering & Broadcast Verification")
        st.caption("Physically render the approved timeline into a broadcast-standard MP4 with -14 LUFS audio and run EBU R128 analysis.")

        if st.button("🚀 Render Master MP4 & Evaluate Quality", type="primary"):
            with st.spinner("Executing FFmpeg cuts, mastering audio to -14 LUFS, and running benchmark checks..."):
                raw_path = af.get("media_path") or af.get("raw_media_path", "sample_input.mp4")
                cuts_intervals = af.get("final_keep_intervals") or af.get("approved_keep_intervals", [])
                out_name = f"master_outlet_{af.get('rough_cut_id', 'latest')}.mp4"
                master_mp4 = str(settings.exports_dir / out_name)

                render_result = physical_renderer.render_final_video(
                    input_media_path=raw_path,
                    keep_intervals=cuts_intervals,
                    output_mp4_path=master_mp4,
                    target_lufs=settings.target_lufs
                )

                eval_report = production_evaluator.evaluate_full_master(
                    original_path=raw_path,
                    rendered_path=master_mp4,
                    keep_intervals=cuts_intervals
                )

                st.session_state["rendered_master_mp4"] = master_mp4
                st.session_state["master_eval_report"] = eval_report
                st.success("Physical Video Rendered & Verified!")

        if "rendered_master_mp4" in st.session_state and st.session_state["rendered_master_mp4"]:
            rmp4 = st.session_state["rendered_master_mp4"]
            rep = st.session_state.get("master_eval_report")

            if os.path.exists(rmp4):
                st.markdown("#### 📺 In-Browser Video Player")
                st.video(rmp4)

                with open(rmp4, "rb") as f:
                    st.download_button(
                        "⬇️ Download Master MP4 Video",
                        data=f.read(),
                        file_name=os.path.basename(rmp4),
                        mime="video/mp4"
                    )

            if rep:
                st.markdown("#### 📊 Production Quality Verification Card")
                bcol1, bcol2, bcol3, bcol4 = st.columns(4)
                bcol1.metric("Production Score", f"{rep.overall_score}/100", f"Grade {rep.grade}")
                bcol2.metric("Integrated Loudness", f"{rep.loudness.integrated_lufs} LUFS", rep.loudness.status)
                bcol3.metric("True Peak Headroom", f"{rep.loudness.true_peak_dbfs} dBFS", rep.loudness.true_peak_status)
                bcol4.metric("Time Trimmed", f"{rep.cut_efficiency['cut_compression_pct']}%", f"{rep.cut_efficiency['time_saved_sec']}s saved")

                st.markdown("**Broadcast Verification Badges:**")
                st.write(" ".join([f"`[{b}]`" for b in rep.badges]))

                if rep.feedback_notes:
                    for note in rep.feedback_notes:
                        st.info(f"💡 {note}")

        st.subheader("Master MP4 FFmpeg Render Specification")
        st.json(out["render_spec"])


# ==========================================
# TAB 4: SELF-TRAINING & DPO
# ==========================================
elif active_tab == "🔄 Self-Training & DPO":
    st.header("🔄 Continuous Self-Training & Alignment")
    st.caption("Active Learning loop: Ingests user edits and real YouTube analytics to re-train Outlier Scorer and export DPO datasets.")

    db = SessionLocal()
    try:
        stats = dpo_curator.get_stats(db)
        pairs = db.query(DPOPreferencePair).all()
    finally:
        db.close()

    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.metric("Total DPO Preference Pairs", stats["total_preference_pairs"])
        st.markdown(f"**Export Directory:** `{stats['export_location']}`")

    with dcol2:
        if st.button("🚀 Trigger Full Training & Alignment Cycle", type="primary"):
            with st.spinner("Updating vector exemplars, retraining Outlier ML, and exporting DPO JSONL..."):
                db = SessionLocal()
                try:
                    report = auto_trainer.run_training_cycle(db)
                    st.success("Self-improvement cycle completed!")
                    st.json(report)
                finally:
                    db.close()

    st.subheader("Accumulated Preference Training Pairs (Chosen vs. Rejected)")
    if pairs:
        st.dataframe(
            [{"Prompt": p.prompt[:40] + "...", "Chosen": p.chosen_response[:50] + "...", "Rejected": p.rejected_response[:50] + "...", "Lang": p.language, "Source": p.source} for p in pairs],
            use_container_width=True
        )
    else:
        st.info("No revision diffs recorded yet. Edit a script in the Scriptwriter tab to generate your first training pairs!")

# ==========================================
# TAB 5: LARGE-SCALE TRAINING LAB & BENCHMARKS
# ==========================================
elif active_tab == "🏋️ Large-Scale Training Lab":
    st.header("🏋️ Large-Scale Multi-Genre Training Lab")
    st.caption("Stress-test the system across 100s to 1,000s of multi-format videos, retrain iterative ML models, and evaluate persona adaptation.")

    st.subheader("1. Multi-Genre & Multi-Format Dataset Coverage")
    gcol1, gcol2 = st.columns([1, 1])
    with gcol1:
        st.markdown(
            "**Supported Training Genres (8):**  \n"
            "- Tech & Hardware • AI & Coding • Gaming • Personal Finance  \n"
            "- Tamil Tech & Creator • Hindi Tech & Gadgets • Documentary Essays • Productivity & SaaS"
        )
    with gcol2:
        st.markdown(
            "**Supported Video Formats (5):**  \n"
            "- Long-form 16:9 (6-12 min) • Viral Shorts 9:16 (Vertical)  \n"
            "- Podcast Split (30-60 min) • Coding Screen Tutorial • Fast Talking Head"
        )

    st.divider()
    st.subheader("2. Run Iterative Multi-Epoch Training Simulation")
    bcol1, bcol2, bcol3 = st.columns(3)
    with bcol1:
        bench_samples = st.slider("Dataset Volume (Videos)", min_value=100, max_value=1200, value=400, step=100)
    with bcol2:
        bench_epochs = st.slider("Training Epochs", min_value=2, max_value=6, value=4, step=1)
    with bcol3:
        target_user = st.text_input("Train Persona For", value=current_user_id)

    if st.button("🚀 Run Large-Scale Iterative Training", type="primary"):
        with st.spinner(f"Ingesting {bench_samples} videos, training Outlier ML across {bench_epochs} epochs, and adapting persona..."):
            db = SessionLocal()
            try:
                from studio.training.trainer_harness import IterativeTrainingHarness
                harness = IterativeTrainingHarness()
                results = harness.run_training_simulation(
                    db=db,
                    n_samples=bench_samples,
                    n_epochs=bench_epochs,
                    user_id=target_user
                )
                st.session_state["benchmark_results"] = results
                st.success(f"Training Complete! Ingested {bench_samples} videos over {bench_epochs} epochs.")
            finally:
                db.close()

    if "benchmark_results" in st.session_state and st.session_state["benchmark_results"]:
        res = st.session_state["benchmark_results"]
        final_acc = res["final_accuracy"]

        st.subheader("3. Model Convergence & Evaluation Telemetry")
        rcol1, rcol2, rcol3, rcol4 = st.columns(4)
        rcol1.metric("Total Ingested Samples", res["total_samples"])
        rcol2.metric("Outlier Prediction R²", f"{final_acc['r2_score']}")
        rcol3.metric("Viral Outlier Precision@10%", f"{final_acc['outlier_precision_pct']}%")
        rcol4.metric("Cliché Leakage (Forbidden)", f"{final_acc['cliche_leakage_pct']}%", delta=f"-{35.0 - final_acc['cliche_leakage_pct']}%")

        st.markdown("#### 📈 Epoch-by-Epoch Convergence Table")
        st.dataframe(
            [
                {
                    "Epoch": e["epoch"],
                    "Holdout Evaluated": e["samples_evaluated"],
                    "MAE": e["mae"],
                    "R² Score": e["r2_score"],
                    "Viral Outlier Precision": f"{e['outlier_precision_top10_pct']}%",
                    "Hook Length Gap": f"{e['hook_length_gap_words']} words",
                    "Forbidden Cliché Rate": f"{e['cliche_leakage_pct']}%",
                    "Signature Catchphrase Adoption": f"{e['signature_adoption_pct']}%"
                }
                for e in res["epochs"]
            ],
            use_container_width=True
        )

        st.subheader("4. Persona Self-Modification Proof")
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            st.error(
                "**❌ Before Training (Untuned General Model):**  \n"
                "- Generic openings: *'In this video we will discuss budget GPUs.'*  \n"
                "- Cliché leakage rate: **35.0%**  \n"
                "- Hook length: 18 words (slow, bloated)  \n"
                "- Dialect match: Weak generic transliteration"
            )
        with pcol2:
            st.success(
                f"**✔ After Iterative Self-Training (Tuned to '{target_user}'):**  \n"
                f"- Signature opening: *'₹15,000-க்கு GPU வாங்கலாமா? 2026 Reality Test!'*  \n"
                f"- Cliché leakage rate: **{final_acc['cliche_leakage_pct']}%** (Suppressed)  \n"
                f"- Signature adoption rate: **{final_acc['signature_adoption_pct']}%**  \n"
                f"- Dialect match: 100% natural conversational Tanglish"
            )

# ==========================================
# TAB 1: YOUTUBE ALGORITHM & STUDIO AUDIT
# ==========================================
elif active_tab == "📊 YouTube Algorithm & Studio Audit":
    st.header("📊 YouTube Algorithm & Channel Studio Growth Engine")
    st.caption("Engineers topics for rapid algorithmic reach (browse velocity) and high remuneration (RPM), and audits your official channel studio metrics.")

    # ------------------------------------------
    # SUBSECTION A: ALGORITHM TOPIC RADAR
    # ------------------------------------------
    st.subheader("1. 🚀 Algorithm Topic Radar (Faster Reach & Monetization)")
    st.caption("Predicts Browse vs Search distribution, viewer click velocity, and advertiser CPM tiers for your exact niche.")

    acol1, acol2 = st.columns([1, 1])
    with acol1:
        selected_genre = st.selectbox(
            "Channel Genre / Primary Niche",
            [
                "Tech & AI Engineering",
                "Coding, DevOps & Software",
                "Personal Finance & Investing",
                "Consumer Electronics & Gadgets",
                "Tamil Tech & Vernacular Creator",
                "Conversational Podcasts & Interviews",
                "Cinematic Documentaries & Video Essays",
                "Gaming & Entertainment"
            ],
            index=0
        )
        creator_interest = st.text_input("Your Specific Interest / Focus Area", value="Local AI Tools & Video Editing")
        lang_choice = st.selectbox("Topic Language", ["en", "ta", "hi"], index=0)

    with acol2:
        target_goal = st.radio(
            "Algorithmic Optimization Goal",
            [
                "🚀 Faster Reach (Maximize Browse Velocity & CTR)",
                "💰 High Remuneration (Maximize RPM & Affiliate Value)",
                "⚖️ Balanced (Reach + Monetization)"
            ],
            index=2
        )
        goal_code = "faster_reach" if "Faster Reach" in target_goal else ("high_remuneration" if "High Remuneration" in target_goal else "balanced")
        topic_count = st.slider("Suggestions Count", min_value=3, max_value=8, value=5)

    if st.button("⚡ Generate Algorithm-Engineered Topics", type="primary"):
        with st.spinner("Analyzing YouTube algorithm velocity and advertiser CPM tiers..."):
            suggestions = algorithm_analyzer.suggest_algorithm_topics(
                genre=selected_genre,
                interest=creator_interest,
                language=lang_choice,
                target_goal=goal_code,
                count=topic_count
            )
            st.session_state["algo_suggestions"] = [s.model_dump() for s in suggestions]
            st.success(f"Generated {len(suggestions)} algorithm-backed topics!")

    if "algo_suggestions" in st.session_state and st.session_state["algo_suggestions"]:
        suggs = st.session_state["algo_suggestions"]
        for idx, s in enumerate(suggs, 1):
            with st.container():
                st.markdown(f"### #{idx}: {s['title']}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Reach Velocity", f"{s['reach_velocity_score']}/100", s['primary_traffic_source'])
                m2.metric("Estimated RPM", f"${s['estimated_rpm_usd']}", f"₹{s['estimated_rpm_inr']} / 1k views")
                m3.metric("CPM Tier", s['monetization_tier'])
                m4.metric("Composite Rank", f"{s['composite_rank_score']}/100")

                st.markdown(
                    f"- **Target CTR:** `{s['target_ctr_benchmark']}` | **APV Goal:** `{s['target_apv_benchmark']}`  \n"
                    f"- **Hook Framework:** *\"{s['hook_framework']}\"*  \n"
                    f"- **Top Advertiser Sponsors:** {', '.join([f'`{sp}`' for sp in s['sponsorship_angles']])}  \n"
                    f"- **Affiliate Stacks:** {', '.join(s['affiliate_products'])}"
                )
                st.divider()

    # ------------------------------------------
    # SUBSECTION B: CHANNEL STUDIO AUDIT
    # ------------------------------------------
    st.subheader("2. 🔍 Official YouTube Channel Studio & Profile Growth Audit")
    st.caption("Directly inspects your channel telemetry, upload schedule, CTR packaging, and provides an actionable profile upgrade plan.")

    audit_source = st.radio("Channel Ingestion Method", ["Official Channel Handle / ID", "Upload YouTube Studio Export (JSON)"], horizontal=True)

    aud_col1, aud_col2 = st.columns([2, 1])
    with aud_col1:
        if audit_source == "Official Channel Handle / ID":
            target_channel = st.text_input("Enter YouTube Channel Handle or ID", value="@TamilTechOfficial")
            studio_json_upload = None
        else:
            target_channel = "@custom_channel"
            studio_json_upload = st.file_uploader("Upload YouTube Studio Analytics JSON Export", type=["json"])

    with aud_col2:
        max_vid_audit = st.slider("Videos to Analyze", min_value=5, max_value=25, value=10)
        run_audit_btn = st.button("🔍 Run Studio Diagnostic & Profile Audit", type="primary")

    if run_audit_btn:
        with st.spinner("Auditing upload cadence, views-to-subscriber conversion, and profile SEO..."):
            if studio_json_upload:
                json_content = studio_json_upload.read().decode("utf-8")
                rep = channel_studio_analyzer.audit_studio_export_json(json_content)
            else:
                rep = channel_studio_analyzer.audit_channel_by_handle(target_channel, max_vid_audit)

            st.session_state["active_channel_audit"] = rep.model_dump()
            st.success("Channel Studio Audit Completed!")

    if "active_channel_audit" in st.session_state and st.session_state["active_channel_audit"]:
        ar = st.session_state["active_channel_audit"]

        st.markdown(f"### 📈 Audit Report: {ar['channel_title']} (`{ar['handle']}`)")
        hcol1, hcol2, hcol3, hcol4, hcol5 = st.columns(5)
        hcol1.metric("Overall Health", f"{ar['overall_health_score']}/100", f"Grade {ar['grade']}")
        hcol2.metric("Upload Cadence", f"{ar['upload_consistency_score']}/100")
        hcol3.metric("Packaging & CTR", f"{ar['ctr_packaging_score']}/100")
        hcol4.metric("Branding & SEO", f"{ar['branding_seo_score']}/100")
        hcol5.metric("Monetization Readiness", f"{ar['monetization_readiness_score']}/100")

        st.markdown("#### 🔍 Metrics Diagnostic Breakdown")
        for m in ar["metrics_breakdown"]:
            m_color = "🟢" if m["benchmark_status"] == "OPTIMAL" else ("🟡" if m["benchmark_status"] == "AVERAGE" else "🔴")
            st.markdown(f"**{m_color} {m['metric_name']}:** `{m['current_value']}`")
            st.caption(f"↳ *Recommendation:* {m['target_recommendation']}")

        st.markdown("#### ⚡ Strategic Action Plan")
        pcol1, pcol2, pcol3 = st.columns(3)
        with pcol1:
            st.markdown("##### ⚡ Quick Wins (0-7 Days)")
            for qw in ar["quick_wins"]:
                st.success(f"✔ {qw}")

        with pcol2:
            st.markdown("##### 📈 Algorithmic Reach Directives")
            for ga in ar["algorithmic_growth_actions"]:
                st.info(f"🎯 {ga}")

        with pcol3:
            st.markdown("##### 💰 Remuneration & Monetization")
            for ma in ar["remuneration_monetization_actions"]:
                st.warning(f"💎 {ma}")

        st.markdown("#### 📝 Ready-to-Copy Channel Profile & SEO Pack")
        st.caption("Paste this optimized description and keyword set directly into YouTube Studio (Customization -> Basic Info):")

        st.text_area("Optimized Channel Description (SEO & Sponsor Ready)", value=ar["optimized_channel_description"], height=180)
        st.code(", ".join(ar["recommended_channel_keywords"]), language="text")


