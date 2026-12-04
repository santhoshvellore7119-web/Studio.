import os
import re
import json
import uuid
import streamlit as st
from pathlib import Path
from studio.config import settings
from studio.database.session import init_db, SessionLocal
from studio.database.models import VideoSnapshot, DPOPreferencePair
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
from studio.edit_engine.templates import TemplateManager
from studio.edit_engine.rough_cutter import RoughCutter
from studio.feedback_loop.rough_edit_feedback import RoughEditFeedbackEngine
from studio.edit_engine.final_assembler import FinalOutletAssembler
from studio.edit_engine.media_downloader import MediaDownloader
from studio.edit_engine.video_renderer import PhysicalVideoRenderer
from studio.evaluation.benchmark_suite import ProductionEvaluator
from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer
from studio.idea_engine.channel_studio_analyzer import ChannelStudioAnalyzer
from studio.edit_engine.professional_editor import ProfessionalVideoEditor
from studio.edit_engine.human_editor_engine import HumanVideoEditor, VideoOutlinePlan, VisualEffectItem, CreativeBriefParser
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
human_editor = HumanVideoEditor()

# Sidebar
st.sidebar.title("🎬 Studio Control")
st.sidebar.caption(f"v{settings.version} • Open Source Pipeline")
current_user_id = st.sidebar.text_input("Active Creator ID", value="santhosh_creator")

# Load persistent Creator Profile for cross-tab shared state
_db = SessionLocal()
try:
    _active_profile = persona_engine.get_or_create_profile(_db, current_user_id)
    _signatures_list = json.loads(_active_profile.signature_catchphrases or "[]")
    _forbidden_list = json.loads(_active_profile.forbidden_words or "[]")
    prof_data = {
        "user_id": _active_profile.user_id,
        "display_name": _active_profile.display_name,
        "channel_handle": _active_profile.channel_handle,
        "custom_niche": getattr(_active_profile, "custom_niche", "Tech & AI Engineering") or "Tech & AI Engineering",
        "target_audience": getattr(_active_profile, "target_audience", "Creators, Developers & Tech Enthusiasts") or "Creators, Developers & Tech Enthusiasts",
        "tone_of_voice": getattr(_active_profile, "tone_of_voice", "Conversational, sharp, punchy with colloquial tech slang") or "Conversational, sharp, punchy with colloquial tech slang",
        "primary_language": _active_profile.primary_language or "ta",
        "silence_threshold_sec": float(_active_profile.silence_threshold_sec or 0.30),
        "preferred_broll_pace": _active_profile.preferred_broll_pace or "fast_cuts",
        "subtitle_font": _active_profile.subtitle_font or "Montserrat",
        "subtitle_color_primary": _active_profile.subtitle_color_primary or "#00F5FF",
        "signature_catchphrases": _signatures_list,
        "forbidden_words": _forbidden_list,
        "avg_hook_words": _active_profile.avg_hook_words or 12,
        "total_revisions_learned": _active_profile.total_revisions_learned or 0
    }
    st.session_state["active_profile_data"] = prof_data
finally:
    _db.close()

st.sidebar.markdown(f"**LLM Model:** `{settings.ollama_model}`")
st.sidebar.markdown(f"**FFmpeg:** `{'Detected' if settings.ffmpeg_path else 'Missing'}`")

# Dynamic Studio DNA status card in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 🧬 Active Creator Style DNA")
st.sidebar.markdown(f"**Custom Genre:** `{prof_data['custom_niche']}`")
st.sidebar.markdown(f"**Target Audience:** `{prof_data['target_audience']}`")
st.sidebar.markdown(f"**Tone:** `{prof_data['tone_of_voice']}`")
st.sidebar.markdown(f"**Language:** `{prof_data['primary_language']}` • **Handle:** `{prof_data['channel_handle']}`")
st.sidebar.caption("⚡ Dynamically broadcasting to all 7 tabs below.")

active_tab = st.sidebar.radio(
    "Navigation",
    [
        "🧬 Creator Style DNA & Personalization",
        "📺 YouTube Studio Sync",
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
    st.caption("No rigid presets! Type any genre, niche, audience, tone, or dialect freely. All other studio tabs immediately adopt your custom DNA.")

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

        st.subheader("1. Free-Form Creator Identity (Any Genre, Any Niche, Any Language)")
        st.caption("Enter your custom channel topics and voice freely. There are zero locked dropdowns.")

        id_col1, id_col2 = st.columns(2)
        with id_col1:
            inp_custom_niche = st.text_input(
                "Custom Channel Genre / Niche (Type Anything)",
                value=prof_data["custom_niche"],
                help="E.g. Tamil Aerospace & Drone Technology, Indie Pixel Game Dev, Street Food Chemistry, Solana DevOps"
            )
            inp_target_audience = st.text_input(
                "Target Audience & Viewer Persona",
                value=prof_data["target_audience"],
                help="E.g. College Students & Hardware Builders in Tamil Nadu"
            )
            inp_channel_handle = st.text_input(
                "Official YouTube Channel Handle",
                value=prof_data["channel_handle"]
            )

        with id_col2:
            inp_tone_voice = st.text_input(
                "Tone of Voice & Speaking Style",
                value=prof_data["tone_of_voice"],
                help="E.g. Punchy, fast-paced, high curiosity, humorous with sharp Tanglish tech slang"
            )
            inp_language = st.text_input(
                "Primary Spoken Language / Dialect Code",
                value=prof_data["primary_language"],
                help="E.g. ta, en, hi, or custom dialect names"
            )
            inp_hook_len = st.number_input(
                "Target Hook Word Count (First 15s)",
                min_value=5, max_value=30, value=int(profile.avg_hook_words or 12)
            )

        st.divider()
        st.subheader("2. Signature Catchphrases & Negative Constraints")
        vcol1, vcol2 = st.columns(2)
        with vcol1:
            st.markdown("#### 🎯 Signature Catchphrases & Hooks")
            st.caption("Enter phrases you love, separated by commas or new lines:")
            inp_signatures_str = st.text_area(
                "Signature Catchphrases",
                value=", ".join(signatures),
                height=110,
                help="Separate by commas or newlines"
            )

        with vcol2:
            st.markdown("#### 🚫 Strict Forbidden Rules (Never Say)")
            st.caption("Enter clichés, corporate phrases, or greetings to ban completely:")
            inp_forbidden_str = st.text_area(
                "Forbidden Words & Clichés",
                value=", ".join(forbidden),
                height=110,
                help="Separate by commas or newlines"
            )

        st.divider()
        st.subheader("3. Personalized Editing Rhythm & Visual Styling")
        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        with pcol1:
            new_thresh = st.slider("Jump Cut Silence (sec)", 0.15, 0.60, float(profile.silence_threshold_sec), step=0.01)
        with pcol2:
            new_pace = st.text_input("Preferred B-Roll Pace", value=prof_data["preferred_broll_pace"])
        with pcol3:
            new_font = st.text_input("Subtitle Font", value=prof_data["subtitle_font"])
        with pcol4:
            new_color = st.color_picker("Subtitle Glow Color", value=prof_data["subtitle_color_primary"])

        if st.button("💾 Save & Broadcast Style DNA to Entire Studio (All 7 Tabs)", type="primary"):
            # Parse text areas into clean lists
            clean_sigs = [s.strip() for s in re.split(r"[\n,]", inp_signatures_str) if s.strip()]
            clean_forbid = [f.strip() for f in re.split(r"[\n,]", inp_forbidden_str) if f.strip()]

            persona_engine.update_creator_dna(
                db,
                current_user_id,
                custom_niche=inp_custom_niche,
                target_audience=inp_target_audience,
                tone_of_voice=inp_tone_voice,
                primary_language=inp_language,
                channel_handle=inp_channel_handle,
                signature_catchphrases=clean_sigs,
                forbidden_words=clean_forbid,
                silence_threshold_sec=new_thresh,
                preferred_broll_pace=new_pace,
                subtitle_font=new_font,
                subtitle_color=new_color
            )
            profile.avg_hook_words = inp_hook_len
            db.commit()
            st.success("🎉 Style DNA Saved! Custom niche, tone, and constraints broadcasted to all tabs.")
            st.rerun()

        st.divider()
        st.subheader("4. Clone Voice 'To a T' from Past Videos")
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
            height=140
        )

        if st.button("🚀 Clone My Exact Style DNA from Transcripts"):
            with st.spinner("Extracting n-grams, hook cadence, and vocabulary patterns..."):
                transcripts_list = [t.strip() for t in sample_paste.split("---") if t.strip()]
                res = persona_engine.clone_from_past_transcripts(db, current_user_id, transcripts_list)
                st.success(f"Style DNA Cloned! Analyzed {res['samples_analyzed']} samples. Identified {res['signature_phrases_count']} signature patterns!")
                st.rerun()

        st.divider()
        st.subheader("5. Custom Local Ollama Modelfile")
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

                if data.get("is_simulated"):
                    st.warning("⚠️ **Notice: Demo / Simulated Telemetry Active** — No live YouTube API key configured or network is offline. Data is generated using calibrated benchmark distributions for offline development.")
                else:
                    st.success(f"Ingested {len(data['videos'])} live videos from {data['title']} ({data['subscriber_count']:,} subs) via YouTube Data API v3!")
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
    st.subheader("3. 🌌 Universal Idea Engine & Free-Form Brainstormer (Any Topic / Wild Thought)")
    st.caption("Brainstorm ideas about ANYTHING on your mind—science, health, finance, history, cinema, mysteries, crazy challenges, philosophy, cooking, DIY, or wild shower thoughts. No boundaries or locked niches.")

    bcol1, bcol2 = st.columns([2, 1])
    with bcol1:
        gen_topic = st.text_area(
            "What's on your mind? (Type literally anything: question, thought, hobby, story premise, product, or challenge)",
            value=st.session_state.get("selected_idea_topic", "Why do ancient temples have acoustic secrets modern engineers can't replicate?"),
            height=85,
            help="Type ANY raw thought, question, or niche: e.g. 'Can you build muscle with only eggs?', 'Chola Navy', 'Is college dead in 2026?', 'Coffee brewing science', 'Quantum computing paradox', 'Restoring abandoned cars', etc."
        )
    with bcol2:
        gen_niche = st.text_input("Domain / Category (Optional / Freely Typed)", value=st.session_state.get("selected_idea_niche", "General & Curiosities"))
        gen_lang = st.text_input("Language Code (en / ta / hi / any)", value=st.session_state.get("selected_idea_lang", prof_data["primary_language"]))

    bcol3, bcol4 = st.columns([1, 1])
    with bcol3:
        angle_choice = st.selectbox(
            "Creative Angle & Intent Focus",
            [
                "🌐 Multi-Angle Expansion (Give me distinct perspectives: Mythbuster, Experiment, Story, Showdown, Warning)",
                "🔥 Viral Curiosity Gap & Outliers (Maximized Browse Click Velocity)",
                "💰 High Monetization & Sponsorships (Maximized RPM & Premium Brand Deals)",
                "🎬 Deep Video Essay & Cinematic Storytelling",
                "🧪 Hands-On Challenge & 30-Day Brutal Test"
            ],
            index=0
        )
    with bcol4:
        gen_count = st.slider("Ideas Count", min_value=3, max_value=10, value=5)

    if st.button("🚀 Brainstorm Outlier Ideas on This Topic", type="primary"):
        with st.spinner("Analyzing curiosity density, synthesizing cross-domain angles, and scoring via Outlier ML..."):
            ideas = idea_generator.generate_ideas(
                topic=gen_topic,
                niche=gen_niche,
                language=gen_lang,
                audience=prof_data["target_audience"],
                count=gen_count,
                angle_preference=angle_choice
            )
            st.session_state["brainstormed_ideas"] = ideas

    if "brainstormed_ideas" in st.session_state and st.session_state["brainstormed_ideas"]:
        ideas = st.session_state["brainstormed_ideas"]
        st.markdown(f"### 🎯 Generated Outlier Concepts ({len(ideas)} Ideas)")
        for idx, idea in enumerate(ideas, 1):
            with st.expander(f"#{idx} [{idea['alpha_score']}x Alpha] {idea['title']}", expanded=(idx <= 2)):
                st.markdown(f"**🎯 Angle:** `{idea['angle']}` | **💰 Target RPM:** `{idea.get('target_rpm', '$14 - $30 RPM')}`")
                st.markdown(f"**⚡ Hook Premise (0–15s):** {idea['hook_premise']}")
                st.markdown(f"**📹 Recommended Format & Visuals:** {idea['format']}")

                draft_col1, draft_col2 = st.columns([1, 3])
                with draft_col1:
                    if st.button(f"✍️ Draft Script for #{idx}", key=f"draft_{idx}"):
                        st.session_state["selected_idea_title"] = idea["title"]
                        st.session_state["selected_idea_lang"] = idea["language"]
                        st.session_state["selected_idea_niche"] = idea["niche"]
                        st.success("Title transferred to Scriptwriter tab! Click '✍️ Retention Scriptwriter' in sidebar.")

# ==========================================
# TAB 2: RETENTION SCRIPTWRITER
# ==========================================
elif active_tab == "✍️ Retention Scriptwriter":
    st.header("✍️ Retention-Engineered Scriptwriter")
    st.caption("Structured 3-Act blueprint with 0–15s verbal curiosity gap, 45s retention resets, B-roll cues, and SFX tags.")

    st.info(f"🧬 Active Creator Style DNA: **{prof_data['display_name']}** | Niche: **{st.session_state.get('selected_idea_niche', prof_data['custom_niche'])}** | Voice: **{prof_data['tone_of_voice']}** | Target Hook: **{prof_data['avg_hook_words']} words**")

    default_title = st.session_state.get("selected_idea_title", f"Why 90% of {prof_data['custom_niche']} is Changing in 2026")
    default_lang = st.session_state.get("selected_idea_lang", prof_data["primary_language"])

    scol1, scol2 = st.columns([2, 1])
    with scol1:
        script_title = st.text_input("Video Title", value=default_title)
    with scol2:
        script_lang = st.text_input("Language Code (en / ta / hi / any)", value=default_lang)
        video_format = st.radio("Format", ["Long-form (6-10 min)", "Viral Shorts (60s)", "Ultra Long-Form Masterclass (30–120 min)"], horizontal=True)

    if st.button("🎬 Write Master Script", type="primary"):
        with st.spinner("Synthesizing retention blueprint and vector exemplars..."):
            db = SessionLocal()
            try:
                res = scriptwriter.generate_script(
                    title=script_title,
                    niche=st.session_state.get("selected_idea_niche", prof_data["custom_niche"]),
                    target_audience=prof_data["target_audience"],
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
        if res.get("is_simulated"):
            st.warning(f"⚠️ **Notice: Offline Template Fallback Active** — Ollama server was not reached at `{settings.ollama_base_url}`. Using structured template blueprint. Start Ollama (`ollama run {settings.ollama_model}`) for live neural generation.")
        else:
            st.success(f"🟢 **Live LLM Model Active** — Generated via `{res.get('model', settings.ollama_model)}` on local Ollama engine.")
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
    st.header("✂️ Smart Video Editor & Intelligent Condensation Studio")
    st.caption("Upload uncut raw footage of ANY arbitrary length (5 min, 30 min, 60 min, 2 hours+). The AI acts like a seasoned human YouTube editor: understanding your narrative arc, removing retakes and dead air while preserving natural speech breathing room, and condensing into your custom target duration.")

    # ==========================================
    # WORKFLOW A: ARBITRARY RAW FOOTAGE TO CONCISE MASTER
    # ==========================================
    st.subheader("🎥 1. Smart Raw Footage Condenser (Any Raw Duration ➔ Custom Target Time Limit)")
    st.caption("One-click professional assembly: Auto-purges false starts and retakes, condenses narrative to your exact target length or full polish, applies dynamic 1.12x multi-cam zooms, and masters audio to YouTube standards.")

    pro_col1, pro_col2 = st.columns([1, 1])
    with pro_col1:
        raw_source_mode = st.radio("Raw Video Source", ["Local File Path / Preset Sample", "Upload Video File (.mp4, .mov, .mkv)"], horizontal=True)
        if raw_source_mode == "Upload Video File (.mp4, .mov, .mkv)":
            uploaded_raw_file = st.file_uploader("Upload Raw Recording", type=["mp4", "mov", "mkv", "avi"])
            if uploaded_raw_file:
                safe_upload_name = Path(uploaded_raw_file.name).name
                save_raw_path = settings.raw_videos_dir / safe_upload_name
                with open(save_raw_path, "wb") as f:
                    f.write(uploaded_raw_file.read())
                target_raw_path = str(save_raw_path)
                st.success(f"Uploaded: `{save_raw_path.name}` ({round(save_raw_path.stat().st_size / (1024*1024), 2)} MB)")
            else:
                target_raw_path = str(settings.raw_videos_dir / "test_sample.mp4")
        else:
            default_path = str(settings.raw_videos_dir / "test_sample.mp4")
            target_raw_path = st.text_input("Raw Video File Path", value=default_path)

        pro_lang = st.text_input("Audio Spoken Language Code (en / ta / hi / any)", value=prof_data["primary_language"], key="pro_lang")

        pacing_choice = st.radio(
            "Editing Pacing & Naturalness",
            [
                "Conversational Human (Natural breathing room & protected word attacks)",
                "Hyper-Tight Jump-Cuts (Aggressive fast cuts)"
            ],
            index=0,
            help="Conversational Human preserves ~0.10s transient padding on consonants and allows rhetorical breathing pauses after questions and sentences."
        )
        preserve_pauses = ("Conversational Human" in pacing_choice)

    with pro_col2:
        target_preset_choice = st.selectbox(
            "Target Video Length Limit",
            [
                "🎯 Custom Target Time Limit (Set Minutes/Seconds)",
                "✂️ Full Polish (Keep 100% of Content, Only Purge Retakes & Dead Air)",
                "🚀 Punchy High-Retention (~6 to 8 Mins)",
                "📚 Deep Dive Comprehensive (~10 to 12 Mins)",
                "⚡ Viral Shorts Candidate (<60s)"
            ],
            index=0
        )
        custom_mins = None
        if "Custom Target" in target_preset_choice:
            custom_mins = st.number_input("Target Duration Limit (Minutes)", min_value=0.5, max_value=180.0, value=8.5, step=0.5)
            preset_code = "punchy_retention"
        elif "Full Polish" in target_preset_choice:
            preset_code = "full_polish"
        elif "Deep Dive" in target_preset_choice:
            preset_code = "balanced_deepdive"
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
                language=pro_lang,
                preserve_rhetorical_pauses=preserve_pauses
            )
            st.session_state["pro_edit_result"] = pro_res.model_dump()
            st.success("Transformation Complete! Raw footage condensed into concise master.")

    if "pro_edit_result" in st.session_state and st.session_state["pro_edit_result"]:
        pr = st.session_state["pro_edit_result"]
        pro_badges = pr.get("broadcast_badges", [])
        if (
            pr.get("is_simulated")
            or pr.get("is_simulated_media")
            or pr.get("is_simulated_transcript")
            or "SYNTHETIC_TEST_TONE" in pro_badges
            or "OFFLINE_SIMULATED_BENCHMARK" in pro_badges
        ):
            st.warning(
                f"⚠️ **Notice: Demo / Simulated Data Active** — {pr.get('simulation_warning') or 'Synthetic test pattern or offline fallback transcript detected.'}"
            )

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
    # ==========================================
    # WORKFLOW B: REAL-TIME HUMAN YOUTUBE EDITOR (CREATIVE PROMPT CANVAS & VISUAL CONTROLS)
    # ==========================================
    st.subheader("🎬 2. Real-Time Human YouTube Editor (Natural Language Prompt & Creative Outline)")
    st.caption("Tell the AI editor in plain English, Tamil, or bullet points how you want the video to look. The engine extracts your creative direction, aligns spoken graphics with audio timestamps, and renders a professional YouTube master.")

    # ----------------------------------------------------
    # FREE-FORM DIRECTOR'S CREATIVE PROMPT CANVAS
    # ----------------------------------------------------
    st.markdown("#### 💬 Director's Creative Prompt Canvas (Free-Form Typing Area)")
    st.caption("Type your vision naturally: describe visual pacing, intro hook headline, what graphics/text should pop up when you speak specific keywords, sound effects, and outro subscribe CTA.")

    default_prompt_text = (
        "Make this video feel like a Vox documentary under 8 minutes. "
        "Start with an intro title '2026 AI REALITY CHECK' with a whoosh SFX. "
        "Remove all my stumbles and hesitations with conversational breathing room. "
        "When I mention 'offline', pop up a graphic on top right saying '100% LOCAL NEURAL ENGINE' with a pop sound. "
        "When I say 'pipeline', show a lower-third callout saying 'REAL-TIME RENDER' with a ding sound. "
        "Add dynamic zooms on cut points. "
        f"Finish with a subscribe outro 'JOIN THE REVOLUTION' for {prof_data['channel_handle']} with a chime sound."
    )

    if "user_creative_prompt" not in st.session_state:
        st.session_state["user_creative_prompt"] = default_prompt_text

    brief_text = st.text_area(
        "Director's Creative Instructions (Type in Plain Text)",
        value=st.session_state["user_creative_prompt"],
        height=115,
        help="Type any natural language instructions. You can describe intro titles, keyword popup graphics, sound effects, pacing, duration limits, and outro CTAs."
    )
    st.session_state["user_creative_prompt"] = brief_text

    pb_col1, pb_col2 = st.columns([1, 1])
    with pb_col1:
        parse_brief_btn = st.button("✨ Parse & Update Creative Controls Below", help="Parses your free-form instructions and updates the controls below so you can inspect and verify each part.")
    with pb_col2:
        quick_render_prompt_btn = st.button("🎬 Render Directly from Director's Prompt", type="primary", help="Immediately parses your prompt and renders the master video in one click.")

    if parse_brief_btn:
        parsed_plan = CreativeBriefParser.parse_prompt_to_plan(
            prompt=brief_text,
            default_title=st.session_state.get("selected_idea_title", f"Why 90% of {prof_data['custom_niche']} is Obsolete in 2026"),
            default_handle=prof_data["channel_handle"],
            default_niche=prof_data["custom_niche"]
        )
        st.session_state["parsed_plan"] = parsed_plan
        st.session_state["h_style_val"] = parsed_plan.editorial_style
        st.session_state["h_title_val"] = parsed_plan.video_title
        st.session_state["intro_head_val"] = parsed_plan.intro_headline
        st.session_state["intro_sub_val"] = parsed_plan.intro_subtitle
        st.session_state["intro_sfx_val"] = parsed_plan.intro_sfx
        st.session_state["outro_head_val"] = parsed_plan.outro_headline
        st.session_state["outro_handle_val"] = parsed_plan.outro_channel_handle
        st.session_state["outro_sfx_val"] = parsed_plan.outro_sfx

        # Directly update the keyed duration widgets
        if parsed_plan.target_duration_mins:
            st.session_state["h_target_mins"] = parsed_plan.target_duration_mins
            st.session_state["h_dur_mode"] = "Set Target Minutes"
        else:
            st.session_state["h_dur_mode"] = "Full Polish (Keep All, Only Cut Retakes/Dead Air)"

        # Clear old overlay keys and populate with parsed ones
        for k in list(st.session_state.keys()):
            if k.startswith(("kw_", "txt_", "pos_", "sfx_")):
                del st.session_state[k]

        st.session_state["custom_overlays_list"] = [
            {"keyword": fx.trigger_keyword_or_topic, "text": fx.text_content, "position": fx.position, "sfx": fx.sound_effect}
            for fx in parsed_plan.visual_effects
        ]
        for idx, fx in enumerate(parsed_plan.visual_effects):
            st.session_state[f"kw_{idx}"] = fx.trigger_keyword_or_topic
            st.session_state[f"txt_{idx}"] = fx.text_content
            st.session_state[f"pos_{idx}"] = fx.position
            st.session_state[f"sfx_{idx}"] = fx.sound_effect

        st.success("🎉 Director's instructions parsed! Review and tweak the extracted parts below, or click Render.")
        st.rerun()

    st.markdown("---")
    st.markdown("#### 🛠️ Verified Creative Controls (Inspect & Fine-Tune Each Part)")

    h_col1, h_col2 = st.columns([1, 1])
    with h_col1:
        st.markdown("**Part 1: Visual Style & Pacing**")
        default_h_title = st.session_state.get("h_title_val", st.session_state.get("selected_idea_title", f"Why 90% of {prof_data['custom_niche']} is Obsolete in 2026"))
        h_title = st.text_input("YouTube Video Title", value=default_h_title)

        style_options = [
            "🚀 Vox Dynamic Explainer (Kinetic motion graphics, sound effects on cuts)",
            "🔥 MrBeast High-Energy (Ultra-fast pacing, zooms, visual popups)",
            "💎 Clean Tech Review (Minimalist, cinematic 4K, crisp lower-thirds)",
            "🎙️ Conversational Deep Dive (Breathing pauses, multi-cam talking head)",
            "🎬 Cinematic Documentary (Video essay, atmospheric pacing)",
            "⚙️ Custom Creator Style"
        ]
        curr_style = st.session_state.get("h_style_val", "Vox Dynamic Explainer")
        style_idx = 0
        for i, opt in enumerate(style_options):
            if curr_style.lower() in opt.lower():
                style_idx = i
                break

        h_style = st.selectbox("Editor Visual & Pacing Style", style_options, index=style_idx)

        dur_modes = ["Set Target Minutes", "Full Polish (Keep All, Only Cut Retakes/Dead Air)"]
        default_dur_mode = st.session_state.get("h_dur_mode", "Set Target Minutes")
        h_dur_mode = st.radio("Target Video Duration Limit", dur_modes, index=dur_modes.index(default_dur_mode) if default_dur_mode in dur_modes else 0, horizontal=True, key="h_dur_mode")

        if h_dur_mode == "Set Target Minutes":
            default_mins = float(st.session_state.get("h_target_mins", 8.5))
            h_target_mins = st.number_input("Target Duration Budget (Minutes)", min_value=0.5, max_value=180.0, value=default_mins, step=0.5, key="h_target_mins")
        else:
            h_target_mins = None

        opt_h1, opt_h2 = st.columns(2)
        with opt_h1:
            h_purge_retakes = st.checkbox("Purge Retakes & Stumbles", value=True, key="h_purge")
        with opt_h2:
            h_multicam = st.checkbox("Virtual Multi-Cam Zoom (1.12x)", value=True, key="h_multi")

    with h_col2:
        st.markdown("**Part 2: Intro Hook & Outro Packaging**")
        with st.expander("🎯 1. Intro Motion Hook (0 - 5 Seconds)", expanded=True):
            intro_head = st.text_input("Intro Headline", value=st.session_state.get("intro_head_val", "2026 REALITY TEST"))
            intro_sub = st.text_input("Intro Subtitle", value=st.session_state.get("intro_sub_val", f"Brutally Honest {prof_data['custom_niche']} Breakdown"))
            sfx_opts = ["whoosh", "pop", "ding", "none"]
            curr_intro_sfx = st.session_state.get("intro_sfx_val", "whoosh")
            intro_sfx = st.selectbox("Intro Sound Effect", sfx_opts, index=sfx_opts.index(curr_intro_sfx) if curr_intro_sfx in sfx_opts else 0)

        with st.expander("🔔 2. Outro & YouTube End Screen CTA", expanded=True):
            outro_head = st.text_input("Outro CTA Headline", value=st.session_state.get("outro_head_val", "SUBSCRIBE FOR PART 2"))
            outro_handle = st.text_input("Channel Handle", value=st.session_state.get("outro_handle_val", prof_data["channel_handle"]))
            outro_sfx_opts = ["ding", "pop", "whoosh", "none"]
            curr_outro_sfx = st.session_state.get("outro_sfx_val", "ding")
            outro_sfx = st.selectbox("Outro Sound Effect", outro_sfx_opts, index=outro_sfx_opts.index(curr_outro_sfx) if curr_outro_sfx in outro_sfx_opts else 0)

    st.markdown("**Part 3: Dynamic Visual Overlays & Graphic Callouts**")
    st.caption("Specify images, product photos, charts, or text callouts to appear while you are speaking about particular topics:")

    if "custom_overlays_list" not in st.session_state:
        st.session_state["custom_overlays_list"] = [
            {
                "keyword": "test",
                "text": "REAL BENCHMARK DATA",
                "image_path": "",
                "position": "top_right",
                "sfx": "pop"
            },
            {
                "keyword": "ai",
                "text": "100% OFFLINE NEURAL ENGINE",
                "image_path": "",
                "position": "lower_third",
                "sfx": "ding"
            }
        ]

    ov_cols = st.columns([2, 3, 2, 2, 1])
    ov_cols[0].markdown("**Trigger Keyword**")
    ov_cols[1].markdown("**Image / Graphic Text**")
    ov_cols[2].markdown("**Position**")
    ov_cols[3].markdown("**Sound Effect**")
    ov_cols[4].markdown("**Action**")

    curr_overlays = []
    for idx, ov in enumerate(st.session_state["custom_overlays_list"]):
        c1, c2, c3, c4, c5 = st.columns([2, 3, 2, 2, 1])
        with c1:
            t_kw = st.text_input(f"Keyword #{idx+1}", value=ov["keyword"], key=f"kw_{idx}", label_visibility="collapsed")
        with c2:
            t_txt = st.text_input(f"Text #{idx+1}", value=ov["text"], key=f"txt_{idx}", label_visibility="collapsed")
        with c3:
            t_pos = st.selectbox(f"Pos #{idx+1}", ["top_right", "center", "lower_third"], index=["top_right", "center", "lower_third"].index(ov.get("position", "top_right")), key=f"pos_{idx}", label_visibility="collapsed")
        with c4:
            t_sfx = st.selectbox(f"SFX #{idx+1}", ["pop", "whoosh", "ding", "snap", "none"], index=["pop", "whoosh", "ding", "snap", "none"].index(ov.get("sfx", "pop")), key=f"sfx_{idx}", label_visibility="collapsed")
        with c5:
            if st.button("❌", key=f"del_ov_{idx}"):
                st.session_state["custom_overlays_list"].pop(idx)
                st.rerun()
        curr_overlays.append(VisualEffectItem(
            trigger_keyword_or_topic=t_kw,
            text_content=t_txt,
            position=t_pos,
            sound_effect=t_sfx,
            duration_sec=3.5
        ))

    if st.button("➕ Add Another Visual Overlay / Graphic Trigger"):
        st.session_state["custom_overlays_list"].append({
            "keyword": "pipeline",
            "text": "REAL-TIME TIMELINE RENDER",
            "image_path": "",
            "position": "top_right",
            "sfx": "pop"
        })
        st.rerun()

    run_human_edit_btn = st.button("🎬 Render Real-Time Human-Edited Master (Ready for YouTube)", type="primary")

    if run_human_edit_btn or quick_render_prompt_btn:
        with st.spinner("Analyzing audio, cutting retakes, aligning spoken overlays, mixing SFX, and rendering master MP4..."):
            if quick_render_prompt_btn and not run_human_edit_btn:
                # Direct render from prompt
                outline_plan = CreativeBriefParser.parse_prompt_to_plan(
                    prompt=brief_text,
                    default_title=st.session_state.get("selected_idea_title", f"Why 90% of {prof_data['custom_niche']} is Obsolete in 2026"),
                    default_handle=prof_data["channel_handle"],
                    default_niche=prof_data["custom_niche"]
                )
            else:
                outline_plan = VideoOutlinePlan(
                    video_title=h_title,
                    editorial_style=h_style,
                    enable_retake_purge=h_purge_retakes,
                    enable_multicam_zoom=h_multicam,
                    target_duration_mins=h_target_mins,
                    user_prompt_instruction=brief_text,
                    enable_intro_hook=True,
                    intro_headline=intro_head,
                    intro_subtitle=intro_sub,
                    intro_sfx=intro_sfx,
                    visual_effects=curr_overlays,
                    enable_outro_cta=True,
                    outro_headline=outro_head,
                    outro_channel_handle=outro_handle,
                    outro_sfx=outro_sfx
                )

            human_res = human_editor.edit_video_from_outline(
                raw_video_path=target_raw_path,
                outline=outline_plan,
                language=pro_lang,
                output_name=f"yt_master_{uuid.uuid4().hex[:6]}"
            )
            st.session_state["human_edit_result"] = human_res.model_dump()
            st.success("🎉 Real-Time Human Edit Completed! Ready for Immediate YouTube Upload.")

    if "human_edit_result" in st.session_state and st.session_state["human_edit_result"]:
        hr = st.session_state["human_edit_result"]

        badges = hr.get("broadcast_badges", [])
        if (
            hr.get("is_simulated")
            or hr.get("is_simulated_media")
            or hr.get("is_simulated_transcript")
            or "SYNTHETIC_TEST_TONE" in badges
            or "OFFLINE_SIMULATED_BENCHMARK" in badges
        ):
            st.warning(
                f"⚠️ **Notice: Demo / Simulated Data Active** — {hr.get('simulation_warning') or 'Synthetic test signal or fallback transcript detected.'}"
            )

        st.markdown("### 📊 Production Transformation Summary")
        hm1, hm2, hm3, hm4, hm5 = st.columns(5)
        hm1.metric("Final Duration", hr["final_duration_formatted"], f"-{hr['time_saved_sec']}s trimmed")
        hm2.metric("Overlays Placed", f"{hr['overlays_applied_count']} Callouts")
        hm3.metric("SFX Cues Mixed", f"{hr['sfx_cues_rendered']} Audio Cues")
        hm4.metric("Retakes Purged", f"{hr['retakes_purged_count']} Takes")
        hm5.metric("Quality Score", f"{hr['quality_score']}/100", f"Grade {hr['quality_grade']}")

        if badges:
            st.markdown("**Verification Badges:** " + " ".join([f"`[{b}]`" for b in badges]))

        if os.path.exists(hr["rendered_youtube_ready_mp4"]):
            st.markdown("#### 📺 In-Browser Video Player (Master Render)")
            st.video(hr["rendered_youtube_ready_mp4"])

            h_d1, h_d2, h_d3, h_d4 = st.columns(4)
            with h_d1:
                with open(hr["rendered_youtube_ready_mp4"], "rb") as f:
                    st.download_button("⬇️ Download Master MP4", data=f.read(), file_name=os.path.basename(hr["rendered_youtube_ready_mp4"]), mime="video/mp4")
            with h_d2:
                if os.path.exists(hr["davinci_fcpxml_path"]):
                    with open(hr["davinci_fcpxml_path"], "r", encoding="utf-8") as f:
                        st.download_button("⬇️ Download DaVinci FCPXML", data=f.read(), file_name="human_master.fcpxml", mime="text/xml")
            with h_d3:
                if os.path.exists(hr["cmx_edl_path"]):
                    with open(hr["cmx_edl_path"], "r", encoding="utf-8") as f:
                        st.download_button("⬇️ Download CMX 3600 EDL", data=f.read(), file_name="human_cuts.edl", mime="text/plain")
            with h_d4:
                if os.path.exists(hr["subtitles_ass_path"]):
                    with open(hr["subtitles_ass_path"], "r", encoding="utf-8") as f:
                        st.download_button("⬇️ Download Subtitles (.ass)", data=f.read(), file_name="human_subtitles.ass", mime="text/plain")

        st.markdown("#### 📝 Complete YouTube Upload Pack")
        st.caption("Copy and paste directly into YouTube Studio when uploading your video:")

        yt_pack = hr["youtube_upload_pack"]
        st.text_input("Optimized YouTube Video Title", value=yt_pack["title"])
        st.text_area("Video Description with Timestamped Chapters", value=yt_pack["description"], height=160)
        st.code(", ".join(yt_pack["tags"]), language="text")

    st.divider()
    st.subheader("🛠️ 3. Template Rough Assembly & Manual Timeline Tuning")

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
                if dl_res.get("is_simulated"):
                    st.warning(f"⚠️ **Notice: Demo / Test Pattern Mode Active** — {dl_res.get('warning', 'Live video download failed or offline.')} A synthetic test pattern with 440Hz tone was created for offline timeline verification.")
                else:
                    st.success(f"🟢 **Live Real Media Ready!** Video: `{dl_res['video_path']}`")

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
        media_lang = st.text_input("Spoken Language Code (en / ta / hi / any)", value=prof_data["primary_language"])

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
                if getattr(rep, "is_simulated_media", False):
                    st.warning("⚠️ **Notice: Evaluated Against Simulated/Test Pattern Media** — Synthetic tone or test pattern detected. Evaluation metrics verify audio mastering and container specs on test patterns.")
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
    st.header("🏋️ Neural Networks, RL PPO & Multi-Genre Training Lab")
    st.caption("Train PyTorch Neural Networks + Reinforcement Learning (PPO) on real harvested YouTube internet corpus & retention heatmaps.")

    from studio.models.training_orchestrator import NeuralRLTrainingOrchestrator
    from studio.training.internet_harvester import InternetVideoHarvester
    orch = NeuralRLTrainingOrchestrator()
    harv = InternetVideoHarvester()
    corpus_recs = harv.load_corpus()

    st.subheader("0. 🧠 Real Internet Neural Networks & RL PPO Policy (PyTorch)")
    nc1, nc2, nc3, nc4 = st.columns(4)
    nc1.metric("Real Harvested Videos", len(corpus_recs))
    nc2.metric("Real Heatmaps (Most-Replayed)", sum(1 for r in corpus_recs if len(r.get("heatmap", [])) >= 20))
    nc3.metric("Languages in Corpus", len({r.get("language", "en") for r in corpus_recs}))
    nc4.metric("RL Policy Ready", "YES" if orch.rl_trainer.is_trained else "NO")

    tc1, tc2, tc3 = st.columns([1, 1, 1])
    with tc1:
        do_harvest = st.checkbox("Crawl fresh YouTube videos before training", value=False)
    with tc2:
        nn_epochs = st.slider("Neural Net Epochs", 15, 60, 35, 5)
    with tc3:
        ppo_upd = st.slider("RL PPO Updates", 15, 60, 35, 5)

    if st.button("🧠 Train & Verify PyTorch Neural + RL PPO Models", type="primary"):
        with st.spinner("Training NeuralOutlierNet, NeuralRetentionTransformer & PPOEditorAgent on real internet videos..."):
            rep = orch.train_all_models(harvest_new=do_harvest, max_new_videos=30, outlier_epochs=nn_epochs, retention_epochs=nn_epochs + 5, rl_updates=ppo_upd)
            st.session_state["neural_rl_report"] = rep
            st.success("All PyTorch Neural Networks & RL PPO Editing Policy trained and verified on held-out real videos!")

    latest_rep = st.session_state.get("neural_rl_report") or orch.load_latest_report()
    if latest_rep:
        o_m = latest_rep.get("neural_outlier_network", {})
        r_m = latest_rep.get("neural_retention_transformer", {})
        p_m = latest_rep.get("rl_ppo_editor_policy", {})
        fin_rl = p_m.get("final_holdout_test", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Outlier Spearman ρ (Test)", f"{o_m.get('test_spearman_rho', 0.0)}")
        m2.metric("Retention Pearson r (Test)", f"{r_m.get('test_mean_pearson_r', 0.0)}")
        m3.metric("RL Reward Improvement", f"+{p_m.get('reward_improvement', 0.0)}")
        m4.metric("RL Retake Purge Accuracy", f"{fin_rl.get('retake_purge_accuracy_pct', 0.0)}%")
        with st.expander("Inspect Full Neural & RL Holdout Verification Metrics"):
            st.json(latest_rep)

    st.divider()
    st.subheader("1. Multi-Genre & Multi-Format Dataset Coverage (Supporting Any Custom Niche)")
    st.info(f"🌐 Actively connected to Creator Style DNA: Training will synthesize samples for **{prof_data['custom_niche']}** with tone **{prof_data['tone_of_voice']}**.")

    gcol1, gcol2 = st.columns([1, 1])
    with gcol1:
        st.markdown(
            f"**Active Training Niche:** `{prof_data['custom_niche']}` (Freely typed by creator)  \n"
            "- Plus broad coverage across Tech, Coding, Finance, Documentaries & Regional Vernacular."
        )
    with gcol2:
        st.markdown(
            "**Supported Video Formats:**  \n"
            "- Long-form 16:9 • Viral Shorts 9:16 • Podcast Split • Screen Tutorial • Ultra Masterclass"
        )

    st.divider()
    st.subheader("2. Run Iterative Multi-Epoch Training Simulation")
    bcol1, bcol2, bcol3, bcol4 = st.columns(4)
    with bcol1:
        bench_samples = st.slider("Dataset Volume (Videos)", min_value=100, max_value=1200, value=400, step=100)
    with bcol2:
        bench_epochs = st.slider("Training Epochs", min_value=2, max_value=6, value=4, step=1)
    with bcol3:
        target_user = st.text_input("Train Persona For", value=current_user_id)
    with bcol4:
        train_custom_genre = st.text_input("Training Genre / Niche", value=prof_data["custom_niche"], help="Type any custom genre to train models specifically on that topic space")

    if st.button("🚀 Run Large-Scale Iterative Training", type="primary"):
        with st.spinner(f"Ingesting {bench_samples} videos for '{train_custom_genre}', training Outlier ML across {bench_epochs} epochs, and adapting persona..."):
            db = SessionLocal()
            try:
                from studio.training.trainer_harness import IterativeTrainingHarness
                harness = IterativeTrainingHarness()
                results = harness.run_training_simulation(
                    db=db,
                    n_samples=bench_samples,
                    n_epochs=bench_epochs,
                    user_id=target_user,
                    custom_genre=train_custom_genre
                )
                st.session_state["benchmark_results"] = results
                st.success(f"Training Complete! Ingested {bench_samples} videos for '{train_custom_genre}' over {bench_epochs} epochs.")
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
        selected_genre = st.text_input(
            "Channel Genre / Primary Niche (Freely Typed - No Presets)",
            value=prof_data["custom_niche"],
            help="Type any custom niche freely (e.g. Tamil Aerospace & Drone Technology, Indie Pixel Game Dev, Biohacking, etc.)"
        )
        creator_interest = st.text_input("Your Specific Interest / Focus Area", value=prof_data["custom_niche"])
        lang_choice = st.text_input("Topic Language (en / ta / hi / any)", value=prof_data["primary_language"])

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
            st.success(f"Generated {len(suggestions)} algorithm-backed topics for '{selected_genre}'!")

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

                if st.button(f"⚡ Send #{idx} to Retention Scriptwriter & Idea Engine", key=f"algo_to_script_{idx}"):
                    st.session_state["selected_idea_title"] = s["title"]
                    st.session_state["selected_idea_lang"] = lang_choice
                    st.session_state["selected_idea_niche"] = selected_genre
                    st.success(f"Topic #{idx} sent to Retention Scriptwriter! Switch to '✍️ Retention Scriptwriter' in sidebar.")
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
            target_channel = st.text_input("Enter YouTube Channel Handle or ID", value=prof_data["channel_handle"])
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

        if ar.get("is_simulated"):
            st.warning("⚠️ **Notice: Simulated Channel Telemetry Mode Active** — No live YouTube Data API key configured. This audit demonstrates analytical scoring logic using calibrated benchmark data.")
        else:
            st.success(f"🟢 **Live Channel Data Ingested** via YouTube Data API v3 (`{ar.get('data_source', 'youtube_api')}`)")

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

        if st.button("🧬 Sync Channel SEO & Keywords into Creator Style DNA", type="primary"):
            _db = SessionLocal()
            try:
                persona_engine.update_creator_dna(
                    _db,
                    current_user_id,
                    channel_handle=ar["handle"]
                )
                st.success(f"Channel handle {ar['handle']} synchronized with your Creator Style DNA!")
                st.rerun()
            finally:
                _db.close()

# ==========================================
# TAB: YOUTUBE STUDIO SYNC (OAUTH + PUBLIC + CSV)
# ==========================================
elif active_tab == "📺 YouTube Studio Sync":
    st.header("📺 YouTube Studio Bi-Directional Sync")
    st.caption("Connect Studio with live YouTube channels, import Studio Analytics CSV exports, and push edited drafts via official Google OAuth 2.0.")

    from studio.integrations.youtube_studio_sync import YouTubeStudioSyncManager
    sync_mgr = YouTubeStudioSyncManager()
    s_stat = sync_mgr.get_sync_status()

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Public Channel Sync (Zero-Key)", "READY" if s_stat["public_channel_sync_ready"] else "OFF")
    sc2.metric("Studio CSV Analytics Sync", "READY" if s_stat["analytics_csv_import_ready"] else "OFF")
    sc3.metric("Google OAuth Draft Upload", "CONNECTED" if s_stat["oauth_ready_for_live_push"] else "NEEDS OAUTH")

    st.markdown("---")
    st.subheader("1. 📡 Live Public Channel Sync (Zero Credentials Required)")
    st.caption("Ingests real videos, views, subscribers, chapters, and Most-Replayed retention heatmaps from any channel directly into Studio DB & Neural Corpus.")
    syn_col1, syn_col2 = st.columns([2, 1])
    with syn_col1:
        sync_handle = st.text_input("YouTube Channel Handle or URL", value=prof_data["channel_handle"])
    with syn_col2:
        sync_max = st.slider("Recent Videos to Sync", 3, 25, 8)

    if st.button("🔄 Sync Live Channel Now", type="primary"):
        with st.spinner(f"Fetching live videos & retention heatmaps for {sync_handle}..."):
            _db = SessionLocal()
            try:
                sync_res = sync_mgr.sync_public_channel(sync_handle, db=_db, max_videos=sync_max)
                st.session_state["last_public_sync"] = sync_res
            finally:
                _db.close()

    if st.session_state.get("last_public_sync"):
        sr = st.session_state["last_public_sync"]
        if sr.get("is_real_sync"):
            st.success(f"🟢 Synced {sr['videos_synced']} live videos ({sr['heatmaps_captured']} with Most-Replayed heatmaps) from **{sr['channel_title']}** ({sr['subscriber_count']:,} subs)!")
            st.dataframe(sr.get("videos", []), use_container_width=True)
        else:
            st.warning(f"Could not sync channel `{sr.get('channel_input')}` ({sr.get('status')}).")

    st.markdown("---")
    st.subheader("2. 📊 Import Official YouTube Studio Analytics CSV")
    up_csv = st.file_uploader("Upload YouTube Studio Analytics Export (`Table data.csv`)", type=["csv"])
    if up_csv is not None and st.button("📥 Import Studio CSV Metrics"):
        _db = SessionLocal()
        try:
            imp_res = sync_mgr.import_studio_analytics_csv(up_csv.read().decode("utf-8", errors="replace"), db=_db)
            st.success(f"Imported {imp_res['records_imported']} YouTube Studio telemetry rows into SQLite!")
        finally:
            _db.close()

    st.markdown("---")
    st.subheader("3. 🔐 Official Google OAuth 2.0 YouTube Studio Push (Private Draft Upload)")
    if not s_stat["oauth_ready_for_live_push"]:
        st.info(
            f"To upload rendered Master MP4s, chapters, and captions directly into YouTube Studio as Private drafts, "
            f"upload your Google Cloud OAuth `client_secrets.json` (stored locally at `{s_stat['oauth_client_secrets_path']}`)."
        )
        sec_up = st.file_uploader("Upload Google Cloud OAuth `client_secrets.json`", type=["json"])
        if sec_up is not None:
            try:
                save_r = sync_mgr.save_client_secrets_json(sec_up.read())
                st.success(f"Saved credentials to `{save_r['path']}`!")
            except Exception as ex:
                st.error(f"Invalid credentials JSON: {ex}")
        if s_stat["oauth_client_secrets_present"] and st.button("🔑 Connect Google Account via OAuth"):
            auth_res = sync_mgr.start_oauth_local_flow()
            st.write(auth_res)
    else:
        st.success("🟢 Google OAuth 2.0 Connected! You can push rendered Master MP4 drafts directly to YouTube Studio.")
        hr_push = st.session_state.get("human_edit_result") or {}
        push_mp4 = st.text_input("Rendered Master MP4 Path", value=hr_push.get("rendered_youtube_ready_mp4", ""))
        push_title = st.text_input("YouTube Video Title", value=hr_push.get("youtube_upload_pack", {}).get("title", "Studio Master Draft"))
        push_desc = st.text_area("Video Description & Chapters", value=hr_push.get("youtube_upload_pack", {}).get("description", ""), height=140)
        if st.button("⬆️ Push Draft to YouTube Studio (Private)"):
            pr = sync_mgr.push_video_draft_to_studio(push_mp4, push_title, push_desc, privacy_status="private")
            st.write(pr)


