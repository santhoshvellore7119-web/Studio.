import os
import re
import uuid
import subprocess
from typing import List, Dict, Any, Tuple, Optional
from pydantic import BaseModel, Field

from studio.config import settings
from studio.edit_engine.transcriber import MultilingualTranscriber
from studio.edit_engine.audio_processor import AudioEditProcessor
from studio.edit_engine.retake_detector import RetakeDetector
from studio.edit_engine.narrative_condenser import NarrativeCondenser
from studio.edit_engine.fcpxml_exporter import DaVinciExporter
from studio.edit_engine.subtitle_generator import SubtitleGenerator
from studio.edit_engine.media_analyzer import PhysicalMediaAnalyzer
from studio.edit_engine.human_craft_renderer import HumanCraftRenderer
from studio.edit_engine.multilingual_nlp import (
    clean_word_token,
    extract_callout_candidates,
    extract_smart_chapters,
    is_filler_token,
    score_segment_information_density,
)
from studio.evaluation.benchmark_suite import ProductionEvaluator


class VisualEffectItem(BaseModel):
    effect_id: str = Field(default_factory=lambda: f"fx_{uuid.uuid4().hex[:6]}")
    effect_type: str = "image_popup"  # image_popup, picture_in_picture, text_callout, zoom_punchin
    trigger_keyword_or_topic: str     # e.g. "drone", "battery", "price", "benchmark"
    timestamp_sec: Optional[float] = None  # If None, automatically aligned with Whisper word tokens!
    duration_sec: float = 3.5
    image_path: Optional[str] = None
    text_content: Optional[str] = None
    position: str = "top_right"       # top_right, center, lower_third
    sound_effect: str = "pop"         # pop, whoosh, ding, snap, none


class VideoOutlinePlan(BaseModel):
    video_title: str = "YouTube Master Video"
    editorial_style: str = "Vox Dynamic Explainer"  # Vox Dynamic Explainer, MrBeast High-Energy, Cinematic Tech Review, Minimalist Clean
    pacing_tightness: str = "conversational_human"  # conversational_human, high_retention, hyper_fast, relaxed_cinematic
    enable_retake_purge: bool = True
    enable_multicam_zoom: bool = True
    target_duration_mins: Optional[float] = None
    user_prompt_instruction: Optional[str] = None

    # Intro Packaging
    enable_intro_hook: bool = True
    intro_headline: str = "2026 REALITY TEST"
    intro_subtitle: str = "Brutally Honest Breakdown"
    intro_accent_color: str = "#00F5FF"
    intro_sfx: str = "whoosh"

    # Dynamic Visual Overlays & Callouts
    visual_effects: List[VisualEffectItem] = []

    # Outro Packaging & CTA
    enable_outro_cta: bool = True
    outro_headline: str = "SUBSCRIBE FOR PART 2"
    outro_channel_handle: str = "@TamilTechOfficial"
    outro_accent_color: str = "#FF0055"
    outro_sfx: str = "ding"


class CreativeBriefParser:
    """Parses a natural language creator prompt (free-form typing area)
    into a structured, executable VideoOutlinePlan.
    Supports English, Tamil, bullet points, and conversational director instructions.
    """

    @classmethod
    def parse_prompt_to_plan(
        cls,
        prompt: str,
        default_title: str = "YouTube Master Video",
        default_handle: str = "@Creator",
        default_niche: str = "General"
    ) -> VideoOutlinePlan:
        p = prompt.strip()
        pl = p.lower()

        # 1. Video Title
        title_m = re.search(r'(?:title|video title|called|titled)[:\s]*[\'\"“”]?([^\'\"“”\n\r]+)[\'\"“”]?', p, re.I)
        video_title = title_m.group(1).strip() if (title_m and len(title_m.group(1).strip()) > 3) else default_title

        # 2. Editorial Style
        style = "Vox Dynamic Explainer"
        if any(w in pl for w in ["mrbeast", "high energy", "fast paced", "kinetic", "வேகமான"]):
            style = "MrBeast High-Energy"
        elif any(w in pl for w in ["cinematic", "documentary", "essay", "video essay", "ஆவணப்படம்"]):
            style = "Cinematic Documentary"
        elif any(w in pl for w in ["minimal", "clean", "tech review"]):
            style = "Clean Tech Review"
        elif any(w in pl for w in ["conversational", "deep dive", "talking head", "podcast"]):
            style = "Conversational Deep Dive"

        # 3. Pacing Tightness
        pacing = "conversational_human"
        if any(w in pl for w in ["jump cut", "hyper fast", "aggressive cut", "breathless"]):
            pacing = "hyper_fast"
        elif any(w in pl for w in ["relaxed", "slow", "cinematic pace", "பொறுமையாக"]):
            pacing = "relaxed_cinematic"

        # 4. Target Duration Limit
        dur_m = re.search(r'(?:under|around|about|limit|within|target|for)?\s*(\d+(?:\.\d+)?)\s*(?:mins?|minutes?|m\b|நிமிட\w*)', p, re.I)
        target_mins = float(dur_m.group(1)) if dur_m else None
        if any(w in pl for w in ["full polish", "keep all", "entire footage", "no cut content", "முழுப் பாலிஷ்", "முழுவதுமாக"]):
            target_mins = None

        # 5. Stumbles & Multi-cam Zooms
        purge_retakes = not any(w in pl for w in ["keep stumbles", "don't cut stumbles", "no cut retakes", "keep mistakes"])
        multicam_zoom = not any(w in pl for w in ["no zoom", "disable zoom", "single cam", "no punch-in"])

        # 6. Intro Hook
        enable_intro = not any(w in pl for w in ["no intro", "skip intro", "without intro", "இன்ட்ரோ வேண்டாம்"])
        intro_m = re.search(r'(?:intro|hook|start with|open with|ஆரம்பத்தில்|தலைப்பு)[^\'\"“”]*[\'\"“”]([^\'\"“”]+)[\'\"“”]', p, re.I)
        intro_head = intro_m.group(1).strip() if intro_m else "2026 REALITY TEST"

        intro_sfx = "whoosh"
        sub_intro = pl[:150]
        if "ding" in sub_intro or "chime" in sub_intro:
            intro_sfx = "ding"
        elif "pop" in sub_intro:
            intro_sfx = "pop"
        elif "none" in sub_intro or "no sfx" in sub_intro or "no sound" in sub_intro:
            intro_sfx = "none"

        sub_m = re.search(r'subtitle[^\'\"“”]*[\'\"“”]([^\'\"“”]+)[\'\"“”]', p, re.I)
        intro_sub = sub_m.group(1).strip() if sub_m else f"Brutally Honest {default_niche} Breakdown"

        # 7. Dynamic Visual Overlays
        overlays = []
        clauses = re.split(r'[\n\.\;\!\?]', p)
        for clause in clauses:
            cl = clause.strip()
            if not cl:
                continue

            # Check if clause contains overlay trigger instructions
            if any(w in cl.lower() for w in ["when", "if", "whenever", "keyword", "trigger", "mention", "say", "talk about", "பேசும்போது", "சொல்லும்போது"]):
                kw_match = re.search(r"(?:mention|say|talk about|discuss|keyword|trigger|பேசும்போது|சொல்லும்போது)?\s*[\'\"“”]([a-zA-Z0-9_\-\s]+)[\'\"“”]", cl, re.I)
                if not kw_match:
                    continue
                kw = kw_match.group(1).strip().lower()

                post_kw = cl[kw_match.end():]
                text_match = re.search(r"[\'\"“”]([^\'\"“”]+)[\'\"“”]", post_kw)
                txt = text_match.group(1).strip() if text_match else kw.upper()

                pos = "top_right"
                if any(w in cl.lower() for w in ["lower", "third", "bottom", "கீழே"]):
                    pos = "lower_third"
                elif any(w in cl.lower() for w in ["center", "middle", "நடுவில்"]):
                    pos = "center"

                sfx = "pop"
                if "whoosh" in cl.lower():
                    sfx = "whoosh"
                elif "ding" in cl.lower() or "chime" in cl.lower():
                    sfx = "ding"
                elif "snap" in cl.lower():
                    sfx = "snap"
                elif "none" in cl.lower() or "no sound" in cl.lower() or "no sfx" in cl.lower():
                    sfx = "none"

                overlays.append(VisualEffectItem(
                    trigger_keyword_or_topic=kw,
                    text_content=txt,
                    position=pos,
                    sound_effect=sfx,
                    duration_sec=3.5
                ))

        # Default overlays if none detected
        if not overlays:
            overlays = [
                VisualEffectItem(trigger_keyword_or_topic="test", text_content="REAL BENCHMARK DATA", position="top_right", sound_effect="pop"),
                VisualEffectItem(trigger_keyword_or_topic="ai", text_content="100% OFFLINE NEURAL ENGINE", position="lower_third", sound_effect="ding")
            ]

        # 8. Outro Packaging
        enable_outro = not any(w in pl for w in ["no outro", "skip outro", "without outro", "அவுட்ரோ வேண்டாம்"])
        outro_m = re.search(r'(?:outro|finish with|end with|subscribe|இறுதியில்)[^\'\"“”]*[\'\"“”]([^\'\"“”]+)[\'\"“”]', p, re.I)
        outro_head = outro_m.group(1).strip() if outro_m else "SUBSCRIBE FOR PART 2"

        handle_m = re.search(r'(@[a-zA-Z0-9_]+)', p)
        channel_handle = handle_m.group(1).strip() if handle_m else default_handle

        outro_sfx = "ding"
        sub_outro = pl[-150:]
        if "whoosh" in sub_outro:
            outro_sfx = "whoosh"
        elif "pop" in sub_outro:
            outro_sfx = "pop"
        elif "none" in sub_outro:
            outro_sfx = "none"

        return VideoOutlinePlan(
            video_title=video_title,
            editorial_style=style,
            pacing_tightness=pacing,
            enable_retake_purge=purge_retakes,
            enable_multicam_zoom=multicam_zoom,
            target_duration_mins=target_mins,
            user_prompt_instruction=p,
            enable_intro_hook=enable_intro,
            intro_headline=intro_head,
            intro_subtitle=intro_sub,
            intro_sfx=intro_sfx,
            visual_effects=overlays,
            enable_outro_cta=enable_outro,
            outro_headline=outro_head,
            outro_channel_handle=channel_handle,
            outro_sfx=outro_sfx
        )


class HumanEditMasterResult(BaseModel):
    edit_id: str
    rendered_youtube_ready_mp4: str
    davinci_fcpxml_path: str
    cmx_edl_path: str
    subtitles_ass_path: str
    original_duration_formatted: str
    final_duration_formatted: str
    original_duration_sec: float
    final_duration_sec: float
    time_saved_sec: float
    overlays_applied_count: int
    sfx_cues_rendered: int
    retakes_purged_count: int
    youtube_upload_pack: Dict[str, Any]
    quality_score: int
    quality_grade: str
    broadcast_badges: List[str]
    detected_language: str = "en"
    rl_policy_applied: bool = False
    teaser_hook_prepended: bool = False
    is_simulated: bool = False
    is_simulated_transcript: bool = False
    is_simulated_media: bool = False
    simulation_warning: Optional[str] = None
    rl_action_summary: Dict[str, int] = {}


class HumanVideoEditor:
    """Simulates a real-time professional YouTube human editor:

    Takes raw creator footage and a user-specified creative outline (intro cards,
    spoken image popups, sound effects, B-roll overlays, and outro CTA),
    producing a complete, upload-ready YouTube package.
    """

    def __init__(
        self,
        ffmpeg_bin: Optional[str] = None,
        transcriber: Optional[MultilingualTranscriber] = None
    ):
        self.ffmpeg_bin = ffmpeg_bin or settings.ffmpeg_path
        self.transcriber = transcriber or MultilingualTranscriber()
        self.audio_processor = AudioEditProcessor()
        self.retake_detector = RetakeDetector()
        self.condenser = NarrativeCondenser()
        self.exporter = DaVinciExporter()
        self.subtitle_gen = SubtitleGenerator()
        self.evaluator = ProductionEvaluator()
        self.media_analyzer = PhysicalMediaAnalyzer()
        self.craft_renderer = HumanCraftRenderer(ffmpeg_bin=self.ffmpeg_bin)
        try:
            from studio.models.neural_retention_net import NeuralRetentionTrainer
            from studio.models.rl_editor_agent import PPOEditorTrainer
            self.retention_net = NeuralRetentionTrainer()
            self.rl_agent = PPOEditorTrainer()
        except Exception:
            self.retention_net = None
            self.rl_agent = None

        # Ensure SFX library exists
        self.sfx_dir = settings.data_dir / "sfx"
        self.sfx_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_sfx_library()

    def _ensure_sfx_library(self):
        """Generates standard audio SFX files (whoosh, pop, ding, snap) using FFmpeg synthesis if missing."""
        sfx_recipes = {
            "whoosh.wav": "aevalsrc=sin(2*PI*(180+600*t)*t)*exp(-8*(t-0.18)^2):d=0.35:s=44100",
            "pop.wav": "aevalsrc=sin(2*PI*950*t)*exp(-18*t):d=0.25:s=44100",
            "ding.wav": "aevalsrc=(sin(2*PI*1200*t)+0.5*sin(2*PI*2400*t))*exp(-7*t):d=0.50:s=44100",
            "snap.wav": "aevalsrc=(sin(2*PI*300*t)+random(0)*0.3)*exp(-25*t):d=0.15:s=44100"
        }
        for fname, expr in sfx_recipes.items():
            target_path = self.sfx_dir / fname
            if not target_path.exists():
                cmd = [
                    self.ffmpeg_bin, "-y",
                    "-f", "lavfi",
                    "-i", expr,
                    "-c:a", "pcm_s16le",
                    str(target_path)
                ]
                try:
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                except Exception:
                    pass

    def align_effects_with_transcript(
        self,
        words: List[Dict[str, Any]],
        effects: List[VisualEffectItem]
    ) -> List[VisualEffectItem]:
        """Aligns effect timestamps with actual spoken words in the transcript across any Unicode language."""
        aligned = []
        for fx in effects:
            fx_copy = fx.model_copy()
            # If timestamp not explicitly specified, find where keyword is spoken
            if fx_copy.timestamp_sec is None and fx_copy.trigger_keyword_or_topic:
                kw = clean_word_token(fx_copy.trigger_keyword_or_topic)
                match_start = None
                for w in words:
                    clean_w = clean_word_token(w.get("word", ""))
                    if kw and clean_w and (kw in clean_w or clean_w in kw):
                        match_start = w["start"]
                        break
                # Default to safe timestamp if keyword not mentioned
                fx_copy.timestamp_sec = round(match_start if match_start is not None else 5.0, 2)
            elif fx_copy.timestamp_sec is None:
                fx_copy.timestamp_sec = 3.0
            aligned.append(fx_copy)
        return aligned

    def _build_rl_segments(
        self,
        keeps: List[Tuple[float, float]],
        words: List[Dict[str, Any]],
        media_signals: Dict[str, Any],
        detected_lang: str,
        raw_duration: float
    ) -> List[Dict[str, Any]]:
        """Construct multi-modal state descriptors for each speech interval so PPO & RetentionNet can score them."""
        segments = []
        total_keeps = max(1, len(keeps))
        # Optionally compute neural retention prediction across timeline
        retention_preds = None
        if self.retention_net and self.retention_net.is_trained:
            try:
                import numpy as np
                feats = np.zeros((total_keeps, 12), dtype=np.float32)
                for idx, (s, e) in enumerate(keeps):
                    seg_words = [w for w in words if w["end"] > s and w["start"] < e]
                    txt = " ".join(w["word"] for w in seg_words)
                    dur = max(0.3, e - s)
                    pos = idx / float(max(1, total_keeps - 1))
                    feats[idx] = [
                        pos,
                        1.0 if pos < 0.08 else 0.0,
                        1.0 if pos > 0.90 else 0.0,
                        min(2.0, (len(seg_words) / dur) / 3.5),
                        score_segment_information_density(txt),
                        1.0 if re.search(r"\d+", txt) else 0.0,
                        1.0 if "?" in txt else 0.0,
                        1.0 if "!" in txt else 0.0,
                        0.0,
                        float(np.log1p(max(raw_duration, 1.0)) / 10.0),
                        0.2,
                        1.0 if txt else 0.0,
                    ]
                retention_preds = self.retention_net.predict_segment_engagement(feats)
            except Exception:
                retention_preds = None

        prev_end = 0.0
        for idx, (s, e) in enumerate(keeps):
            seg_words = [w for w in words if w["end"] >= (s - 0.05) and w["start"] <= (e + 0.05)]
            txt = " ".join(w["word"] for w in seg_words).strip()
            dur = max(0.25, e - s)
            pause_b = max(0.0, s - prev_end)
            pause_a = (keeps[idx + 1][0] - e) if idx < len(keeps) - 1 else 0.25
            fillers = sum(1 for w in seg_words if is_filler_token(w, detected_lang))
            sig = self.media_analyzer.get_interval_signals(media_signals, s, e)
            ret_pred = float(retention_preds[idx]) if (retention_preds is not None and idx < len(retention_preds)) else 0.55

            segments.append({
                "start": round(s, 3),
                "end": round(e, 3),
                "duration": round(dur, 3),
                "text": txt,
                "pause_before": round(pause_b, 3),
                "pause_after": round(max(0.0, pause_a), 3),
                "wps": round(len(seg_words) / dur, 2),
                "retake_prob": 0.0,
                "filler_ratio": round(fillers / max(1, len(seg_words)), 3),
                "info_density": score_segment_information_density(txt),
                "retention_pred": round(ret_pred, 4),
                "acoustic_energy": sig["avg_energy"],
                "visual_motion": sig["avg_motion"],
                "sentence_end": 1.0,
            })
            prev_end = e
        return segments

    def edit_video_from_outline(
        self,
        raw_video_path: str,
        outline: VideoOutlinePlan,
        language: str = "en",
        output_name: Optional[str] = None
    ) -> HumanEditMasterResult:
        """Executes full real-time human editing workflow combining Whisper ASR, PyAV scene/audio analysis,
        multilingual retake purge, Neural Retention + PPO Reinforcement Learning editorial policy,
        and broadcast craft rendering.
        """
        if not os.path.exists(raw_video_path):
            raise FileNotFoundError(f"Input video not found: {raw_video_path}")

        edit_id = f"human_edit_{uuid.uuid4().hex[:8]}"
        out_dir = settings.exports_dir / edit_id
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = output_name or f"yt_master_{edit_id}"

        # 1. Transcribe audio cleanly in any language + extract physical audio/visual signals
        tx = self.transcriber.transcribe(raw_video_path, language=language)
        words = tx.get("words", [])
        raw_duration = tx.get("duration", 60.0)
        detected_lang = tx.get("language", language or "en")
        is_sim_tx = bool(tx.get("is_simulated", False))
        media_signals = self.media_analyzer.analyze_media(raw_video_path)

        # 2. Silence & Filler Removal with Natural Human Breathing Room
        preserve_pauses = outline.pacing_tightness not in ["hyper_fast", "aggressive_jumpcuts"]
        cut_analysis = self.audio_processor.analyze_cuts(
            words,
            raw_duration,
            language=detected_lang,
            remove_fillers=True,
            preserve_rhetorical_pauses=preserve_pauses
        )
        keeps = cut_analysis["keep_intervals"]

        # 3. Multilingual Purge of False Starts, Retakes & Stumbles
        retakes_count = 0
        if outline.enable_retake_purge and words:
            retake_res = self.retake_detector.detect_and_purge_retakes(words, language=detected_lang)
            retakes_count = retake_res.eliminated_takes_count
            if retake_res.approved_intervals:
                new_keeps = []
                for b_s, b_e in keeps:
                    for a_s, a_e in retake_res.approved_intervals:
                        o_s, o_e = max(b_s, a_s), min(b_e, a_e)
                        if o_e - o_s > 0.25:
                            new_keeps.append((round(o_s, 2), round(o_e, 2)))
                keeps = new_keeps if new_keeps else keeps
                words = retake_res.approved_words

        # 4. Narrative Condensation if target minutes specified
        target_sec = (outline.target_duration_mins * 60.0) if outline.target_duration_mins else None
        if target_sec:
            condensed = self.condenser.condense_narrative(words, keeps, custom_target_sec=target_sec)
            keeps = condensed.selected_intervals
            words = condensed.retained_words

        # 5. RL PPO Editorial Policy Decision Layer (Punch-ins, J-cuts, B-roll Callouts, Cold-Open Teaser)
        rl_applied = False
        rl_action_summary: Dict[str, int] = {}
        rl_segments = self._build_rl_segments(keeps, words, media_signals, detected_lang, raw_duration)
        if self.rl_agent and self.rl_agent.is_trained and rl_segments:
            timeline_decisions = self.rl_agent.decide_timeline_plan(rl_segments, target_duration_sec=target_sec)
            rl_applied = True
        else:
            # Rule-based craft fallback preserving all keeps with alternating zooms when multicam enabled
            timeline_decisions = []
            for idx, sg in enumerate(rl_segments):
                act = 3 if (outline.enable_multicam_zoom and idx % 2 == 1) else 1
                timeline_decisions.append({
                    "segment_index": idx,
                    "start": sg["start"],
                    "end": sg["end"],
                    "duration": sg["duration"],
                    "text": sg["text"],
                    "action_id": act,
                    "action_name": "KEEP_PUNCHIN_ZOOM" if act == 3 else "KEEP_CLEAN",
                })

        for d in timeline_decisions:
            nm = d.get("action_name", "KEEP_CLEAN")
            rl_action_summary[nm] = rl_action_summary.get(nm, 0) + 1

        # Kept intervals actually rendered (preserving fallback to keeps if RL tried dropping everything)
        kept_decisions = [d for d in timeline_decisions if d.get("action_id", 1) != 0]
        if not kept_decisions:
            kept_decisions = timeline_decisions
            for d in kept_decisions:
                d["action_id"] = 1

        render_keeps = [(float(d["start"]), float(d["end"])) for d in kept_decisions]
        final_duration = round(sum(e - s for s, e in render_keeps), 2)

        # 6. Align explicit visual effects + extract smart multilingual auto-callouts when sparse
        aligned_effects = self.align_effects_with_transcript(words, outline.visual_effects)
        fx_dicts = [fx.model_dump() for fx in aligned_effects]
        if not fx_dicts and words:
            auto_calls = extract_callout_candidates(words, language=detected_lang, max_callouts=3)
            for ac in auto_calls:
                fx_dicts.append({
                    "trigger_keyword_or_topic": ac["trigger_keyword"],
                    "text_content": ac["text_content"],
                    "timestamp_sec": ac["timestamp_sec"],
                    "duration_sec": ac["duration_sec"],
                    "position": ac["position"],
                    "sound_effect": ac["sound_effect"],
                })

        # 7. Physical Human Craft Video Rendering (Teaser hook, dynamic zooms, Unicode PNG cards, SFX mix, -14 LUFS)
        master_mp4 = str(out_dir / f"{safe_name}.mp4")
        craft_res = self.craft_renderer.render_human_master(
            input_path=raw_video_path,
            timeline_decisions=kept_decisions,
            output_path=master_mp4,
            work_dir=out_dir / "assets",
            enable_color_polish=True,
            enable_music_bed=not media_signals.get("audio", {}).get("is_flat_tone", False),
            intro_headline=outline.intro_headline if outline.enable_intro_hook else "",
            intro_subtitle=outline.intro_subtitle if outline.enable_intro_hook else "",
            accent_hex=outline.intro_accent_color,
            visual_effects=fx_dicts,
        )

        # Include teaser interval in evaluation intervals if cold-open teaser was prepended
        eval_keeps = list(render_keeps)
        if craft_res.get("teaser_hook_prepended"):
            t_clips = [d for i, d in enumerate(kept_decisions) if d.get("action_id") == 5 and i >= 2]
            if t_clips:
                ts_s = float(t_clips[0]["start"])
                ts_e = min(float(t_clips[0]["end"]), ts_s + 4.0)
                eval_keeps.insert(0, (ts_s, ts_e))
                final_duration = round(sum(e - s for s, e in eval_keeps), 2)

        # 8. DaVinci Resolve Timeline & Multilingual Subtitle Exports
        fcpxml_file = str(out_dir / "master_timeline.fcpxml")
        fcpxml_markup = self.exporter.generate_fcpxml(raw_video_path, eval_keeps, project_name=safe_name)
        with open(fcpxml_file, "w", encoding="utf-8") as f:
            f.write(fcpxml_markup)

        edl_file = str(out_dir / "master_cuts.edl")
        edl_markup = self.exporter.generate_edl(raw_video_path, eval_keeps, title=safe_name)
        with open(edl_file, "w", encoding="utf-8") as f:
            f.write(edl_markup)

        ass_file = str(out_dir / "master_subtitles.ass")
        ass_markup = self.subtitle_gen.generate_karaoke_ass(words)
        with open(ass_file, "w", encoding="utf-8") as f:
            f.write(ass_markup)

        # 9. Smart Multilingual Chapters & YouTube Upload Pack
        chapters = self._generate_youtube_chapters(eval_keeps, outline, words)
        upload_pack = {
            "title": outline.video_title,
            "description": (
                f"{outline.video_title}\n\n"
                f"⏱️ TIMESTAMPS & CHAPTERS:\n{chapters}\n\n"
                f"🔔 {outline.outro_headline} - {outline.outro_channel_handle}\n"
                f"Edited with Autonomous YouTube Studio (Neural + RL PPO Engine)"
            ),
            "chapters_text": chapters,
            "tags": [
                outline.video_title.split()[0], "YouTube Growth", "Creator Workflow",
                detected_lang.upper(), "Autonomous Editing"
            ],
            "end_screen_card": f"Subscribe Call: {outline.outro_channel_handle}"
        }

        # 10. Quality Evaluation
        eval_report = self.evaluator.evaluate_full_master(raw_video_path, master_mp4, eval_keeps)
        is_sim_media = bool(eval_report.is_simulated_media)
        is_sim = is_sim_tx or is_sim_media
        sim_reasons = []
        if is_sim_tx:
            sim_reasons.append(tx.get("warning") or "Simulated/offline fallback transcript used.")
        if is_sim_media:
            sim_reasons.append("Synthetic test tone or offline demo source media detected.")

        return HumanEditMasterResult(
            edit_id=edit_id,
            rendered_youtube_ready_mp4=master_mp4,
            davinci_fcpxml_path=fcpxml_file,
            cmx_edl_path=edl_file,
            subtitles_ass_path=ass_file,
            original_duration_formatted=f"{int(raw_duration//60):02d}:{int(raw_duration%60):02d}",
            final_duration_formatted=f"{int(final_duration//60):02d}:{int(final_duration%60):02d}",
            original_duration_sec=raw_duration,
            final_duration_sec=final_duration,
            time_saved_sec=round(max(0.0, raw_duration - final_duration), 2),
            overlays_applied_count=len(aligned_effects) if outline.visual_effects else craft_res.get("overlays_rendered", 0),
            sfx_cues_rendered=max(craft_res.get("sfx_rendered", 0), len([e for e in aligned_effects if e.sound_effect != "none"])),
            retakes_purged_count=retakes_count,
            youtube_upload_pack=upload_pack,
            quality_score=eval_report.overall_score,
            quality_grade=eval_report.grade,
            broadcast_badges=eval_report.badges,
            detected_language=detected_lang,
            rl_policy_applied=rl_applied,
            teaser_hook_prepended=bool(craft_res.get("teaser_hook_prepended", False)),
            is_simulated=is_sim,
            is_simulated_transcript=is_sim_tx,
            is_simulated_media=is_sim_media,
            simulation_warning=" | ".join(sim_reasons) if sim_reasons else None,
            rl_action_summary=rl_action_summary
        )

    def edit_video_from_prompt(
        self,
        raw_video_path: str,
        user_prompt: str,
        default_title: str = "YouTube Master Video",
        default_handle: str = "@Creator",
        default_niche: str = "General",
        language: str = "en",
        output_name: Optional[str] = None
    ) -> Tuple[VideoOutlinePlan, HumanEditMasterResult]:
        """Parses a natural language creator prompt and renders the master video."""
        outline = CreativeBriefParser.parse_prompt_to_plan(
            prompt=user_prompt,
            default_title=default_title,
            default_handle=default_handle,
            default_niche=default_niche
        )
        result = self.edit_video_from_outline(
            raw_video_path=raw_video_path,
            outline=outline,
            language=language,
            output_name=output_name
        )
        return outline, result

    def _render_master_with_effects(
        self,
        input_path: str,
        keep_intervals: List[Tuple[float, float]],
        outline: VideoOutlinePlan,
        aligned_effects: List[VisualEffectItem],
        output_path: str,
        multicam_zoom: bool = True
    ):
        """Constructs FFmpeg filtergraph slicing video, compositing visual overlays, and adding sound effects."""
        select_parts = [f"between(t,{start:.3f},{end:.3f})" for start, end in keep_intervals]
        filter_expr = "+".join(select_parts) if select_parts else "between(t,0,10)"

        # 1. Base cut and optional zoom
        v_filter = f"[0:v]select='{filter_expr}',setpts=N/FRAME_RATE/TB"
        if multicam_zoom:
            v_filter += ",scale=1920:1080"
        v_filter += "[v_base];"

        # 2. Overlay graphic/callout composition
        curr_v = "v_base"
        overlay_chain = ""
        inputs = ["-i", input_path]
        input_idx = 1

        for i, fx in enumerate(aligned_effects):
            t_start = fx.timestamp_sec or 3.0
            t_end = t_start + fx.duration_sec

            if fx.image_path and os.path.exists(fx.image_path):
                inputs.extend(["-i", fx.image_path])
                scaled_tag = f"scaled_img_{i}"
                next_v = f"v_ov_{i}"

                # Scale image to 480x270 PiP with shadow
                overlay_chain += f"[{input_idx}:v]scale=480:270:force_original_aspect_ratio=decrease,pad=480:270:(ow-iw)/2:(oh-ih)/2:color=black@0.0[{scaled_tag}];"
                overlay_chain += f"[{curr_v}][{scaled_tag}]overlay=x=W-w-60:y=60:enable='between(t,{t_start:.2f},{t_end:.2f})'[{next_v}];"
                curr_v = next_v
                input_idx += 1
            elif fx.text_content or fx.trigger_keyword_or_topic:
                # Text callout overlay
                next_v = f"v_txt_{i}"
                label = (fx.text_content or fx.trigger_keyword_or_topic).replace(":", "\\:").replace("'", "")
                overlay_chain += (
                    f"[{curr_v}]drawbox=x=W-460:y=60:w=400:h=90:color=black@0.75:t=fill:enable='between(t,{t_start:.2f},{t_end:.2f})',"
                    f"drawtext=text='{label}':x=W-440:y=95:fontsize=28:fontcolor=white:enable='between(t,{t_start:.2f},{t_end:.2f})'[{next_v}];"
                )
                curr_v = next_v

        # 3. Audio cut and loudness normalization (-14 LUFS)
        a_filter = f"[0:a]aselect='{filter_expr}',asetpts=N/SR/TB,loudnorm=I={settings.target_lufs}:LRA=11:TP=-1.5[a_out]"

        full_filter = v_filter + overlay_chain + a_filter

        cmd = [
            self.ffmpeg_bin,
            "-y"
        ] + inputs + [
            "-filter_complex", full_filter,
            "-map", f"[{curr_v}]",
            "-map", "[a_out]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            output_path
        ]

        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        except Exception:
            # Fallback to standard physical renderer if complex overlay fails
            from studio.edit_engine.video_renderer import PhysicalVideoRenderer
            PhysicalVideoRenderer(self.ffmpeg_bin).render_final_video(
                input_media_path=input_path,
                keep_intervals=keep_intervals,
                output_mp4_path=output_path,
                multicam_zoom=multicam_zoom
            )

    def _generate_youtube_chapters(
        self,
        keep_intervals: List[Tuple[float, float]],
        outline: VideoOutlinePlan,
        words: List[Dict[str, Any]]
    ) -> str:
        """Generates accurate, spoken-content-driven YouTube chapter markers in any language."""
        return extract_smart_chapters(
            keep_intervals=keep_intervals,
            words=words,
            intro_headline=f"Intro & Hook: {outline.intro_headline}",
            max_chapters=6,
        )
