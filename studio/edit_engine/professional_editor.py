import os
import uuid
from typing import List, Tuple, Optional
from pydantic import BaseModel

from studio.config import settings
from studio.edit_engine.transcriber import MultilingualTranscriber
from studio.edit_engine.audio_processor import AudioEditProcessor
from studio.edit_engine.retake_detector import RetakeDetector
from studio.edit_engine.narrative_condenser import NarrativeCondenser
from studio.edit_engine.video_renderer import PhysicalVideoRenderer
from studio.edit_engine.fcpxml_exporter import DaVinciExporter
from studio.edit_engine.subtitle_generator import SubtitleGenerator
from studio.evaluation.benchmark_suite import ProductionEvaluator


class ProfessionalEditResult(BaseModel):
    edit_id: str
    original_video_path: str
    rendered_master_mp4: str
    davinci_fcpxml_path: str
    cmx_edl_path: str
    subtitles_ass_path: str

    # Timing & Condensation
    original_duration_formatted: str
    final_duration_formatted: str
    original_duration_sec: float
    final_duration_sec: float
    time_trimmed_sec: float
    condensation_pct: float

    # Professional Editing Stats
    retakes_purged_count: int
    retakes_time_saved_sec: float
    silence_time_saved_sec: float
    multicam_punchins_count: int
    kept_cuts_count: int

    # Quality Verification
    overall_quality_score: int
    quality_grade: str
    integrated_lufs: float
    true_peak_dbfs: float
    broadcast_badges: List[str]
    narrative_summary: str
    is_simulated: bool = False
    is_simulated_transcript: bool = False
    is_simulated_media: bool = False
    simulation_warning: Optional[str] = None


class ProfessionalVideoEditor:
    """Takes arbitrary duration raw footage (5 mins to 2+ hours) with stumbles, retakes, and dead air
    and compiles a concise, punchy, professional YouTube master video according to user target duration.
    """

    def __init__(
        self,
        transcriber: Optional[MultilingualTranscriber] = None,
        renderer: Optional[PhysicalVideoRenderer] = None,
        evaluator: Optional[ProductionEvaluator] = None,
        silence_threshold_sec: float = 0.40,
        lead_in_padding: float = 0.08,
        tail_out_padding: float = 0.12
    ):
        self.transcriber = transcriber or MultilingualTranscriber()
        self.audio_processor = AudioEditProcessor(
            silence_threshold_sec=silence_threshold_sec,
            lead_in_padding=lead_in_padding,
            tail_out_padding=tail_out_padding
        )
        self.retake_detector = RetakeDetector()
        self.narrative_condenser = NarrativeCondenser()
        self.renderer = renderer or PhysicalVideoRenderer()
        self.exporter = DaVinciExporter()
        self.subtitle_gen = SubtitleGenerator()
        self.evaluator = evaluator or ProductionEvaluator()

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Formats seconds into MM:SS format."""
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"

    def process_raw_longform_video(
        self,
        raw_video_path: str,
        target_preset: str = "punchy_retention",
        custom_target_mins: Optional[float] = None,
        enable_retake_purge: bool = True,
        enable_multicam_zoom: bool = True,
        output_name: Optional[str] = None,
        language: str = "en",
        preserve_rhetorical_pauses: bool = True
    ) -> ProfessionalEditResult:
        """End-to-end transformation of arbitrary raw footage into a concise, professional master."""
        if not os.path.exists(raw_video_path):
            raise FileNotFoundError(f"Raw video file not found: {raw_video_path}")

        edit_id = f"pro_{uuid.uuid4().hex[:8]}"
        out_name = output_name or f"master_{edit_id}"
        out_dir = settings.exports_dir / edit_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Transcribe audio to word-level timestamps
        tx = self.transcriber.transcribe(raw_video_path, language=language)
        words = tx.get("words", [])
        raw_duration = tx.get("duration", 60.0)
        is_sim_tx = bool(tx.get("is_simulated", False))

        # 2. Stage A: Silence & Filler Removal with Human Breathing Room Protection
        cut_analysis = self.audio_processor.analyze_cuts(
            words=words,
            total_duration=raw_duration,
            language=language,
            remove_fillers=True,
            preserve_rhetorical_pauses=preserve_rhetorical_pauses
        )
        silence_saved = cut_analysis.get("saved_time_sec", 0.0)
        curr_keeps = cut_analysis["keep_intervals"]

        # 3. Stage B: False Starts & Retake Elimination
        retake_saved = 0.0
        retakes_count = 0
        if enable_retake_purge and words:
            retake_res = self.retake_detector.detect_and_purge_retakes(words, language=language)
            retakes_count = retake_res.eliminated_takes_count
            retake_saved = retake_res.time_saved_sec

            # Intersect keep intervals with approved retake intervals
            if retake_res.approved_intervals:
                curr_keeps = self._intersect_intervals(curr_keeps, retake_res.approved_intervals)
                words = retake_res.approved_words

        # 4. Stage C: Narrative Condensation to Target Duration
        custom_sec = (custom_target_mins * 60.0) if custom_target_mins else None
        condensed = self.narrative_condenser.condense_narrative(
            words=words,
            keep_intervals=curr_keeps,
            target_preset=target_preset,
            custom_target_sec=custom_sec
        )
        final_keeps = condensed.selected_intervals
        final_words = condensed.retained_words
        final_duration = condensed.final_duration_sec

        # 5. Stage D: Physical Video Rendering with Multi-Cam Punch-Ins & -14 LUFS Mastering
        master_mp4 = str(out_dir / f"{out_name}.mp4")
        self.renderer.render_final_video(
            input_media_path=raw_video_path,
            keep_intervals=final_keeps,
            output_mp4_path=master_mp4,
            target_lufs=settings.target_lufs,
            multicam_zoom=enable_multicam_zoom
        )

        # 6. Stage E: DaVinci Resolve Timeline & Subtitle Exports
        fcpxml_file = str(out_dir / "master_timeline.fcpxml")
        fcpxml_markup = self.exporter.generate_fcpxml(raw_video_path, final_keeps, project_name=out_name)
        with open(fcpxml_file, "w", encoding="utf-8") as f:
            f.write(fcpxml_markup)

        edl_file = str(out_dir / "master_cuts.edl")
        edl_markup = self.exporter.generate_edl(raw_video_path, final_keeps, title=out_name)
        with open(edl_file, "w", encoding="utf-8") as f:
            f.write(edl_markup)

        ass_file = str(out_dir / "master_subtitles.ass")
        ass_markup = self.subtitle_gen.generate_karaoke_ass(final_words)
        with open(ass_file, "w", encoding="utf-8") as f:
            f.write(ass_markup)

        # 7. Stage F: Broadcast Evaluation
        eval_report = self.evaluator.evaluate_full_master(
            original_path=raw_video_path,
            rendered_path=master_mp4,
            keep_intervals=final_keeps
        )

        trimmed_sec = round(raw_duration - final_duration, 2)
        compression_pct = round((trimmed_sec / raw_duration) * 100, 1) if raw_duration > 0 else 0.0
        punchins = len(final_keeps) // 2 if enable_multicam_zoom else 0

        is_sim_media = bool(eval_report.is_simulated_media)
        is_sim = is_sim_tx or is_sim_media
        sim_reasons = []
        if is_sim_tx:
            sim_reasons.append(tx.get("warning") or "Simulated/offline fallback transcript used.")
        if is_sim_media:
            sim_reasons.append("Synthetic test tone or offline demo source media detected.")

        return ProfessionalEditResult(
            edit_id=edit_id,
            original_video_path=raw_video_path,
            rendered_master_mp4=master_mp4,
            davinci_fcpxml_path=fcpxml_file,
            cmx_edl_path=edl_file,
            subtitles_ass_path=ass_file,
            original_duration_formatted=self._format_time(raw_duration),
            final_duration_formatted=self._format_time(final_duration),
            original_duration_sec=raw_duration,
            final_duration_sec=final_duration,
            time_trimmed_sec=trimmed_sec,
            condensation_pct=compression_pct,
            retakes_purged_count=retakes_count,
            retakes_time_saved_sec=retake_saved,
            silence_time_saved_sec=silence_saved,
            multicam_punchins_count=punchins,
            kept_cuts_count=len(final_keeps),
            overall_quality_score=eval_report.overall_score,
            quality_grade=eval_report.grade,
            integrated_lufs=eval_report.loudness.integrated_lufs,
            true_peak_dbfs=eval_report.loudness.true_peak_dbfs,
            broadcast_badges=eval_report.badges,
            narrative_summary=condensed.narrative_summary,
            is_simulated=is_sim,
            is_simulated_transcript=is_sim_tx,
            is_simulated_media=is_sim_media,
            simulation_warning=" | ".join(sim_reasons) if sim_reasons else None,
        )

    def _intersect_intervals(
        self,
        base_intervals: List[Tuple[float, float]],
        filter_intervals: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """Intersects silence-trimmed keep intervals with retake-approved intervals."""
        res = []
        for b_start, b_end in base_intervals:
            for f_start, f_end in filter_intervals:
                overlap_start = max(b_start, f_start)
                overlap_end = min(b_end, f_end)
                if overlap_end - overlap_start > 0.25:
                    res.append((round(overlap_start, 2), round(overlap_end, 2)))
        return res
