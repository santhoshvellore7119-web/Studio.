from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Tuple
from sqlalchemy.orm import Session
from studio.config import settings
from studio.database.session import get_db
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
from studio.edit_engine.professional_editor import ProfessionalVideoEditor
from studio.edit_engine.human_editor_engine import HumanVideoEditor, VideoOutlinePlan
from studio.security import (
    require_api_auth,
    resolve_safe_data_path,
    sanitize_output_name,
    validate_keep_intervals,
)

router = APIRouter(
    prefix="/api/editing",
    tags=["Edit Engine"],
    dependencies=[Depends(require_api_auth)],
)

transcriber = MultilingualTranscriber()
audio_processor = AudioEditProcessor()
subtitle_generator = SubtitleGenerator()
shorts_clipper = ShortsClipper()
broll_matcher = BRollMatcher()
davinci_exporter = DaVinciExporter()
template_manager = TemplateManager()
rough_cutter = RoughCutter(transcriber, broll_matcher)
feedback_engine = RoughEditFeedbackEngine()
final_assembler = FinalOutletAssembler()
media_downloader = MediaDownloader()
physical_renderer = PhysicalVideoRenderer()
production_evaluator = ProductionEvaluator()
pro_editor = ProfessionalVideoEditor()
human_editor = HumanVideoEditor()


class AnalyzeCutsRequest(BaseModel):
    audio_or_video_path: str
    language: Optional[str] = "en"
    silence_threshold_sec: float = 0.4
    remove_fillers: bool = True


class GenerateSubtitlesRequest(BaseModel):
    words: List[Dict[str, Any]]
    format: str = "ass"  # srt or ass
    font_name: str = "Montserrat"
    font_size: int = 68


class ShortsClippingRequest(BaseModel):
    words: List[Dict[str, Any]]
    top_k: int = 3


class MatchBRollRequest(BaseModel):
    cues: List[str]


class ExportDaVinciRequest(BaseModel):
    media_filepath: str
    keep_intervals: List[Tuple[float, float]]
    format: str = "fcpxml"  # fcpxml or edl
    project_name: str = "YouTube Studio Auto-Cut"


@router.post("/analyze-cuts")
def analyze_cuts(req: AnalyzeCutsRequest):
    """Transcribe and compute non-destructive silence and filler cuts."""
    try:
        safe_path = str(resolve_safe_data_path(req.audio_or_video_path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tx_res = transcriber.transcribe(safe_path, req.language)
    words = tx_res.get("words", [])
    duration = tx_res.get("duration", 10.0)

    processor = AudioEditProcessor(silence_threshold_sec=req.silence_threshold_sec)
    cuts_analysis = processor.analyze_cuts(
        words=words,
        total_duration=duration,
        language=req.language or "en",
        remove_fillers=req.remove_fillers
    )

    return {
        "transcript": tx_res["full_text"],
        "word_tokens": words,
        "cuts_analysis": cuts_analysis,
        "is_simulated": bool(tx_res.get("is_simulated", False)),
        "warning": tx_res.get("warning"),
    }


@router.post("/subtitles")
def generate_subtitles(req: GenerateSubtitlesRequest):
    """Generate SRT or ASS karaoke subtitles."""
    if req.format.lower() == "srt":
        content = subtitle_generator.generate_srt(req.words)
    else:
        content = subtitle_generator.generate_karaoke_ass(
            req.words,
            font_name=req.font_name,
            font_size=req.font_size
        )

    return {
        "format": req.format.lower(),
        "content": content
    }


@router.post("/shorts-clips")
def find_shorts_candidates(req: ShortsClippingRequest):
    """Extract viral 30-60 second standalone clips for Shorts."""
    candidates = shorts_clipper.find_shorts_candidates(req.words, req.top_k)
    return {"candidates": candidates}


@router.post("/broll-match")
def match_broll(req: MatchBRollRequest):
    """Match visual cues to stock footage catalog."""
    matches = []
    for cue in req.cues:
        stock = broll_matcher.search_stock_clips(cue, count=1)
        matches.append({
            "cue": cue,
            "matched_stock": stock[0] if stock else None
        })
    return {"matches": matches}


@router.post("/export-davinci")
def export_davinci_timeline(req: ExportDaVinciRequest):
    """Export timeline project to FCPXML or CMX 3600 EDL for DaVinci Resolve."""
    try:
        safe_media = str(resolve_safe_data_path(req.media_filepath))
        intervals = validate_keep_intervals(req.keep_intervals)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.format.lower() == "edl":
        markup = davinci_exporter.generate_edl(
            safe_media,
            intervals,
            req.project_name
        )
        extension = "edl"
    else:
        markup = davinci_exporter.generate_fcpxml(
            safe_media,
            intervals,
            req.project_name
        )
        extension = "fcpxml"

    # Save to exports directory
    export_filename = f"davinci_timeline.{extension}"
    out_file = settings.exports_dir / export_filename
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(markup)

    return {
        "status": "success",
        "format": extension,
        "file_path": str(out_file),
        "markup": markup[:500] + "... (truncated)",
        "cuts_count": len(intervals)
    }


class CreateRoughCutRequest(BaseModel):
    media_path: str
    template_id: str = "tech_review"
    language: str = "en"
    user_id: str = "default_creator"


class SubmitFeedbackRequest(BaseModel):
    rough_cut: Dict[str, Any]
    pacing_delta_sec: float = 0.0
    restored_cut_indices: List[int] = []
    broll_approvals: Dict[str, str] = {}
    subtitle_font_override: Optional[str] = None
    subtitle_color_override: Optional[str] = None


class FinalizeOutletRequest(BaseModel):
    approved_manifest: Dict[str, Any]


@router.get("/templates")
def list_video_templates():
    """List all available editing templates and style presets."""
    templates = template_manager.list_templates()
    return {"templates": [t.model_dump() for t in templates]}


@router.post("/rough-cut")
def generate_rough_cut(req: CreateRoughCutRequest):
    """Generate rough assembly from raw footage according to the specified template."""
    try:
        safe_media = str(resolve_safe_data_path(req.media_path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    template = template_manager.get_template(req.template_id)
    manifest = rough_cutter.create_rough_cut(
        media_path=safe_media,
        template=template,
        language=req.language,
        user_id=req.user_id
    )
    return manifest


@router.post("/submit-feedback")
def apply_rough_cut_feedback(req: SubmitFeedbackRequest, db: Session = Depends(get_db)):
    """Apply creator review decisions, update cut timings, and adjust user profile."""
    feedback_dict = {
        "pacing_delta_sec": req.pacing_delta_sec,
        "restored_cut_indices": req.restored_cut_indices,
        "broll_approvals": req.broll_approvals,
        "subtitle_font_override": req.subtitle_font_override,
        "subtitle_color_override": req.subtitle_color_override
    }
    approved = feedback_engine.apply_user_feedback(
        rough_cut=req.rough_cut,
        feedback=feedback_dict,
        db=db
    )
    return approved


@router.post("/finalize")
def assemble_final_outlet(req: FinalizeOutletRequest):
    """Assemble final master DaVinci project, EDL, Subtitles, and YouTube chapters."""
    outlet = final_assembler.assemble_final_outlet(req.approved_manifest)
    return outlet


class DownloadSourceRequest(BaseModel):
    url_or_id: str
    output_name: Optional[str] = None


class PhysicalRenderRequest(BaseModel):
    input_media_path: str
    keep_intervals: List[Tuple[float, float]]
    output_name: Optional[str] = None
    target_lufs: float = -14.0
    aspect_ratio: str = "16:9"


class EvaluateMasterRequest(BaseModel):
    original_path: str
    rendered_path: str
    keep_intervals: List[Tuple[float, float]]


@router.post("/download-source")
def download_source_media(req: DownloadSourceRequest):
    """Download video and extract 16kHz audio stream from online platforms or curated samples."""
    try:
        res = media_downloader.download_media(req.url_or_id, req.output_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return res


@router.post("/render-physical")
def render_physical_video(req: PhysicalRenderRequest):
    """Execute FFmpeg to physically cut and render the master MP4 with -14 LUFS audio."""
    try:
        safe_input = str(resolve_safe_data_path(req.input_media_path))
        safe_out_name = sanitize_output_name(req.output_name, default_prefix="master_render")
        intervals = validate_keep_intervals(req.keep_intervals)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    out_path = str(settings.exports_dir / f"{safe_out_name}.mp4")
    res = physical_renderer.render_final_video(
        input_media_path=safe_input,
        keep_intervals=intervals,
        output_mp4_path=out_path,
        target_lufs=req.target_lufs,
        aspect_ratio=req.aspect_ratio
    )
    return res


@router.post("/evaluate-master")
def evaluate_master_production(req: EvaluateMasterRequest):
    """Evaluate master MP4 against YouTube broadcast loudness (EBU R128) and stream integrity."""
    try:
        safe_orig = str(resolve_safe_data_path(req.original_path))
        safe_rendered = str(resolve_safe_data_path(req.rendered_path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    report = production_evaluator.evaluate_full_master(
        original_path=safe_orig,
        rendered_path=safe_rendered,
        keep_intervals=req.keep_intervals
    )
    return report.model_dump()


class ProfessionalEditRequest(BaseModel):
    raw_video_path: str
    target_preset: str = "punchy_retention"  # punchy_retention, balanced_deepdive, ultra_longform, viral_short
    custom_target_mins: Optional[float] = None
    enable_retake_purge: bool = True
    enable_multicam_zoom: bool = True
    output_name: Optional[str] = None
    language: str = "en"


@router.post("/pro-edit")
def process_professional_edit(req: ProfessionalEditRequest):
    """Transform 15-30 min raw footage into concise, professional master with retakes purged and multi-cam zooms."""
    try:
        safe_raw = str(resolve_safe_data_path(req.raw_video_path))
        safe_out = (
            sanitize_output_name(req.output_name, default_prefix="pro_master")
            if req.output_name is not None
            else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = pro_editor.process_raw_longform_video(
        raw_video_path=safe_raw,
        target_preset=req.target_preset,
        custom_target_mins=req.custom_target_mins,
        enable_retake_purge=req.enable_retake_purge,
        enable_multicam_zoom=req.enable_multicam_zoom,
        output_name=safe_out,
        language=req.language
    )
    return result.model_dump()


class HumanEditRequest(BaseModel):
    raw_video_path: str
    outline: VideoOutlinePlan
    language: str = "en"
    output_name: Optional[str] = None


@router.post("/human-edit")
def process_human_edit(req: HumanEditRequest):
    """Real-time YouTube human editor simulation: edits raw footage according to creative outline, effects, spoken overlays, and outro CTA."""
    try:
        safe_raw = str(resolve_safe_data_path(req.raw_video_path))
        safe_out = (
            sanitize_output_name(req.output_name, default_prefix="human_master")
            if req.output_name is not None
            else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = human_editor.edit_video_from_outline(
        raw_video_path=safe_raw,
        outline=req.outline,
        language=req.language,
        output_name=safe_out
    )
    return result.model_dump()



