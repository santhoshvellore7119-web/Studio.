import os
import pytest
from pathlib import Path

from studio.edit_engine.audio_processor import AudioEditProcessor
from studio.edit_engine.narrative_condenser import NarrativeCondenser
from studio.edit_engine.retake_detector import RetakeDetector
from studio.edit_engine.human_editor_engine import HumanVideoEditor, VideoOutlinePlan, VisualEffectItem, HumanEditMasterResult
from studio.edit_engine.professional_editor import ProfessionalVideoEditor
from studio.edit_engine.media_downloader import MediaDownloader


# =========================================================================
# 1. Arbitrary Raw Duration Condensation & Custom Target Budgets
# =========================================================================

def test_condenser_arbitrary_large_durations():
    """Verify narrative condenser scales from 15m, 35m, up to 60m raw footage

    into arbitrary creator-defined target durations (5m, 8.5m, 12m).
    """
    condenser = NarrativeCondenser()

    # Case A: 15-Minute Raw (900s) -> 5-Minute Custom Target (300s)
    # Generate 45 thought-blocks of 20 seconds each
    intervals_15m = [(float(i * 20), float((i + 1) * 20)) for i in range(45)]
    words_15m = [
        {"word": "Hook" if i == 0 else ("benchmark result" if i % 4 == 0 else "explanation"), 
         "start": float(i * 20 + 1), "end": float(i * 20 + 18)}
        for i in range(45)
    ]
    report_5m = condenser.condense_narrative(
        words=words_15m,
        keep_intervals=intervals_15m,
        custom_target_sec=300.0  # 5 minutes
    )
    assert report_5m.final_duration_sec <= 300.0 * 1.05
    assert report_5m.final_duration_sec >= 200.0
    # Must preserve the opening hook
    assert report_5m.selected_intervals[0][0] == 0.0

    # Case B: 35-Minute Raw (2100s) -> 8.5-Minute Custom Target (510s)
    intervals_35m = [(float(i * 30), float((i + 1) * 30)) for i in range(70)]
    words_35m = [
        {"word": "Hook" if i == 0 else ("proof solution fix" if i % 5 == 0 else "talking"),
         "start": float(i * 30 + 1), "end": float(i * 30 + 28)}
        for i in range(70)
    ]
    report_8_5m = condenser.condense_narrative(
        words=words_35m,
        keep_intervals=intervals_35m,
        custom_target_sec=510.0  # 8.5 minutes
    )
    assert report_8_5m.final_duration_sec <= 510.0 * 1.05
    assert report_8_5m.final_duration_sec >= 400.0
    assert report_8_5m.compression_ratio_pct > 70.0

    # Case C: 60-Minute Raw (3600s) -> 12-Minute Custom Target (720s)
    intervals_60m = [(float(i * 30), float((i + 1) * 30)) for i in range(120)]
    words_60m = [
        {"word": "Hook" if i == 0 else ("tested performance verdict" if i % 6 == 0 else "content"),
         "start": float(i * 30 + 1), "end": float(i * 30 + 28)}
        for i in range(120)
    ]
    report_12m = condenser.condense_narrative(
        words=words_60m,
        keep_intervals=intervals_60m,
        custom_target_sec=720.0  # 12 minutes
    )
    assert report_12m.final_duration_sec <= 720.0 * 1.05
    assert report_12m.final_duration_sec >= 600.0
    assert report_12m.compression_ratio_pct > 75.0


def test_condenser_full_polish_preset():
    """Verify Full Polish preset preserves 100% of narrative intervals without discarding."""
    condenser = NarrativeCondenser()
    intervals = [(float(i * 15), float((i + 1) * 15)) for i in range(30)]  # 450s total
    words = [{"word": "important content", "start": float(i * 15 + 1), "end": float(i * 15 + 14)} for i in range(30)]

    report = condenser.condense_narrative(
        words=words,
        keep_intervals=intervals,
        target_preset="full_polish"
    )
    assert report.final_duration_sec == 450.0
    assert report.kept_segments_count == 30
    assert report.discarded_segments_count == 0
    assert report.compression_ratio_pct == 0.0


# =========================================================================
# 2. Human Breathing Room & Protected Word Transients
# =========================================================================

def test_audio_processor_speech_transient_protection():
    """Verify that speech attack consonants and trailing decay are safely buffered."""
    proc = AudioEditProcessor(
        silence_threshold_sec=0.40,
        lead_in_padding=0.08,
        tail_out_padding=0.12
    )
    words = [
        {"word": "First", "start": 1.00, "end": 1.50},
        # Gap of 0.80s (silence cut expected)
        {"word": "second", "start": 2.30, "end": 2.80},
    ]
    res = proc.analyze_cuts(words, total_duration=5.00, preserve_rhetorical_pauses=False)
    keeps = res["keep_intervals"]

    assert len(keeps) == 2
    seg1_start, seg1_end = keeps[0]
    seg2_start, seg2_end = keeps[1]

    # Verify first word start buffered
    assert seg1_start <= 1.00 - 0.07
    # Verify first word tail-out buffered
    assert seg1_end >= 1.50 + 0.11

    # Verify second word attack buffered
    assert seg2_start <= 2.30 - 0.07
    # Verify second word tail-out buffered
    assert seg2_end >= 2.80 + 0.15


def test_audio_processor_rhetorical_pauses():
    """Verify rhetorical pauses after sentences ending with '?' or '.' are preserved

    in Conversational Human mode, but cut in aggressive jump-cut mode.
    """
    proc = AudioEditProcessor(silence_threshold_sec=0.40)
    words = [
        {"word": "Can", "start": 0.50, "end": 0.70},
        {"word": "you", "start": 0.72, "end": 0.90},
        {"word": "believe", "start": 0.92, "end": 1.30},
        {"word": "this?", "start": 1.32, "end": 1.70},  # Question mark!
        # Pause of 0.50s: exceeds normal 0.40s threshold, but within rhetorical 1.4x (0.56s)
        {"word": "Let's", "start": 2.20, "end": 2.50},
        {"word": "test", "start": 2.52, "end": 2.80},
        {"word": "it.", "start": 2.82, "end": 3.00},
    ]

    # Conversational Human mode: rhetorical pause preserved!
    human_res = proc.analyze_cuts(words, total_duration=4.00, preserve_rhetorical_pauses=True)
    assert len(human_res["keep_intervals"]) == 1, "Rhetorical pause should remain intact as one conversational thought-block"

    # Aggressive Jump-Cut mode: cuts the 0.50s pause!
    jumpcut_res = proc.analyze_cuts(words, total_duration=4.00, preserve_rhetorical_pauses=False)
    assert len(jumpcut_res["keep_intervals"]) == 2, "Aggressive jump-cut mode should slice pauses exceeding 0.40s"


# =========================================================================
# 3. End-to-End Human Editor Integration on Sample Media
# =========================================================================

def test_human_editor_with_custom_target_and_effects():
    """Verify HumanVideoEditor applies custom target duration, visual callouts,

    and intro/outro packaging without crashing.
    """
    downloader = MediaDownloader()
    sample_res = downloader.download_media("tech_review")
    raw_path = sample_res["video_path"]
    assert os.path.exists(raw_path)

    editor = HumanVideoEditor()
    plan = VideoOutlinePlan(
        video_title="2026 Drone Tech Reality Test",
        editorial_style="Vox Dynamic Explainer",
        pacing_tightness="conversational_human",
        target_duration_mins=0.4,  # ~24 seconds target
        enable_intro_hook=True,
        intro_headline="2026 REALITY TEST",
        intro_subtitle="Autonomous Drone Breakdown",
        visual_effects=[
            VisualEffectItem(
                trigger_keyword_or_topic="test",
                text_content="BENCHMARK LAB DATA",
                position="top_right",
                sound_effect="pop"
            )
        ],
        enable_outro_cta=True,
        outro_headline="SUBSCRIBE FOR PART 2",
        outro_channel_handle="@TamilTechOfficial",
        outro_sfx="ding"
    )

    res = editor.edit_video_from_outline(
        raw_video_path=raw_path,
        outline=plan,
        language="en",
        output_name="test_human_master_custom"
    )

    assert isinstance(res, HumanEditMasterResult)
    assert os.path.exists(res.rendered_youtube_ready_mp4)
    assert os.path.getsize(res.rendered_youtube_ready_mp4) > 1000
    assert os.path.exists(res.davinci_fcpxml_path)
    assert os.path.exists(res.cmx_edl_path)
    assert os.path.exists(res.subtitles_ass_path)
    assert res.final_duration_sec > 0
    assert res.overlays_applied_count >= 1
    assert res.sfx_cues_rendered >= 1
