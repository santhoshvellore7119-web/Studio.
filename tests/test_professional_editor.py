import os
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from studio.edit_engine.retake_detector import RetakeDetector, EliminatedTake, RetakeDetectionResult
from studio.edit_engine.narrative_condenser import NarrativeCondenser, CondensationReport
from studio.edit_engine.professional_editor import ProfessionalVideoEditor, ProfessionalEditResult
from studio.edit_engine.media_downloader import MediaDownloader
from studio.api.app import app

client = TestClient(app)


# --- 1. Retake Detector Unit Tests ---

def test_retake_detector_sentence_grouping():
    detector = RetakeDetector()
    words = [
        {"word": "Hello", "start": 1.0, "end": 1.3},
        {"word": "everyone.", "start": 1.4, "end": 1.8},
        {"word": "Today", "start": 3.0, "end": 3.3},  # >0.65s pause
        {"word": "we", "start": 3.4, "end": 3.6},
        {"word": "review", "start": 3.7, "end": 4.0},
        {"word": "this.", "start": 4.1, "end": 4.4},
    ]
    sentences = detector.group_words_into_sentences(words)
    assert len(sentences) == 2
    assert sentences[0]["text"] == "Hello everyone."
    assert sentences[1]["text"] == "Today we review this."
    assert sentences[0]["duration"] == 0.8
    assert sentences[1]["duration"] == 1.4


def test_retake_detector_purges_false_start_and_stumbles():
    detector = RetakeDetector(similarity_threshold=0.45)
    words = [
        # Take 1 (false start abort)
        {"word": "Wait", "start": 1.0, "end": 1.4},
        {"word": "let", "start": 1.5, "end": 1.7},
        {"word": "me", "start": 1.8, "end": 1.9},
        {"word": "start", "start": 2.0, "end": 2.3},
        {"word": "again.", "start": 2.4, "end": 2.8},
        # Take 2 (repeated start stumble)
        {"word": "Today", "start": 3.5, "end": 3.8},
        {"word": "we", "start": 3.9, "end": 4.1},
        {"word": "are", "start": 4.2, "end": 4.4},
        {"word": "testing...", "start": 4.5, "end": 5.0},
        # Take 3 (final clean take)
        {"word": "Today", "start": 6.0, "end": 6.3},
        {"word": "we", "start": 6.4, "end": 6.6},
        {"word": "are", "start": 6.7, "end": 6.9},
        {"word": "testing", "start": 7.0, "end": 7.4},
        {"word": "the", "start": 7.5, "end": 7.7},
        {"word": "flagship", "start": 7.8, "end": 8.3},
        {"word": "camera.", "start": 8.4, "end": 8.9},
    ]

    res = detector.detect_and_purge_retakes(words, language="en")
    assert res.total_segments_analyzed == 3
    assert res.eliminated_takes_count == 2
    assert res.approved_segments_count == 1
    assert res.time_saved_sec > 0
    # The only approved take is Take 3 (start 6.0, end 8.9)
    assert len(res.approved_intervals) == 1
    assert res.approved_intervals[0] == (6.0, 8.9)
    approved_text = " ".join(w["word"] for w in res.approved_words)
    assert "flagship camera." in approved_text


def test_retake_detector_tamil_abort():
    detector = RetakeDetector()
    words = [
        {"word": "இருங்க", "start": 1.0, "end": 1.5},
        {"word": "தப்பா", "start": 1.6, "end": 2.0},
        {"word": "சொல்லிட்டேன்.", "start": 2.1, "end": 2.8},
        {"word": "இன்னைக்கு", "start": 3.5, "end": 4.0},
        {"word": "நம்ம", "start": 4.1, "end": 4.4},
        {"word": "பார்க்கலாம்.", "start": 4.5, "end": 5.2},
    ]
    res = detector.detect_and_purge_retakes(words, language="ta")
    assert res.eliminated_takes_count == 1
    assert res.approved_segments_count == 1
    assert res.approved_intervals[0] == (3.5, 5.2)


# --- 2. Narrative Condenser Unit Tests ---

def test_narrative_condenser_fits_target_budget():
    condenser = NarrativeCondenser()
    words = []
    intervals = []
    
    # Simulate 20 minutes of footage (1200 seconds) in 10-second segments
    for i in range(120):
        start = i * 10.0
        end = start + 8.5
        intervals.append((start, end))
        
        # Insert words
        if i == 0:
            text = "Welcome to the ultimate video guide!"
        elif i == 119:
            text = "In conclusion, this tool is worth every penny."
        elif i % 5 == 0:
            text = f"Benchmark proof number {i} gives 45% faster speed and $100 profit."
        else:
            text = f"Anyway, by the way, as I was saying, segment number {i} is here."
            
        for w_idx, word in enumerate(text.split()):
            words.append({
                "word": word,
                "start": start + (w_idx * 0.4),
                "end": start + (w_idx * 0.4) + 0.35
            })

    # Condense down to 300 seconds (5 minutes)
    report = condenser.condense_narrative(
        words=words,
        keep_intervals=intervals,
        custom_target_sec=300.0
    )

    assert report.final_duration_sec <= 325.0  # within 1.05x tolerance
    assert report.final_duration_sec > 150.0
    assert report.compression_ratio_pct > 65.0
    assert report.kept_segments_count < len(intervals)
    assert len(report.selected_intervals) > 0
    # Must preserve the hook intro (0 to 60s)
    first_seg = report.selected_intervals[0]
    assert first_seg[0] == 0.0


def test_narrative_condenser_already_short_footage():
    condenser = NarrativeCondenser()
    intervals = [(0.0, 15.0), (20.0, 35.0)]
    words = [{"word": "Short", "start": 1.0, "end": 2.0}]
    
    report = condenser.condense_narrative(
        words=words,
        keep_intervals=intervals,
        target_preset="punchy_retention"  # 450s budget
    )
    assert report.final_duration_sec == 30.0
    assert report.kept_segments_count == 2
    assert report.discarded_segments_count == 0


# --- 3. Professional Video Editor Integration Test ---

def test_professional_editor_e2e(tmp_path):
    downloader = MediaDownloader()
    sample_res = downloader.download_media("tech_review")
    video_path = sample_res["video_path"]
    assert os.path.exists(video_path)

    editor = ProfessionalVideoEditor()
    res = editor.process_raw_longform_video(
        raw_video_path=video_path,
        target_preset="viral_short",  # short budget for fast test execution
        custom_target_mins=0.5,       # 30 seconds
        enable_retake_purge=True,
        enable_multicam_zoom=True,
        output_name="test_pro_master"
    )

    assert isinstance(res, ProfessionalEditResult)
    assert os.path.exists(res.rendered_master_mp4)
    assert os.path.exists(res.davinci_fcpxml_path)
    assert os.path.exists(res.cmx_edl_path)
    assert os.path.exists(res.subtitles_ass_path)
    assert res.overall_quality_score > 0
    assert res.final_duration_sec > 0
    assert res.multicam_punchins_count >= 0
    assert len(res.broadcast_badges) > 0


# --- 4. FastAPI /api/editing/pro-edit Endpoint Test ---

def test_api_pro_edit_endpoint():
    downloader = MediaDownloader()
    sample_res = downloader.download_media("coding_tutorial")
    video_path = sample_res["video_path"]

    payload = {
        "raw_video_path": video_path,
        "target_preset": "viral_short",
        "custom_target_mins": 0.5,
        "enable_retake_purge": True,
        "enable_multicam_zoom": True,
        "output_name": "api_test_master",
        "language": "en"
    }

    res = client.post("/api/editing/pro-edit", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "rendered_master_mp4" in data
    assert "davinci_fcpxml_path" in data
    assert "overall_quality_score" in data
    assert data["overall_quality_score"] > 0
