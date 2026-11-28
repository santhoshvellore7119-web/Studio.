import os
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from studio.edit_engine.human_editor_engine import (
    HumanVideoEditor, VideoOutlinePlan, VisualEffectItem, HumanEditMasterResult
)
from studio.edit_engine.media_downloader import MediaDownloader
from studio.api.app import app

client = TestClient(app)


def test_align_effects_with_transcript():
    editor = HumanVideoEditor()
    words = [
        {"word": "Hello", "start": 1.0, "end": 1.3},
        {"word": "everyone", "start": 1.4, "end": 1.8},
        {"word": "today", "start": 2.0, "end": 2.3},
        {"word": "we", "start": 2.4, "end": 2.5},
        {"word": "test", "start": 2.6, "end": 2.9},
        {"word": "the", "start": 3.0, "end": 3.1},
        {"word": "flagship", "start": 3.2, "end": 3.6},
        {"word": "drone", "start": 3.7, "end": 4.1},
        {"word": "battery", "start": 5.0, "end": 5.5},
    ]

    effects = [
        VisualEffectItem(trigger_keyword_or_topic="drone", text_content="4K DRONE CAMERA"),
        VisualEffectItem(trigger_keyword_or_topic="battery", text_content="5000mAh BATTERY"),
        VisualEffectItem(trigger_keyword_or_topic="unmentioned_term", text_content="GENERAL CALLOUT")
    ]

    aligned = editor.align_effects_with_transcript(words, effects)
    assert len(aligned) == 3
    # "drone" was spoken at 3.7s
    assert aligned[0].timestamp_sec == 3.7
    # "battery" was spoken at 5.0s
    assert aligned[1].timestamp_sec == 5.0
    # unmentioned term falls back to safe timestamp
    assert aligned[2].timestamp_sec > 0


def test_human_editor_e2e(tmp_path):
    downloader = MediaDownloader()
    sample_res = downloader.download_media("tech_review")
    video_path = sample_res["video_path"]
    assert os.path.exists(video_path)

    editor = HumanVideoEditor()
    outline = VideoOutlinePlan(
        video_title="Tamil Aerospace Flight Test 2026",
        editorial_style="Vox Dynamic Explainer",
        enable_retake_purge=True,
        enable_multicam_zoom=True,
        target_duration_mins=0.4,  # ~24s for fast testing
        enable_intro_hook=True,
        intro_headline="2026 REALITY TEST",
        intro_subtitle="Brutally Honest Drone Review",
        intro_sfx="whoosh",
        visual_effects=[
            VisualEffectItem(
                trigger_keyword_or_topic="test",
                text_content="REAL BENCHMARK METRIC",
                sound_effect="pop"
            ),
            VisualEffectItem(
                trigger_keyword_or_topic="price",
                text_content="BEST VALUE MOTOR",
                sound_effect="ding"
            )
        ],
        enable_outro_cta=True,
        outro_headline="SUBSCRIBE FOR PART 2",
        outro_channel_handle="@TamilDronesOfficial",
        outro_sfx="ding"
    )

    res = editor.edit_video_from_outline(
        raw_video_path=video_path,
        outline=outline,
        language="en",
        output_name="test_human_master"
    )

    assert isinstance(res, HumanEditMasterResult)
    assert os.path.exists(res.rendered_youtube_ready_mp4)
    assert os.path.exists(res.davinci_fcpxml_path)
    assert os.path.exists(res.cmx_edl_path)
    assert os.path.exists(res.subtitles_ass_path)
    assert res.final_duration_sec > 0
    assert res.overlays_applied_count == 2
    assert res.sfx_cues_rendered > 0
    assert "chapters_text" in res.youtube_upload_pack
    assert "00:00 - Intro" in res.youtube_upload_pack["chapters_text"]
    assert res.quality_score > 0


def test_api_human_edit_endpoint():
    downloader = MediaDownloader()
    sample_res = downloader.download_media("coding_tutorial")
    video_path = sample_res["video_path"]

    payload = {
        "raw_video_path": video_path,
        "outline": {
            "video_title": "Automated Python Architecture 2026",
            "editorial_style": "MrBeast High-Energy",
            "enable_retake_purge": True,
            "enable_multicam_zoom": True,
            "target_duration_mins": 0.3,
            "intro_headline": "CODE BREAKTHROUGH",
            "visual_effects": [
                {
                    "trigger_keyword_or_topic": "code",
                    "text_content": "LIVE TERMINAL DEMO",
                    "sound_effect": "pop"
                }
            ],
            "outro_headline": "SUBSCRIBE NOW"
        },
        "language": "en",
        "output_name": "api_human_test_master"
    }

    res = client.post("/api/editing/human-edit", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "rendered_youtube_ready_mp4" in data
    assert "youtube_upload_pack" in data
    assert "davinci_fcpxml_path" in data
    assert data["quality_score"] > 0
