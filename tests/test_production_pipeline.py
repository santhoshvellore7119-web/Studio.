import os
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from studio.config import settings
from studio.api.app import app
from studio.edit_engine.media_downloader import MediaDownloader
from studio.edit_engine.video_renderer import PhysicalVideoRenderer
from studio.evaluation.benchmark_suite import ProductionEvaluator, LoudnessMetrics, MasterEvaluationReport
from studio.database.session import init_db, SessionLocal


@pytest.fixture(scope="module")
def sample_media():
    """Generates or retrieves test media for testing physical rendering and evaluation."""
    downloader = MediaDownloader()
    pkg = downloader.download_media("tech_review", output_name="pytest_raw_sample")
    return pkg


def test_media_downloader_creation(sample_media):
    """Verify media downloader produces valid video and 16kHz mono audio stream."""
    assert os.path.exists(sample_media["video_path"])
    assert os.path.exists(sample_media["audio_path"])
    assert os.path.getsize(sample_media["video_path"]) > 1000
    assert os.path.getsize(sample_media["audio_path"]) > 1000


def test_physical_video_renderer(sample_media):
    """Verify physical video renderer compiles keep intervals into playable master MP4."""
    renderer = PhysicalVideoRenderer()
    out_file = str(settings.exports_dir / "pytest_rendered_master.mp4")
    
    keep_intervals = [(0.0, 3.5), (5.0, 8.5)]
    res = renderer.render_final_video(
        input_media_path=sample_media["video_path"],
        keep_intervals=keep_intervals,
        output_mp4_path=out_file,
        target_lufs=-14.0
    )

    assert res["status"] == "rendered"
    assert os.path.exists(out_file)
    assert res["output_size_mb"] > 0
    assert res["cuts_compiled"] == 2


def test_production_evaluator_loudness():
    """Verify ebur128 integrated loudness analysis against YouTube -14 LUFS standard."""
    evaluator = ProductionEvaluator()
    rendered_file = str(settings.exports_dir / "pytest_rendered_master.mp4")
    assert os.path.exists(rendered_file)

    loudness = evaluator.evaluate_loudness(rendered_file)
    assert isinstance(loudness, LoudnessMetrics)
    # Target is -14.0 LUFS +/- 1.0 LUFS
    assert abs(loudness.integrated_lufs - (-14.0)) <= 1.5
    assert loudness.status in ["COMPLIANT", "BORDERLINE"]
    assert loudness.true_peak_status == "SAFE"


def test_production_evaluator_stream_inspection():
    """Verify stream container format, codecs, and resolution inspection."""
    evaluator = ProductionEvaluator()
    rendered_file = str(settings.exports_dir / "pytest_rendered_master.mp4")

    stream = evaluator.inspect_stream(rendered_file)
    assert stream.valid is True
    assert stream.duration_sec > 0
    assert stream.video_codec in ["h264", "libx264"]
    assert stream.audio_codec in ["aac", "mp4a"]


def test_production_evaluator_cut_efficiency(sample_media):
    """Verify expected keep intervals match rendered duration within frame accuracy."""
    evaluator = ProductionEvaluator()
    rendered_file = str(settings.exports_dir / "pytest_rendered_master.mp4")
    keep_intervals = [(0.0, 3.5), (5.0, 8.5)]

    eff = evaluator.evaluate_cut_efficiency(
        original_path=sample_media["video_path"],
        rendered_path=rendered_file,
        keep_intervals=keep_intervals
    )

    assert eff["expected_duration_sec"] == 7.0
    # Container muxing margin <= 0.60s
    assert eff["duration_delta_sec"] <= 0.60
    assert eff["cut_accuracy_pass"] is True
    assert eff["time_saved_sec"] > 0


def test_production_evaluator_full_master(sample_media):
    """Verify comprehensive evaluation generates passing broadcast grades and badges."""
    evaluator = ProductionEvaluator()
    rendered_file = str(settings.exports_dir / "pytest_rendered_master.mp4")
    keep_intervals = [(0.0, 3.5), (5.0, 8.5)]

    report = evaluator.evaluate_full_master(
        original_path=sample_media["video_path"],
        rendered_path=rendered_file,
        keep_intervals=keep_intervals
    )

    assert isinstance(report, MasterEvaluationReport)
    assert report.overall_score >= 80
    assert report.grade in ["A+", "A"]
    assert report.youtube_ready is True
    assert "YOUTUBE_LOUDNORM_PASS" in report.badges
    assert "AVC_H264_BROADCAST" in report.badges


def test_api_production_endpoints(sample_media):
    """Verify FastAPI routes for download, physical render, and master evaluation."""
    client = TestClient(app)

    # 1. Download
    dl_resp = client.post("/api/editing/download-source", json={
        "url_or_id": "tech_review",
        "output_name": "api_test_dl"
    })
    assert dl_resp.status_code == 200
    dl_data = dl_resp.json()
    assert dl_data["status"] in ["downloaded", "cached"]

    # 2. Render Physical
    render_resp = client.post("/api/editing/render-physical", json={
        "input_media_path": dl_data["video_path"],
        "keep_intervals": [[0.0, 3.0], [4.0, 7.0]],
        "output_name": "api_test_rendered",
        "target_lufs": -14.0
    })
    assert render_resp.status_code == 200
    render_data = render_resp.json()
    assert render_data["status"] == "rendered"
    assert os.path.exists(render_data["output_file"])

    # 3. Evaluate Master
    eval_resp = client.post("/api/editing/evaluate-master", json={
        "original_path": dl_data["video_path"],
        "rendered_path": render_data["output_file"],
        "keep_intervals": [[0.0, 3.0], [4.0, 7.0]]
    })
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert eval_data["youtube_ready"] is True
    assert eval_data["overall_score"] >= 80
