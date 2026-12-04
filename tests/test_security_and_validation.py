from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from studio.api.app import app
from studio.config import settings
from studio.edit_engine.media_downloader import MediaDownloader
from studio.edit_engine.professional_editor import ProfessionalVideoEditor
from studio.edit_engine.video_renderer import PhysicalVideoRenderer
from studio.evaluation.benchmark_suite import ProductionEvaluator

client = TestClient(app)


def test_path_traversal_rejected_by_downloader():
    downloader = MediaDownloader()
    for bad_name in ["../exports/x", "..\\exports\\x", "sub/dir/out", "/tmp/evil", "C:hack"]:
        with pytest.raises(ValueError):
            downloader.download_media("tech_review", output_name=bad_name)
    assert not (settings.exports_dir / "x.mp4").exists()


def test_path_traversal_and_arbitrary_paths_rejected_by_api():
    # Download traversal rejected with HTTP 400
    r_dl = client.post(
        "/api/editing/download-source",
        json={"url_or_id": "tech_review", "output_name": "../exports/x"},
    )
    assert r_dl.status_code == 400

    # Arbitrary server file read/write attempts rejected with HTTP 400
    for evil_path in ["/etc/passwd", "../../secret.mp4", "C:\\Windows\\win.ini"]:
        assert client.post(
            "/api/editing/analyze-cuts",
            json={"audio_or_video_path": evil_path, "language": "en"},
        ).status_code == 400

        assert client.post(
            "/api/editing/export-davinci",
            json={"media_filepath": evil_path, "keep_intervals": [[0.0, 2.0]]},
        ).status_code == 400

        assert client.post(
            "/api/editing/rough-cut",
            json={"media_path": evil_path, "template_id": "tech_review", "language": "en"},
        ).status_code == 400

        assert client.post(
            "/api/editing/render-physical",
            json={
                "input_media_path": evil_path,
                "keep_intervals": [[0.0, 2.0]],
                "output_name": "valid_out",
            },
        ).status_code == 400

        assert client.post(
            "/api/editing/evaluate-master",
            json={
                "original_path": evil_path,
                "rendered_path": "nonexistent.mp4",
                "keep_intervals": [[0.0, 2.0]],
            },
        ).status_code == 400

        assert client.post(
            "/api/sync/push-draft",
            json={
                "video_path": evil_path,
                "title": "Blocked",
                "description": "Blocked",
            },
        ).status_code == 400


def test_api_key_auth_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("STUDIO_API_KEY", "super-secret-studio-key")

    # /health remains open
    assert client.get("/health").status_code == 200

    # Protected routes reject unauthenticated or wrong-key requests
    assert client.get("/api/sync/status").status_code == 401
    assert client.post("/api/feedback/train-now").status_code == 401
    assert client.get("/api/sync/status", headers={"X-API-Key": "wrong"}).status_code == 401

    # Valid X-API-Key and Bearer token succeed
    assert client.get("/api/sync/status", headers={"X-API-Key": "super-secret-studio-key"}).status_code == 200
    assert (
        client.get("/api/sync/status", headers={"Authorization": "Bearer super-secret-studio-key"}).status_code == 200
    )


def test_cors_never_combines_wildcard_origin_with_credentials():
    for middleware in app.user_middleware:
        opts = middleware.kwargs if hasattr(middleware, "kwargs") else {}
        if opts.get("allow_origins") == ["*"]:
            assert opts.get("allow_credentials") is not True
        else:
            assert opts.get("allow_credentials") is False


def test_invalid_intervals_rejected_by_renderer_and_api(tmp_path):
    downloader = MediaDownloader()
    pkg = downloader.download_media("tech_review", output_name="pytest_interval_src")
    bad_out = tmp_path / "should_not_exist.mp4"

    renderer = PhysicalVideoRenderer()
    res = renderer.render_final_video(
        input_media_path=pkg["video_path"],
        keep_intervals=[(5.0, 1.0)],
        output_mp4_path=str(bad_out),
    )
    assert res["status"] == "error"
    assert not bad_out.exists()

    # FastAPI render endpoint returns 400 for reversed intervals
    resp = client.post(
        "/api/editing/render-physical",
        json={
            "input_media_path": pkg["video_path"],
            "keep_intervals": [[5.0, 1.0]],
            "output_name": "bad_interval_test",
        },
    )
    assert resp.status_code == 400


def test_evaluator_fails_corrupt_262_byte_mp4_and_invalid_intervals(tmp_path):
    downloader = MediaDownloader()
    pkg = downloader.download_media("tech_review", output_name="pytest_eval_src")

    corrupt_mp4 = settings.exports_dir / "pytest_corrupt_262b.mp4"
    corrupt_mp4.write_bytes(b"\x00" * 262)

    try:
        evaluator = ProductionEvaluator()
        loudness = evaluator.evaluate_loudness(str(corrupt_mp4))
        assert loudness.youtube_compliant is False
        assert loudness.status == "NON_COMPLIANT"
        assert loudness.true_peak_status == "UNKNOWN"

        report = evaluator.evaluate_full_master(
            original_path=pkg["video_path"],
            rendered_path=str(corrupt_mp4),
            keep_intervals=[(5.0, 1.0)],
        )
        assert report.youtube_ready is False
        assert report.grade == "F"
        assert report.overall_score <= 15
        assert "INVALID_OR_CORRUPT_MEDIA" in report.badges
        assert "INVALID_CUT_INTERVALS" in report.badges
    finally:
        if corrupt_mp4.exists():
            corrupt_mp4.unlink()


def test_simulated_flags_propagated_across_editors_and_api(tmp_path):
    dl = MediaDownloader()
    dl_sample = dl.download_media("nonexistent_sample_forcing_fallback", output_name="pytest_sim_flag_src", clip_range=(0, 8))
    # Force synthetic sample generation if not already cached
    src_video = dl_sample["video_path"]
    if not Path(src_video).with_suffix(".meta.json").exists():
        dl._generate_synthetic_test_video(src_video, duration_sec=8)

    pro_res = ProfessionalVideoEditor().process_raw_longform_video(
        raw_video_path=src_video,
        target_preset="viral_short",
        custom_target_mins=0.2,
        output_name="pytest_sim_pro",
    )
    assert pro_res.is_simulated is True
    assert pro_res.is_simulated_media is True
    assert pro_res.simulation_warning

    api_analyze = client.post(
        "/api/editing/analyze-cuts",
        json={"audio_or_video_path": "mock_missing_sim.mp4", "language": "en"},
    )
    assert api_analyze.status_code == 200
    assert api_analyze.json()["is_simulated"] is True

    api_ingest = client.post(
        "/api/ideas/ingest",
        json={"channel_name_or_id": "@TestSimChannel", "max_videos": 3},
    )
    assert api_ingest.status_code == 200
    assert "is_simulated" in api_ingest.json()
