import pytest
from fastapi.testclient import TestClient
from studio.api.app import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "healthy"}


def test_score_title_api():
    res = client.post("/api/ideas/score", json={"title": "Why 90% of Coding Tutorials Are Obsolete", "subscribers": 50000})
    assert res.status_code == 200
    data = res.json()
    assert "alpha_score" in data
    assert data["alpha_score"] > 0


def test_generate_script_api():
    res = client.post(
        "/api/scripts/generate",
        json={
            "title": "I Tested 7 Budget AI Tools for 30 Days",
            "language": "en",
            "video_type": "Long-form (6-10 min)"
        }
    )
    assert res.status_code == 200
    data = res.json()
    assert "hook_text" in data
    assert len(data["hook_alternatives"]) >= 1


def test_analyze_cuts_api():
    res = client.post(
        "/api/editing/analyze-cuts",
        json={"audio_or_video_path": "mock.mp4", "language": "en"}
    )
    assert res.status_code == 200
    data = res.json()
    assert "cuts_analysis" in data
    assert "keep_intervals" in data["cuts_analysis"]


def test_export_davinci_api():
    res = client.post(
        "/api/editing/export-davinci",
        json={
            "media_filepath": "sample.mp4",
            "keep_intervals": [[0.5, 3.2], [4.0, 7.8]],
            "format": "fcpxml"
        }
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "fcpxml" in data["file_path"]
