import json
from unittest.mock import MagicMock, patch

from studio.database.session import SessionLocal, init_db
from studio.edit_engine.shorts_clipper import ShortsClipper
from studio.evaluation.real_media_benchmark import MultiGenreProductionBenchmark
from studio.integrations.youtube_studio_sync import YouTubeStudioSyncManager
from studio.models.training_orchestrator import NeuralRLTrainingOrchestrator
from studio.training.internet_harvester import (
    InternetVideoHarvester,
    _detect_language_hint,
    _fetch_json3_transcript,
)


def test_shorts_clipper_extracts_and_deduplicates_candidates():
    clipper = ShortsClipper(min_duration=20.0, max_duration=45.0)
    assert clipper.find_shorts_candidates([]) == []

    # Build a 70-second word stream (~2.5 words/sec) containing hook words & punctuation
    vocab = ["Why", "most", "creators", "fail", "fast", "never", "stop", "testing.", "Secret", "formula!"]
    words = []
    t = 0.0
    for i in range(175):
        words.append({"word": vocab[i % len(vocab)], "start": round(t, 2), "end": round(t + 0.35, 2)})
        t += 0.40

    cands = clipper.find_shorts_candidates(words, top_k=2)
    assert len(cands) == 2
    for cand in cands:
        assert 20.0 <= cand["duration"] <= 45.0
        assert "#Shorts" in cand["suggested_title"]
    assert abs(cands[0]["start"] - cands[1]["start"]) >= 10.0


def test_internet_harvester_helpers_and_mocked_harvest(tmp_path):
    assert _detect_language_hint("தமிழ் டெக் ரிவியூ") == "ta"
    assert _detect_language_hint("हिंदी वीडियो") == "hi"
    assert _detect_language_hint("تعديل الفيديو") == "ar"
    assert _detect_language_hint("ガジェット レビュー") == "ja"
    assert _detect_language_hint("Plain English", meta_lang="en-US") == "en"

    mock_json3 = json.dumps({
        "events": [
            {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "Hello world"}]},
            {"tStartMs": 3500, "dDurationMs": 1500, "segs": [{"utf8": "\nNext line"}]},
        ]
    }).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.read.return_value = mock_json3

    with patch("urllib.request.urlopen", return_value=mock_resp):
        events = _fetch_json3_transcript(
            {"en": [{"ext": "json3", "url": "https://example.com/cap.json3"}]},
            {},
            "en",
        )
    assert len(events) == 2
    assert events[0]["text"] == "Hello world"

    corpus_file = tmp_path / "corpus.jsonl"
    harvester = InternetVideoHarvester(corpus_path=corpus_file)

    fake_ydl = MagicMock()
    fake_ydl.__enter__.return_value = fake_ydl
    fake_ydl.extract_info.return_value = {
        "id": "vid123",
        "title": "Real Editing Workflow Test",
        "view_count": 25000,
        "channel_follower_count": 10000,
        "duration": 180.0,
        "heatmap": [{"value": 0.6} for _ in range(25)],
        "chapters": [{"start_time": 0.0, "end_time": 60.0, "title": "Intro"}],
    }

    with patch("yt_dlp.YoutubeDL", return_value=fake_ydl):
        rec = harvester._inspect_single_video(
            {"video_id": "vid123", "url": "https://www.youtube.com/watch?v=vid123", "genre": "Tech", "lang_hint": "en"},
            fetch_transcripts=False,
        )
    assert rec is not None
    assert rec["alpha_score"] == 2.5
    assert len(rec["heatmap"]) == 25

    with patch.object(harvester, "_discover_ids_for_query", return_value=[
        {"video_id": "vid123", "url": "https://www.youtube.com/watch?v=vid123", "genre": "Tech", "lang_hint": "en"}
    ]), patch.object(harvester, "_inspect_single_video", return_value=rec):
        summary = harvester.harvest_corpus(queries=[("Tech", "en", "q")], max_new_videos=1, fetch_transcripts=False, workers=1)
    assert summary["status"] == "harvest_complete"
    assert summary["newly_harvested"] == 1
    assert len(harvester.load_corpus()) == 1


def test_youtube_studio_sync_csv_public_and_mocked_oauth(tmp_path, monkeypatch):
    import studio.integrations.youtube_studio_sync as yts

    monkeypatch.setattr(yts, "CLIENT_SECRETS_FILE", tmp_path / "client_secrets.json")
    monkeypatch.setattr(yts, "OAUTH_TOKEN_FILE", tmp_path / "yt_oauth_token.json")

    mgr = YouTubeStudioSyncManager()
    status = mgr.get_sync_status()
    assert status["public_channel_sync_ready"] is True
    assert status["oauth_ready_for_live_push"] is False

    # Saving client_secrets
    mgr.save_client_secrets_json(json.dumps({"installed": {"client_id": "abc"}}).encode("utf-8"))
    assert mgr.get_sync_status()["oauth_client_secrets_present"] is True

    # CSV import into DB
    init_db()
    db = SessionLocal()
    try:
        csv_text = (
            "Content,Video title,Views,Impressions click-through rate (%),Average percentage viewed (%)\n"
            "Total,,1000,5.0,45.0\n"
            "vid_csv_001,Python Editing Masterclass,12500,8.4%,61.5%\n"
        )
        csv_res = mgr.import_studio_analytics_csv(csv_text, db=db)
        assert csv_res["status"] == "studio_csv_imported"
        assert csv_res["records_imported"] == 1

        # Public sync with mocked yt_dlp
        fake_ydl = MagicMock()
        fake_ydl.__enter__.return_value = fake_ydl
        fake_ydl.extract_info.return_value = {
            "channel": "DemoCreator",
            "channel_id": "ch_demo_1",
            "channel_follower_count": 50000,
            "entries": [{"id": "pub_v1", "title": "Public Test Video", "view_count": 75000, "duration": 120}],
        }
        with patch("yt_dlp.YoutubeDL", return_value=fake_ydl):
            pub_res = mgr.sync_public_channel("@DemoCreator", db=db, max_videos=1, include_heatmaps=False)
        assert pub_res["is_real_sync"] is True
        assert pub_res["videos_synced"] == 1
    finally:
        db.close()

    # Push draft gracefully handles missing OAuth token & works when authenticated service mocked
    dummy_mp4 = tmp_path / "out.mp4"
    dummy_mp4.write_bytes(b"0" * 5000)
    res_no_oauth = mgr.push_video_draft_to_studio(str(dummy_mp4), "Test Title", "Test Desc")
    assert res_no_oauth["status"] == "oauth_required"

    mock_svc = MagicMock()
    mock_req = MagicMock()
    mock_req.next_chunk.return_value = (None, {"id": "yt_up_999"})
    mock_svc.videos.return_value.insert.return_value = mock_req
    with patch.object(mgr, "_get_authenticated_youtube_service", return_value=mock_svc):
        res_ok = mgr.push_video_draft_to_studio(str(dummy_mp4), "Uploaded Master", "Chapters", tags=["ai"])
    assert res_ok["status"] == "uploaded_to_youtube_studio"
    assert res_ok["video_id"] == "yt_up_999"


def test_orchestrator_and_real_media_benchmark_smoke(tmp_path, monkeypatch):
    # Synthetic miniature corpus for fast offline orchestrator test
    mini_corpus = [
        {
            "video_id": f"m_{i}",
            "title": f"Tutorial {i} Benchmark 2026?!" if i % 2 == 0 else f"Daily Vlog {i}",
            "views": 80000 if i % 2 == 0 else 2000,
            "subscribers": 10000,
            "has_real_subs": True,
            "likes": 2000 if i % 2 == 0 else 50,
            "comments": 200,
            "duration": 240.0,
            "alpha_score": 8.0 if i % 2 == 0 else 0.2,
            "genre": "Tech",
            "language": "en" if i % 3 else "ta",
            "heatmap": [max(0.1, 0.8 - 0.005 * b) for b in range(100)],
            "chapters": [{"start_time": 0.0, "end_time": 60.0, "title": "Hook"}],
            "transcript_events": [{"start": 1.0, "end": 4.0, "text": "Wait watch this"} for _ in range(8)],
        }
        for i in range(18)
    ]

    orch = NeuralRLTrainingOrchestrator()
    import studio.models.training_orchestrator as to_mod

    monkeypatch.setattr(to_mod, "REPORT_FILE", tmp_path / "rep.json")
    with patch.object(orch.harvester, "load_corpus", return_value=mini_corpus):
        rep = orch.train_all_models(harvest_new=False, outlier_epochs=3, retention_epochs=3, rl_updates=3)
    assert rep["status"] == "all_models_trained_and_verified"
    assert rep["corpus_videos_used"] == 18
    loaded = orch.load_latest_report()
    assert loaded is not None and loaded["corpus_videos_used"] == 18

    # Exercise MultiGenreProductionBenchmark end-to-end on one genre
    init_db()
    db = SessionLocal()
    try:
        bench = MultiGenreProductionBenchmark()
        genre_res = bench.process_single_genre("tech_review", "pytest_bench_user", db=db)
        assert genre_res["genre"] == "tech_review"
        assert "evaluation" in genre_res
        assert genre_res["evaluation"]["overall_score"] > 0
    finally:
        db.close()
