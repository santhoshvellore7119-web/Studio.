import os
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.app import app
from studio.edit_engine.multilingual_nlp import (
    char_ngram_cosine,
    clean_word_token,
    is_filler_token,
    score_segment_information_density,
    extract_callout_candidates,
    extract_smart_chapters,
)
from studio.edit_engine.retake_detector import RetakeDetector
from studio.edit_engine.media_analyzer import PhysicalMediaAnalyzer
from studio.edit_engine.media_downloader import MediaDownloader
from studio.edit_engine.human_craft_renderer import render_callout_card_png, render_intro_banner_png
from studio.models.neural_outlier_net import NeuralOutlierTrainer
from studio.models.neural_retention_net import NeuralRetentionTrainer
from studio.models.rl_editor_agent import VideoEditingEnv, PPOEditorTrainer
from studio.integrations.youtube_studio_sync import YouTubeStudioSyncManager
from studio.database.session import SessionLocal, init_db

client = TestClient(app)


def test_multilingual_nlp_any_language():
    """Verify Unicode normalization, filler detection, callouts, and similarity across diverse scripts."""
    # Indic Unicode combining characters must stay intact
    assert clean_word_token("மிகப்பெரிய!") == "மிகப்பெரிய"
    assert clean_word_token("सच्चाई?") == "सच्चाई"
    assert is_filler_token({"word": "அதாவது"}, "ta") is True
    assert is_filler_token({"word": "euh"}, "fr") is True
    assert is_filler_token({"word": "あの"}, "ja") is True
    assert is_filler_token({"word": "ummmm"}, "en") is True

    # Character n-gram cosine similarity catches aborted takes in Japanese & Hindi without exact word match
    assert char_ngram_cosine("今日の動画では最新カメラを", "今日の動画では最新カメラを詳しくレビューします") > 0.65
    assert char_ngram_cosine("आज हम इस लैपटॉप का", "आज हम इस लैपटॉप का पूरा टेस्ट करेंगे") > 0.55

    # Info density & callout extraction
    words = [
        {"word": "இந்த", "start": 0.2, "end": 0.5},
        {"word": "லேப்டாப்", "start": 0.6, "end": 1.0},
        {"word": "விலை", "start": 1.1, "end": 1.4},
        {"word": "₹45,000", "start": 1.5, "end": 2.0},
        {"word": "மட்டுமே!", "start": 2.1, "end": 2.6},
    ]
    callouts = extract_callout_candidates(words, language="ta")
    assert len(callouts) >= 1
    assert "45,000" in callouts[0]["text_content"]

    chapters = extract_smart_chapters([(0.0, 20.0), (22.0, 50.0)], words, intro_headline="Intro & Hook: Tamil Test")
    assert "00:00 - Intro & Hook: Tamil Test" in chapters


def test_retake_detector_multilingual():
    """Verify RetakeDetector purges false starts across Hindi and Spanish as well as English/Tamil."""
    detector = RetakeDetector()
    words = [
        {"word": "Hola", "start": 0.1, "end": 0.4},
        {"word": "amigos,", "start": 0.5, "end": 0.9},
        {"word": "espera", "start": 1.0, "end": 1.4},
        {"word": "otra", "start": 1.5, "end": 1.8},
        {"word": "vez.", "start": 1.9, "end": 2.2},
        {"word": "Hola", "start": 3.0, "end": 3.3},
        {"word": "amigos,", "start": 3.4, "end": 3.8},
        {"word": "hoy", "start": 3.9, "end": 4.2},
        {"word": "probamos", "start": 4.3, "end": 4.8},
        {"word": "esta", "start": 4.9, "end": 5.2},
        {"word": "cámara.", "start": 5.3, "end": 5.9},
    ]
    res = detector.detect_and_purge_retakes(words, language="es")
    assert res.eliminated_takes_count == 1
    assert res.approved_segments_count == 1


def test_physical_media_analyzer():
    """Verify real audio RMS and PyAV visual motion analysis on sample video."""
    dl = MediaDownloader().download_media("tech_review", output_name="pytest_raw_sample")
    analyzer = PhysicalMediaAnalyzer()
    signals = analyzer.analyze_media(dl["video_path"])
    assert signals["audio"]["valid"] is True
    assert len(signals["audio"]["energy_curve"]) > 5
    assert signals["visual"]["valid"] is True
    assert len(signals["visual"]["motion_curve"]) > 5
    iv = analyzer.get_interval_signals(signals, 0.0, 3.0)
    assert 0.0 <= iv["avg_energy"] <= 1.0
    assert 0.0 <= iv["avg_motion"] <= 1.0


def test_neural_outlier_and_retention_nets(tmp_path):
    """Verify PyTorch NeuralOutlierTrainer and NeuralRetentionTrainer train and predict cleanly."""
    records = []
    for i in range(28):
        is_viral = (i % 3 == 0)
        title = (
            f"I Tested {i + 3} AI Tools (Don't Buy Until You Watch This) - $500 Benchmark"
            if is_viral
            else f"General daily update episode {i}"
        )
        hm = [round(0.85 - 0.005 * b + (0.12 if 35 <= b <= 45 and is_viral else 0.0), 4) for b in range(100)]
        records.append({
            "video_id": f"tst_{i}",
            "title": title,
            "subscribers": 50000,
            "duration": 420.0,
            "alpha_score": 3.6 if is_viral else 0.45,
            "heatmap": hm,
            "chapters": [{"start_time": 0.0, "title": "Intro"}, {"start_time": 160.0, "title": "Benchmark"}],
            "transcript_events": [{"start": b * 4.0, "end": b * 4.0 + 3.5, "text": title} for b in range(30)],
            "is_real_internet_data": False,
        })

    outlier_tr = NeuralOutlierTrainer(ckpt_path=tmp_path / "outlier.pt")
    o_res = outlier_tr.train_and_evaluate(records, epochs=12, batch_size=8)
    assert o_res["status"] == "trained_and_verified"
    assert os.path.exists(o_res["checkpoint"])
    p_viral = outlier_tr.predict("I Tested 10 Cameras ($999 Benchmark)")
    assert p_viral["alpha_score"] > 0

    ret_tr = NeuralRetentionTrainer(ckpt_path=tmp_path / "retention.pt")
    r_res = ret_tr.train_and_evaluate(records[:14], epochs=10, batch_size=4)
    assert r_res["status"] == "trained_and_verified"
    preds = ret_tr.predict_segment_engagement(np.zeros((20, 12), dtype=np.float32))
    assert len(preds) == 20


def test_rl_ppo_editor_env_and_training(tmp_path):
    """Verify RL VideoEditingEnv and PPOEditorTrainer learn higher rewards and purge retakes."""
    episodes = []
    for i in range(12):
        segs = []
        for s_idx in range(12):
            is_retake = (s_idx in (2, 7))
            segs.append({
                "start": s_idx * 4.0,
                "end": (s_idx + 1) * 4.0,
                "duration": 3.8,
                "pause_before": 0.4,
                "pause_after": 0.3,
                "wps": 2.8,
                "retake_prob": 0.92 if is_retake else 0.0,
                "filler_ratio": 0.4 if is_retake else 0.02,
                "info_density": 0.2 if is_retake else (0.8 if s_idx == 5 else 0.5),
                "gt_retention": 0.2 if is_retake else (0.85 if s_idx == 5 else 0.6),
                "acoustic_energy": 0.7 if s_idx in (4, 5, 9) else 0.45,
                "visual_motion": 0.35,
                "sentence_end": 1.0,
                "text": "wait oops retake" if is_retake else f"High value benchmark step {s_idx}",
            })
        episodes.append({"video_id": f"ep_{i}", "language": "en", "segments": segs, "total_dur": 45.6, "target_dur": 34.0})

    ppo = PPOEditorTrainer(ckpt_path=tmp_path / "ppo.pt")
    res = ppo.train_and_evaluate(episodes, ppo_updates=16, episodes_per_update=6)
    assert res["status"] == "rl_ppo_trained_and_verified"
    assert res["reward_improvement"] > 0.0
    plan = ppo.decide_timeline_plan(episodes[0]["segments"], target_duration_sec=34.0)
    assert len(plan) == 12
    # Verified retake segments must be dropped
    assert plan[2]["action_id"] == 0
    assert plan[7]["action_id"] == 0


def test_png_cards_and_youtube_studio_sync():
    """Verify Unicode RGBA PNG card rendering and YouTube Studio CSV/API sync routes."""
    out_dir = "data/exports/pytest_cards"
    p1 = render_callout_card_png(f"{out_dir}/card_ta.png", "₹15,000 REAL TEST", "தமிழ் டெஸ்ட்")
    p2 = render_intro_banner_png(f"{out_dir}/intro.png", "2026 BREAKDOWN", "Honest Benchmark")
    assert os.path.exists(p1) and os.path.getsize(p1) > 500
    assert os.path.exists(p2) and os.path.getsize(p2) > 500

    init_db()
    db = SessionLocal()
    try:
        mgr = YouTubeStudioSyncManager()
        st = mgr.get_sync_status()
        assert st["public_channel_sync_ready"] is True
        csv_sample = (
            "Content,Video title,Views,Impressions click-through rate (%),Average percentage viewed (%)\n"
            "abc123XYZ,How To Edit Videos Fast,18420,9.4,56.2\n"
            "Total,,18420,9.4,56.2\n"
        )
        imp = mgr.import_studio_analytics_csv(csv_sample, db=db)
        assert imp["records_imported"] == 1
    finally:
        db.close()

    resp = client.get("/api/sync/status")
    assert resp.status_code == 200
    assert resp.json()["public_channel_sync_ready"] is True
