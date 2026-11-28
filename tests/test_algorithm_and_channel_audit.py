import json
import pytest
from fastapi.testclient import TestClient

from studio.api.app import app
from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer, AlgorithmTopicSuggestion, MonetizationProfile
from studio.idea_engine.channel_studio_analyzer import ChannelStudioAnalyzer, ChannelAuditReport


@pytest.fixture
def algo_analyzer():
    return YouTubeAlgorithmAnalyzer()


@pytest.fixture
def studio_analyzer():
    return ChannelStudioAnalyzer()


def test_algorithm_analyzer_genres_and_monetization(algo_analyzer):
    """Test algorithmic topic suggestions across multiple genres and monetization tiers."""
    genres_to_test = [
        ("Tech & AI", "Local AI Agents", "en"),
        ("Coding", "Full Stack Next.js", "en"),
        ("Personal Finance", "Index Funds & ETFs", "en"),
        ("Tamil Tech", "Budget Editing PC", "ta"),
        ("Consumer Gadgets", "Noise Cancelling Earbuds", "en"),
        ("Podcasts", "Startup Founders", "en"),
        ("Gaming", "Unreal Engine 5", "en")
    ]

    for genre, interest, lang in genres_to_test:
        suggestions = algo_analyzer.suggest_algorithm_topics(
            genre=genre,
            interest=interest,
            language=lang,
            target_goal="balanced",
            count=3
        )
        assert len(suggestions) == 3
        for s in suggestions:
            assert isinstance(s, AlgorithmTopicSuggestion)
            assert 0 <= s.reach_velocity_score <= 100
            assert 0 <= s.monetization_score <= 100
            assert s.estimated_rpm_usd > 0
            assert s.estimated_rpm_inr > 0
            assert len(s.title) > 10
            assert s.primary_traffic_source in ["Browse & Suggested", "YouTube Search & SEO"]
            assert len(s.sponsorship_angles) > 0


def test_algorithm_optimization_goals(algo_analyzer):
    """Verify that faster_reach prioritizes reach velocity while high_remuneration prioritizes RPM."""
    reach_suggs = algo_analyzer.suggest_algorithm_topics(
        genre="Tech",
        interest="Open Source LLM",
        language="en",
        target_goal="faster_reach",
        count=3
    )
    rpm_suggs = algo_analyzer.suggest_algorithm_topics(
        genre="Tech",
        interest="Open Source LLM",
        language="en",
        target_goal="high_remuneration",
        count=3
    )

    assert len(reach_suggs) == 3
    assert len(rpm_suggs) == 3
    # First reach suggestion should have high reach velocity
    assert reach_suggs[0].reach_velocity_score >= 70
    # First RPM suggestion should have high estimated RPM
    assert rpm_suggs[0].estimated_rpm_usd >= 14.0


def test_channel_studio_analyzer_handle_samples(studio_analyzer):
    """Test channel studio auditing on diverse creator channels (Tech, Tamil, Gaming)."""
    test_channels = [
        "@TamilTechOfficial",
        "@MKBHD",
        "@Fireship",
        "@IndieDeveloper"
    ]

    for ch in test_channels:
        report = studio_analyzer.audit_channel_by_handle(ch, max_videos=6)
        assert isinstance(report, ChannelAuditReport)
        assert report.channel_title == ch
        assert report.subscriber_count > 0
        assert 0 <= report.overall_health_score <= 100
        assert report.grade in ["A+", "A", "B", "C", "F"]
        assert len(report.metrics_breakdown) >= 4
        assert len(report.quick_wins) > 0
        assert len(report.algorithmic_growth_actions) > 0
        assert len(report.remuneration_monetization_actions) > 0
        assert len(report.optimized_channel_description) > 50
        assert len(report.recommended_channel_keywords) >= 5


def test_channel_studio_analyzer_json_export(studio_analyzer):
    """Test channel studio auditing from uploaded YouTube Studio JSON export."""
    mock_export = {
        "channel_id": "UC_TEST123",
        "title": "AI Lab Official",
        "subscriber_count": 85000,
        "videos": [
            {
                "video_id": "v1",
                "title": "Top 10 Local AI Models for 2026 [Tested & Ranked]",
                "description": "In-depth testing. Contact: partnerships@ailab.com",
                "published_at": "2026-11-20T10:00:00Z",
                "views": 42000,
                "likes": 2100,
                "comments": 310,
                "views_per_sub_ratio": 0.494
            },
            {
                "video_id": "v2",
                "title": "Why Python 3.14 Changes Everything",
                "description": "Benchmark tests. Link: amzn.to/gear",
                "published_at": "2026-11-13T10:00:00Z",
                "views": 28000,
                "likes": 1400,
                "comments": 180,
                "views_per_sub_ratio": 0.329
            }
        ]
    }

    report = studio_analyzer.audit_studio_export_json(json.dumps(mock_export))
    assert report.channel_title == "AI Lab Official"
    assert report.overall_health_score >= 70
    assert report.grade in ["A+", "A", "B"]
    assert report.branding_seo_score >= 60  # Has email and affiliate links


def test_api_algorithm_and_channel_audit():
    """Verify FastAPI endpoints for algorithm-suggest and channel-audit."""
    client = TestClient(app)

    # 1. Algorithm Suggest
    resp_algo = client.post(
        "/api/ideas/algorithm-suggest",
        json={
            "genre": "Tech & AI Engineering",
            "interest": "Video Editing AI",
            "language": "en",
            "target_goal": "faster_reach",
            "count": 4
        }
    )
    assert resp_algo.status_code == 200
    data_algo = resp_algo.json()
    assert "suggestions" in data_algo
    assert len(data_algo["suggestions"]) == 4
    assert data_algo["suggestions"][0]["reach_velocity_score"] > 0

    # 2. Channel Audit
    resp_aud = client.post(
        "/api/ideas/channel-audit",
        json={
            "channel_handle_or_id": "@TamilTechOfficial",
            "max_videos": 5
        }
    )
    assert resp_aud.status_code == 200
    data_aud = resp_aud.json()
    assert data_aud["channel_title"] == "@TamilTechOfficial"
    assert "overall_health_score" in data_aud
    assert "quick_wins" in data_aud
    assert len(data_aud["metrics_breakdown"]) == 4
