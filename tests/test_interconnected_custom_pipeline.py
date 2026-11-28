import os
import json
import pytest
from studio.database.session import init_db, SessionLocal
from studio.database.models import CreatorProfile
from studio.personalization.persona_engine import PersonaEngine
from studio.personalization.style_transfer import StyleTransferInjector
from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer
from studio.idea_engine.generator import IdeaGenerator
from studio.idea_engine.scriptwriter import RetentionScriptwriter
from studio.training.dataset_generator import LargeScaleDatasetGenerator
from studio.training.trainer_harness import IterativeTrainingHarness

init_db()


def test_free_form_creator_dna_persistence():
    db = SessionLocal()
    try:
        engine = PersonaEngine()
        user_id = "test_custom_creator"
        
        # User freely enters custom genre, audience, tone, catchphrase and forbidden rules
        custom_genre = "Tamil Aerospace & Autonomous Drone Technology"
        target_audience = "Drone Engineers, College Researchers & Hardware Hobbyists"
        tone = "Highly technical yet punchy and energetic with Tanglish slang"
        signatures = ["வணக்கம் ட்ரோன் பிரியர்களே", "Flight Test Results 2026", "நேர்மையா டெஸ்ட் பண்ணுவோம்"]
        forbidden = ["Welcome guys", "In this video we will discuss", "வணக்கம் மக்களே"]

        profile = engine.update_creator_dna(
            db,
            user_id=user_id,
            custom_niche=custom_genre,
            target_audience=target_audience,
            tone_of_voice=tone,
            primary_language="ta",
            channel_handle="@TamilDronesOfficial",
            signature_catchphrases=signatures,
            forbidden_words=forbidden,
            silence_threshold_sec=0.28,
            preferred_broll_pace="split_screen",
            subtitle_font="Bebas Neue",
            subtitle_color="#FFD700"
        )

        assert profile.custom_niche == custom_genre
        assert profile.target_audience == target_audience
        assert profile.tone_of_voice == tone
        assert profile.silence_threshold_sec == 0.28
        assert profile.subtitle_font == "Bebas Neue"
        assert json.loads(profile.signature_catchphrases) == signatures
        assert json.loads(profile.forbidden_words) == forbidden

        # Verify StyleTransferInjector builds personalized context with these custom values
        injector = StyleTransferInjector()
        ctx = injector.build_personalized_prompt_context(profile)
        assert custom_genre in ctx
        assert target_audience in ctx
        assert tone in ctx
        assert "வணக்கம் ட்ரோன் பிரியர்களே" in ctx
        assert "Welcome guys" in ctx
    finally:
        db.close()


def test_algorithm_topic_radar_custom_genre_support():
    analyzer = YouTubeAlgorithmAnalyzer()
    custom_genre = "Tamil Aerospace & Autonomous Drone Technology"
    
    # 1. Custom monetization profile generation
    prof = analyzer.get_genre_profile(custom_genre)
    assert prof.niche == custom_genre
    assert prof.base_rpm_usd > 10.0  # Recognized hardware/drone/tech domain
    assert "High" in prof.cpm_tier
    assert len(prof.top_advertiser_categories) > 0

    # 2. Topic suggestions for custom genre
    suggestions = analyzer.suggest_algorithm_topics(
        genre=custom_genre,
        interest="FPV Long Range Drones",
        language="ta",
        target_goal="balanced",
        count=4
    )
    assert len(suggestions) == 4
    for s in suggestions:
        assert s.reach_velocity_score > 0
        assert s.estimated_rpm_usd > 0
        assert s.estimated_rpm_inr > 0
        assert "FPV Long Range Drones" in s.title or "Drone" in s.title or "₹" in s.title


def test_idea_engine_custom_genre_generation():
    generator = IdeaGenerator()
    custom_genre = "Tamil Aerospace & Autonomous Drone Technology"
    
    ideas = generator.generate_ideas(
        topic="Budget Autonomous Drones",
        niche=custom_genre,
        language="ta",
        audience="Hardware Builders",
        count=3
    )
    assert len(ideas) == 3
    for idea in ideas:
        assert len(idea["title"]) > 10
        assert idea["alpha_score"] > 0
        assert idea["niche"] == custom_genre


def test_retention_scriptwriter_inherits_custom_dna():
    db = SessionLocal()
    try:
        user_id = "test_custom_creator"
        writer = RetentionScriptwriter()
        
        script = writer.generate_script(
            title="₹15,000-க்கு Long Range Drone Build பண்ணலாமா? 2026 Flight Test!",
            niche="Tamil Aerospace & Autonomous Drone Technology",
            language="ta",
            video_type="Long-form (6-10 min)",
            target_audience="Drone Engineers & Hobbyists",
            db_session=db,
            user_id=user_id
        )

        assert "full_script_content" in script
        assert "hook_alternatives" in script
        assert len(script["hook_alternatives"]) >= 1
    finally:
        db.close()


def test_large_scale_training_custom_genre_adaptation():
    generator = LargeScaleDatasetGenerator()
    custom_genre = "Tamil Aerospace & Autonomous Drone Technology"
    
    dataset = generator.generate_dataset(n_samples=50, custom_genre=custom_genre)
    assert len(dataset) == 50
    # At least some samples explicitly reflect the custom genre
    matched = [d for d in dataset if custom_genre in d["genre"] or custom_genre in d["title"]]
    assert len(matched) > 0

    db = SessionLocal()
    try:
        harness = IterativeTrainingHarness()
        res = harness.run_training_simulation(
            db=db,
            n_samples=100,
            n_epochs=2,
            user_id="test_custom_creator",
            custom_genre=custom_genre
        )
        assert res["total_samples"] == 100
        assert len(res["epochs"]) == 2
        assert res["status"] == "training_complete"
        assert res["dpo_pairs_accumulated"] > 0
        assert "final_accuracy" in res
    finally:
        db.close()
