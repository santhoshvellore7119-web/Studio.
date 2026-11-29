import pytest
from studio.idea_engine.generator import IdeaGenerator
from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer


def test_universal_idea_generator_diverse_domains():
    """Verify that IdeaGenerator can brainstorm concepts across ANY arbitrary domain

    without falling back to rigid tech/developer templates.
    """
    gen = IdeaGenerator()

    # 1. Health & Nutrition
    health_ideas = gen.generate_ideas(
        topic="Can you build muscle on a purely plant-based vegan diet?",
        niche="Health & Fitness",
        language="en",
        count=4
    )
    assert len(health_ideas) == 4
    for idea in health_ideas:
        assert idea["alpha_score"] > 0
        assert "vegan" in idea["title"].lower() or "muscle" in idea["title"].lower() or "plant" in idea["title"].lower()
        # Verify it is not giving developer/coding boilerplate
        assert "api" not in idea["title"].lower()
        assert "developer" not in idea["title"].lower()

    # 2. Ancient History & Architecture
    history_ideas = gen.generate_ideas(
        topic="Chola Navy and ancient temple acoustic secrets",
        niche="History & Architecture",
        language="en",
        count=4
    )
    assert len(history_ideas) == 4
    for idea in history_ideas:
        assert "chola" in idea["title"].lower() or "temple" in idea["title"].lower() or "acoustic" in idea["title"].lower()
        assert "software" not in idea["title"].lower()

    # 3. Personal Finance & Wealth
    finance_ideas = gen.generate_ideas(
        topic="Index funds vs real estate rental properties in 2026",
        niche="Personal Finance",
        language="en",
        count=3
    )
    assert len(finance_ideas) == 3
    assert any("invest" in i["title"].lower() or "real estate" in i["title"].lower() or "funds" in i["title"].lower() for i in finance_ideas)

    # 4. DIY & Car Restoration
    auto_ideas = gen.generate_ideas(
        topic="Restoring an abandoned 1990 sports car in my backyard",
        niche="Automotive & DIY",
        language="en",
        count=3
    )
    assert len(auto_ideas) == 3
    assert any("restor" in i["title"].lower() or "car" in i["title"].lower() or "build" in i["title"].lower() for i in auto_ideas)

    # 5. Tamil Vernacular Wild Brainstorm
    tamil_ideas = gen.generate_ideas(
        topic="பழங்கால தஞ்சை பெரிய கோவில் ரகசியங்கள்",
        niche="தமிழ் வரலாறு & மர்மங்கள்",
        language="ta",
        count=4
    )
    assert len(tamil_ideas) == 4
    assert any("தஞ்சை" in i["title"] or "கோவில்" in i["title"] for i in tamil_ideas)


def test_algorithm_topic_radar_any_domain():
    """Verify algorithm analyzer generates domain-tailored suggestions for any interest."""
    analyzer = YouTubeAlgorithmAnalyzer()

    # Domain: Health
    health_suggs = analyzer.suggest_algorithm_topics(
        genre="Nutrition & Biohacking",
        interest="Intermittent fasting and cold plunges",
        language="en",
        count=3
    )
    assert len(health_suggs) == 3
    assert any("fasting" in s.title.lower() or "plunges" in s.title.lower() for s in health_suggs)
    assert "developer" not in health_suggs[0].title.lower()

    # Domain: History
    hist_suggs = analyzer.suggest_algorithm_topics(
        genre="Ancient Civilizations",
        interest="The Indus Valley script mystery",
        language="en",
        count=3
    )
    assert len(hist_suggs) == 3
    assert any("indus" in s.title.lower() or "script" in s.title.lower() for s in hist_suggs)
