import pytest
import json
from pathlib import Path
from studio.database.session import SessionLocal, init_db
from studio.personalization.persona_engine import PersonaEngine
from studio.personalization.style_transfer import StyleTransferInjector


def test_get_or_create_profile():
    init_db()
    db = SessionLocal()
    engine = PersonaEngine()
    profile = engine.get_or_create_profile(db, user_id="test_creator_01")
    assert profile.user_id == "test_creator_01"
    assert profile.primary_language == "ta"
    assert profile.avg_hook_words > 0
    assert len(json.loads(profile.signature_catchphrases)) > 0
    assert len(json.loads(profile.forbidden_words)) > 0
    db.close()


def test_learn_from_edit():
    init_db()
    db = SessionLocal()
    engine = PersonaEngine()
    user_id = "test_creator_learn"

    orig = (
        "In this video we will discuss the best budget graphics cards.\n"
        "Welcome back to another video friends.\n"
        "Let us look at the specs."
    )
    edited = (
        "₹15,000-க்கு Best GPU வாங்கலாமா? 2026 Reality Test முடிவுகள் இதோ!\n"
        "நேர்மையா பேசுவோம் நண்பர்களே.\n"
        "Let us look at the specs."
    )

    result = engine.learn_from_edit(db, user_id, orig, edited)
    assert result["total_revisions_learned"] >= 1

    profile = engine.get_or_create_profile(db, user_id)
    forbidden = json.loads(profile.forbidden_words)
    signatures = json.loads(profile.signature_catchphrases)

    # Check that deleted phrases were added to forbidden rules
    assert any("In this video" in f or "Welcome back" in f for f in forbidden)
    # Check that added phrases were captured
    assert any("2026 Reality Test" in s or "நேர்மையா" in s for s in signatures)
    db.close()


def test_clone_from_past_transcripts():
    init_db()
    db = SessionLocal()
    engine = PersonaEngine()
    user_id = "test_creator_clone"

    t1 = "வணக்கம் நண்பர்களே! இன்னைக்கு நாம் பார்க்க போறது மிக முக்கியமான ஒரு உண்மை சோதனை."
    t2 = "வணக்கம் நண்பர்களே! இன்னைக்கு நாம் பார்க்க போறது பட்ஜெட் எடிட்டிங் பிசி பில்ட்."

    res = engine.clone_from_past_transcripts(db, user_id, [t1, t2])
    assert res["status"] == "style_cloned"
    assert res["samples_analyzed"] == 2
    assert res["signature_phrases_count"] >= 1

    profile = engine.get_or_create_profile(db, user_id)
    signatures = json.loads(profile.signature_catchphrases)
    assert any("வணக்கம்" in s for s in signatures)
    db.close()


def test_style_transfer_prompt_building():
    init_db()
    db = SessionLocal()
    engine = PersonaEngine()
    injector = StyleTransferInjector()

    profile = engine.get_or_create_profile(db, user_id="test_prompt_user")
    prompt_context = injector.build_personalized_prompt_context(profile)
    assert "CREATOR PERSONALIZATION DIRECTIVE: MATCH TO A T" in prompt_context
    assert "STRICT FORBIDDEN CONSTRAINTS" in prompt_context
    assert str(profile.avg_hook_words) in prompt_context
    db.close()


def test_modelfile_generation():
    init_db()
    db = SessionLocal()
    engine = PersonaEngine()
    injector = StyleTransferInjector()

    profile = engine.get_or_create_profile(db, user_id="test_modelfile_user")
    mf_path = injector.generate_creator_modelfile(profile)
    assert Path(mf_path).exists()
    content = Path(mf_path).read_text(encoding="utf-8")
    assert f"FROM {profile.primary_language}" or "FROM" in content
    assert "SYSTEM" in content
    assert "Signature catchphrases" in content
    db.close()
