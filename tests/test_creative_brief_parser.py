import os
import pytest
from studio.edit_engine.human_editor_engine import (
    HumanVideoEditor,
    VideoOutlinePlan,
    VisualEffectItem,
    CreativeBriefParser,
    HumanEditMasterResult
)
from studio.edit_engine.media_downloader import MediaDownloader


def test_parse_english_creative_brief():
    """Verify parsing of a natural language creative brief in English."""
    prompt = (
        "Make this video feel like a Vox documentary under 7.5 minutes. "
        "Start with an intro title '2026 AI REALITY CHECK' with a whoosh SFX. "
        "Remove all my stumbles and hesitations with conversational breathing room. "
        "When I mention 'offline', pop up a graphic on top right saying '100% LOCAL NEURAL ENGINE' with a pop sound. "
        "When I say 'pipeline', show a lower-third callout saying 'REAL-TIME RENDER' with a ding sound. "
        "Add dynamic zooms on cut points. "
        "Finish with a subscribe outro 'JOIN THE REVOLUTION' for @TechCreatorOfficial with a chime sound."
    )

    plan = CreativeBriefParser.parse_prompt_to_plan(
        prompt=prompt,
        default_title="Default Title",
        default_handle="@Default",
        default_niche="Tech"
    )

    assert isinstance(plan, VideoOutlinePlan)
    assert plan.editorial_style == "Cinematic Documentary" or "Vox" in plan.editorial_style
    assert plan.pacing_tightness == "conversational_human"
    assert plan.target_duration_mins == 7.5
    assert plan.enable_retake_purge is True
    assert plan.enable_multicam_zoom is True
    
    # Intro
    assert plan.enable_intro_hook is True
    assert plan.intro_headline == "2026 AI REALITY CHECK"
    assert plan.intro_sfx == "whoosh"

    # Overlays
    assert len(plan.visual_effects) >= 2
    kw1 = next((e for e in plan.visual_effects if e.trigger_keyword_or_topic == "offline"), None)
    assert kw1 is not None
    assert "LOCAL" in kw1.text_content
    assert kw1.position == "top_right"
    assert kw1.sound_effect == "pop"

    kw2 = next((e for e in plan.visual_effects if e.trigger_keyword_or_topic == "pipeline"), None)
    assert kw2 is not None
    assert "RENDER" in kw2.text_content
    assert kw2.position == "lower_third"
    assert kw2.sound_effect == "ding"

    # Outro
    assert plan.enable_outro_cta is True
    assert plan.outro_headline == "JOIN THE REVOLUTION"
    assert plan.outro_channel_handle == "@TechCreatorOfficial"
    assert plan.outro_sfx == "ding"


def test_parse_tamil_creative_brief():
    """Verify parsing of a natural language creative brief in Tamil."""
    prompt = (
        "இந்த வீடியோவை Vox ஸ்டைலில் 8.5 நிமிடத்திற்குள் எடிட் பண்ணுங்க. "
        "ஆரம்பத்தில் '2026 உண்மை நிலவரம்' என்று whoosh சத்தத்துடன் வரட்டும். "
        "நான் 'test' என்று பேசும்போது 'நேரடி சோதனை' என்ற கிராபிக்ஸ் வரணும். "
        "இறுதியில் @TamilTech சேனலை சப்ஸ்கிரைப் பண்ண சொல்லி 'SUBSCRIBE FOR PART 2' என்று ding சத்தத்துடன் முடிக்கவும்."
    )

    plan = CreativeBriefParser.parse_prompt_to_plan(
        prompt=prompt,
        default_title="Tamil Video",
        default_handle="@Creator",
        default_niche="Tamil Tech"
    )

    assert plan.editorial_style == "Vox Dynamic Explainer"
    assert plan.target_duration_mins == 8.5
    assert plan.intro_headline == "2026 உண்மை நிலவரம்"
    assert plan.intro_sfx == "whoosh"
    assert len(plan.visual_effects) >= 1
    assert plan.visual_effects[0].trigger_keyword_or_topic == "test"
    assert plan.visual_effects[0].text_content == "நேரடி சோதனை"
    assert plan.outro_channel_handle == "@TamilTech"
    assert plan.outro_headline == "SUBSCRIBE FOR PART 2"


def test_parse_full_polish_brief():
    """Verify that 'full polish' or 'keep all' keeps target_duration_mins as None."""
    prompt = "Edit this raw recording with full polish. Keep all content, only cut retakes and dead air."
    plan = CreativeBriefParser.parse_prompt_to_plan(prompt)
    assert plan.target_duration_mins is None


def test_edit_video_from_prompt_e2e():
    """Verify end-to-end execution of edit_video_from_prompt on real sample media."""
    downloader = MediaDownloader()
    sample = downloader.download_media("tech_review")
    raw_path = sample["video_path"]
    assert os.path.exists(raw_path)

    editor = HumanVideoEditor()
    prompt = (
        "Make this a high-energy Vox explainer under 0.4 minutes. "
        "Start with '2026 REALITY TEST' with a whoosh. "
        "When I mention 'test', pop up 'BENCHMARK LAB DATA' with a pop sound. "
        "End with 'SUBSCRIBE FOR PART 2' for @TestCreator with a ding."
    )

    plan, res = editor.edit_video_from_prompt(
        raw_video_path=raw_path,
        user_prompt=prompt,
        default_title="E2E Prompt Edit Test",
        language="en",
        output_name="test_prompt_e2e_master"
    )

    assert isinstance(plan, VideoOutlinePlan)
    assert isinstance(res, HumanEditMasterResult)
    assert os.path.exists(res.rendered_youtube_ready_mp4)
    assert os.path.getsize(res.rendered_youtube_ready_mp4) > 1000
    assert os.path.exists(res.davinci_fcpxml_path)
    assert os.path.exists(res.cmx_edl_path)
    assert os.path.exists(res.subtitles_ass_path)
    assert res.final_duration_sec > 0
    assert res.overlays_applied_count >= 1
    assert "chapters" in res.youtube_upload_pack["description"].lower() or "00:00" in res.youtube_upload_pack["description"]
