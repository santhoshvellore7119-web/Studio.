import pytest
from studio.idea_engine.scriptwriter import RetentionScriptwriter


def test_script_generation_english():
    writer = RetentionScriptwriter()
    title = "I Tested 7 Budget AI Tools for 30 Days"
    res = writer.generate_script(title, language="en", video_type="Long-form")
    assert "hook_text" in res
    assert len(res["hook_alternatives"]) >= 3
    assert len(res["visual_cues"]) >= 1
    assert len(res["sfx_cues"]) >= 1
    assert res["estimated_duration_sec"] > 0


def test_script_generation_tamil():
    writer = RetentionScriptwriter()
    title = "₹15,000-க்கு Best Editing PC Build"
    res = writer.generate_script(title, language="ta", video_type="Shorts")
    assert "hook_text" in res
    assert len(res["hook_alternatives"]) >= 1
    assert res["language"] == "ta"
    assert "Shorts" in res["video_type"]
