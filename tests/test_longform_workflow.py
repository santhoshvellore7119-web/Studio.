import pytest
from studio.edit_engine.templates import TemplateManager, ULTRA_LONGFORM_MASTERCLASS_TEMPLATE
from studio.edit_engine.rough_cutter import RoughCutter
from studio.edit_engine.fcpxml_exporter import DaVinciExporter
from studio.idea_engine.scriptwriter import RetentionScriptwriter
from studio.training.dataset_generator import LargeScaleDatasetGenerator


def test_ultra_longform_template_registered():
    tm = TemplateManager()
    template = tm.get_template("ultra_longform")
    assert template.id == "ultra_longform"
    assert template.silence_threshold_sec == 0.42
    assert template.broll_interval_sec == 45.0
    assert template.caption_style == "clean_lower_third"


def test_ultra_longform_rough_cut_30min():
    cutter = RoughCutter()
    # Simulate 30-minute video (1800s)
    words = []
    curr = 0.5
    for i in range(120):
        words.append({"word": f"word_{i}", "start": round(curr, 2), "end": round(curr + 0.4, 2)})
        curr += 0.4 + (0.5 if i % 4 == 0 else 0.05)

    manifest = cutter.create_rough_cut(
        media_path="masterclass_30min.mp4",
        template=ULTRA_LONGFORM_MASTERCLASS_TEMPLATE,
        language="en"
    )
    # Verify chapters
    chapters = manifest["chapters"]
    assert len(chapters) >= 3
    # Check that timecodes are formatted
    assert any(":" in ch["timestamp"] for ch in chapters)


def test_ultra_longform_rough_cut_2hours():
    cutter = RoughCutter()
    # Test 2-hour duration (7200 seconds)
    duration_2h = 7200.0
    dummy_words = [
        {"word": "Welcome", "start": 0.5, "end": 1.0},
        {"word": "to", "start": 1.05, "end": 1.2},
        {"word": "this", "start": 1.25, "end": 1.5},
        {"word": "two", "start": 1.55, "end": 1.8},
        {"word": "hour", "start": 1.85, "end": 2.2},
        {"word": "masterclass", "start": 2.25, "end": 2.9}
    ]
    chapters = cutter._detect_chapters(dummy_words, duration_2h)
    assert len(chapters) >= 10
    # Verify hour formatted timecodes appear
    hour_chapters = [ch for ch in chapters if ch["timestamp"].count(":") == 2]
    assert len(hour_chapters) > 0
    assert any("01:" in ch["timestamp"] for ch in hour_chapters)


def test_ultra_longform_fcpxml_export(tmp_path):
    exporter = DaVinciExporter(fps=24, width=1920, height=1080)
    # Generate 150 cuts spanning 3600 seconds (1 hour)
    keeps = []
    cursor = 0.0
    for i in range(150):
        cut_dur = 20.0
        keeps.append((round(cursor, 2), round(cursor + cut_dur, 2)))
        cursor += cut_dur + 2.0

    xml = exporter.generate_fcpxml("podcast_1hour.mp4", keeps, project_name="1_Hour_Podcast")
    assert "<!DOCTYPE fcpxml>" in xml
    assert 'name="Cut 001"' in xml
    assert 'name="Cut 150"' in xml
    assert "</spine>" in xml

    out_file = tmp_path / "longform_timeline.fcpxml"
    out_file.write_text(xml, encoding="utf-8")
    assert out_file.exists()


def test_ultra_longform_scriptwriter():
    writer = RetentionScriptwriter()
    res = writer.generate_script(
        title="Complete Full-Stack & Local AI Masterclass",
        video_type="Ultra Long-Form Masterclass (30–120 min)",
        language="en"
    )
    assert res["video_type"] == "Ultra Long-Form"
    assert res["estimated_duration_sec"] >= 2700
    assert len(res["hook_alternatives"]) >= 1


def test_ultra_longform_dataset_generator():
    gen = LargeScaleDatasetGenerator()
    dataset = gen.generate_dataset(n_samples=100)
    longform_samples = [d for d in dataset if d["duration_seconds"] >= 2700]
    assert len(longform_samples) > 0
    # Verify some samples reach 1-2 hours
    max_duration = max(d["duration_seconds"] for d in dataset)
    assert max_duration >= 3600
