import pytest
from studio.edit_engine.subtitle_generator import SubtitleGenerator


def test_srt_generation():
    gen = SubtitleGenerator(words_per_line=3)
    sample_words = [
        {"word": "Welcome", "start": 0.1, "end": 0.5},
        {"word": "back", "start": 0.55, "end": 0.9},
        {"word": "creators", "start": 0.95, "end": 1.4},
        {"word": "today", "start": 1.5, "end": 1.9}
    ]
    srt = gen.generate_srt(sample_words)
    assert "00:00:00,100 --> 00:00:01,400" in srt
    assert "Welcome back creators" in srt


def test_ass_karaoke_generation():
    gen = SubtitleGenerator()
    sample_words = [
        {"word": "Stop", "start": 0.1, "end": 0.4},
        {"word": "doing", "start": 0.45, "end": 0.8},
        {"word": "this", "start": 0.85, "end": 1.1}
    ]
    ass = gen.generate_karaoke_ass(sample_words)
    assert "[Script Info]" in ass
    assert "[V4+ Styles]" in ass
    assert "\\k" in ass  # Karaoke duration tags
