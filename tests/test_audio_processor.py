import pytest
from studio.edit_engine.audio_processor import AudioEditProcessor


def test_silence_and_filler_removal():
    processor = AudioEditProcessor(silence_threshold_sec=0.3)
    sample_words = [
        {"word": "Hello", "start": 0.5, "end": 0.8},
        {"word": "world", "start": 0.85, "end": 1.2},
        # 1.0s silence gap
        {"word": "um", "start": 2.2, "end": 2.6},  # filler
        {"word": "this", "start": 2.7, "end": 3.0},
        {"word": "is", "start": 3.05, "end": 3.2},
        {"word": "great", "start": 3.25, "end": 3.7}
    ]
    res = processor.analyze_cuts(sample_words, total_duration=4.5, language="en", remove_fillers=True)
    assert res["saved_time_sec"] > 0
    assert len(res["keep_intervals"]) >= 1
    assert any("filler" in r for _, _, r in res["cut_intervals"])


def test_ffmpeg_filtergraph_builder():
    processor = AudioEditProcessor()
    keeps = [(0.5, 1.2), (2.7, 3.7)]
    fg = processor.build_ffmpeg_filtergraph(keeps)
    assert "between(t,0.5,1.2)" in fg
    assert "loudnorm=" in fg
