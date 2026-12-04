import math
from typing import List, Dict, Any


def format_srt_timestamp(seconds: float) -> str:
    """Format float seconds to SRT time string (00:00:00,000)."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_ass_timestamp(seconds: float) -> str:
    """Format float seconds to ASS time string (0:00:00.00)."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    return f"{hrs:01d}:{mins:02d}:{secs:02d}.{centis:02d}"


class SubtitleGenerator:
    """Generates clean SRT and animated ASS Karaoke subtitles from word-level timestamps."""

    def __init__(self, words_per_line: int = 4):
        self.words_per_line = words_per_line

    def generate_srt(self, words: List[Dict[str, Any]]) -> str:
        """Generate standard SRT format."""
        if not words:
            return ""

        srt_blocks = []
        block_idx = 1

        for i in range(0, len(words), self.words_per_line):
            chunk = words[i:i + self.words_per_line]
            start_str = format_srt_timestamp(chunk[0]["start"])
            end_str = format_srt_timestamp(chunk[-1]["end"])
            text = " ".join(w["word"] for w in chunk)

            srt_blocks.append(f"{block_idx}\n{start_str} --> {end_str}\n{text}\n")
            block_idx += 1

        return "\n".join(srt_blocks)

    def generate_karaoke_ass(
        self,
        words: List[Dict[str, Any]],
        video_width: int = 1920,
        video_height: int = 1080,
        font_name: str = "Nirmala UI",
        font_size: int = 58
    ) -> str:
        """
        Generate Advanced SubStation Alpha (.ass) subtitle file with word-by-word
        karaoke glowing highlight effect supporting Unicode/multilingual scripts across 16:9 and 9:16 video.
        """
        margin_v = 280 if video_height > video_width else 72
        header = f"""[Script Info]
Title: Autonomous YouTube Studio Multilingual Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: {video_width}
PlayResY: {video_height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,40,40,{margin_v},1
Style: Highlight,{font_name},{font_size},&H0000F5FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,105,105,0,0,1,5,3,2,40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        dialogue_lines = []

        for i in range(0, len(words), self.words_per_line):
            chunk = words[i:i + self.words_per_line]
            start_time = format_ass_timestamp(chunk[0]["start"])
            end_time = format_ass_timestamp(chunk[-1]["end"])

            # Build karaoke timing tags: \k<duration_in_centiseconds>
            k_text_parts = []
            for w in chunk:
                duration_cs = max(10, int(round((w["end"] - w["start"]) * 100)))
                k_text_parts.append(f"{{\\k{duration_cs}}}{w['word']}")

            k_text = " ".join(k_text_parts)
            dialogue_lines.append(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{k_text}")

        return header + "\n".join(dialogue_lines) + "\n"
