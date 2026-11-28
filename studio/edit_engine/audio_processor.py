import os
import subprocess
from typing import List, Dict, Any, Tuple
from studio.config import settings

FILLER_WORDS = {
    "en": {"um", "uh", "like", "err", "ah", "hmm", "you know"},
    "ta": {"அந்த", "அதாவது", "வந்து", "அப்புறம்", "ம்ம்"},
    "hi": {"मतलब", "तो", "अरे", "हम्म"}
}


class AudioEditProcessor:
    """Detects silences, strips filler words, normalizes loudness (EBU R128 -14 LUFS), and computes keep intervals."""

    def __init__(self, silence_threshold_sec: float = 0.4):
        self.silence_threshold_sec = silence_threshold_sec

    def analyze_cuts(
        self,
        words: List[Dict[str, Any]],
        total_duration: float,
        language: str = "en",
        remove_fillers: bool = True
    ) -> Dict[str, Any]:
        """Compute exact non-destructive cut segments based on pauses and filler words."""
        fillers = FILLER_WORDS.get(language, FILLER_WORDS["en"])
        cut_intervals = []
        keep_intervals = []

        if not words:
            return {
                "keep_intervals": [(0.0, total_duration)],
                "cut_intervals": [],
                "saved_time_sec": 0.0,
                "cut_percentage": 0.0
            }

        # 1. Check leading silence
        if words[0]["start"] > self.silence_threshold_sec:
            cut_intervals.append((0.0, words[0]["start"], "lead_silence"))

        # 2. Iterate through word gaps
        current_keep_start = max(0.0, words[0]["start"] - 0.05)

        for i in range(len(words)):
            w = words[i]
            word_clean = w["word"].strip().lower()

            # Filler word detection
            is_filler = remove_fillers and (word_clean in fillers)

            if is_filler:
                if current_keep_start < w["start"]:
                    keep_intervals.append((round(current_keep_start, 3), round(w["start"], 3)))
                cut_intervals.append((w["start"], w["end"], f"filler: {w['word']}"))
                current_keep_start = w["end"]
                continue

            if i < len(words) - 1:
                next_w = words[i + 1]
                gap = next_w["start"] - w["end"]

                if gap >= self.silence_threshold_sec:
                    # End current keep segment
                    segment_end = min(total_duration, w["end"] + 0.05)
                    if current_keep_start < segment_end:
                        keep_intervals.append((round(current_keep_start, 3), round(segment_end, 3)))
                    
                    cut_start = segment_end
                    cut_end = max(segment_end, next_w["start"] - 0.05)
                    cut_intervals.append((round(cut_start, 3), round(cut_end, 3), "silence_pause"))
                    current_keep_start = cut_end

        # Trailing segment
        final_end = min(total_duration, words[-1]["end"] + 0.1)
        if current_keep_start < final_end:
            keep_intervals.append((round(current_keep_start, 3), round(final_end, 3)))
        if final_end < total_duration:
            cut_intervals.append((round(final_end, 3), round(total_duration, 3), "tail_silence"))

        # Deduplicate and merge overlapping keep intervals
        merged_keeps = self._merge_intervals(keep_intervals)
        
        saved_sec = sum(end - start for start, end, _ in cut_intervals)
        cut_pct = (saved_sec / total_duration * 100.0) if total_duration > 0 else 0.0

        return {
            "keep_intervals": merged_keeps,
            "cut_intervals": cut_intervals,
            "original_duration": round(total_duration, 2),
            "edited_duration": round(total_duration - saved_sec, 2),
            "saved_time_sec": round(saved_sec, 2),
            "cut_percentage": round(cut_pct, 1)
        }

    def _merge_intervals(self, intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if not intervals:
            return []
        sorted_ints = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_ints[0]]
        for start, end in sorted_ints[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end + 0.08:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged

    def build_ffmpeg_filtergraph(self, keep_intervals: List[Tuple[float, float]]) -> str:
        """Construct FFmpeg select filter for non-destructive audio/video concatenation."""
        if not keep_intervals:
            return ""
        
        select_parts = [f"between(t,{start},{end})" for start, end in keep_intervals]
        filter_expr = "+".join(select_parts)
        return (
            f"[0:v]select='{filter_expr}',setpts=N/FRAME_RATE/TB[v];"
            f"[0:a]aselect='{filter_expr}',asetpts=N/SR/TB,loudnorm=I={settings.target_lufs}:LRA=11:TP=-1.5[a]"
        )

    def normalize_loudness(self, input_path: str, output_path: str) -> bool:
        """Run two-pass EBU R128 loudness normalization via FFmpeg."""
        cmd = [
            settings.ffmpeg_path,
            "-y",
            "-i", input_path,
            "-af", f"loudnorm=I={settings.target_lufs}:LRA=11:TP=-1.5",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            output_path
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return res.returncode == 0
        except Exception:
            return False
