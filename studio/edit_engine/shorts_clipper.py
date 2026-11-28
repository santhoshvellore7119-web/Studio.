import re
from typing import List, Dict, Any


class ShortsClipper:
    """Detects high-arousal, standalone 30-60 second narrative clips for YouTube Shorts."""

    def __init__(self, min_duration: float = 20.0, max_duration: float = 60.0):
        self.min_duration = min_duration
        self.max_duration = max_duration

    def find_shorts_candidates(
        self,
        words: List[Dict[str, Any]],
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Extract candidate clips from word stream based on speech cadence and retention hooks."""
        if not words or words[-1]["end"] < self.min_duration:
            return []

        candidates = []
        n_words = len(words)

        # Sliding window over words
        step = 15
        for i in range(0, n_words, step):
            start_word = words[i]
            clip_start = start_word["start"]
            
            # Find end word within max_duration
            for j in range(i + 20, n_words):
                end_word = words[j]
                duration = end_word["end"] - clip_start

                if duration >= self.min_duration and duration <= self.max_duration:
                    clip_words = words[i:j + 1]
                    clip_text = " ".join(w["word"] for w in clip_words)

                    # Score the candidate
                    score = self._score_clip(clip_words, clip_text, duration)
                    candidates.append({
                        "start": round(clip_start, 2),
                        "end": round(end_word["end"], 2),
                        "duration": round(duration, 2),
                        "word_count": len(clip_words),
                        "score": round(score, 2),
                        "preview_text": clip_text[:120] + "...",
                        "suggested_title": self._generate_short_title(clip_text)
                    })

                elif duration > self.max_duration:
                    break

        # Deduplicate overlapping clips
        candidates.sort(key=lambda x: x["score"], reverse=True)
        filtered = []
        for cand in candidates:
            # Check overlap with existing
            overlap = any(
                abs(cand["start"] - f["start"]) < 10.0 for f in filtered
            )
            if not overlap:
                filtered.append(cand)
            if len(filtered) >= top_k:
                break

        return filtered

    def _score_clip(self, words: List[Dict[str, Any]], text: str, duration: float) -> float:
        """Heuristic scoring based on speech rate, hook indicators, and punchy endings."""
        # 1. Speaking rate (words per minute): 140 - 180 wpm is ideal for viral shorts
        wpm = (len(words) / duration) * 60.0
        rate_score = 1.0 - min(abs(wpm - 160.0) / 100.0, 0.5)

        # 2. Hook density in the first 5 seconds
        first_5s_words = [w["word"].lower() for w in words if w["start"] - words[0]["start"] <= 5.0]
        hook_triggers = ["why", "stop", "never", "secret", "best", "mistake", "how", "watch", "உண்மை", "தப்பு"]
        has_hook = 1.0 if any(t in first_5s_words for t in hook_triggers) else 0.0

        # 3. Punchy ending punctuation
        has_conclusion = 1.0 if text.strip().endswith((".", "!", "?")) else 0.4

        total_score = (rate_score * 0.4) + (has_hook * 0.4) + (has_conclusion * 0.2)
        return total_score * 10.0

    def _generate_short_title(self, text: str) -> str:
        words = text.split()[:6]
        return " ".join(words) + " 🤯 #Shorts"
