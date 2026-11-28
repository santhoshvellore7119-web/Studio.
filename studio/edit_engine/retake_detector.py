import re
from typing import List, Dict, Any, Tuple, Optional
from pydantic import BaseModel, Field


class EliminatedTake(BaseModel):
    take_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    spoken_text: str
    reason: str  # "false_start_abort", "repeated_take_overlap", "restarted_sentence"
    replaced_by_take_text: Optional[str] = None


class RetakeDetectionResult(BaseModel):
    total_segments_analyzed: int
    approved_segments_count: int
    eliminated_takes_count: int
    time_saved_sec: float
    eliminated_takes: List[EliminatedTake]
    approved_intervals: List[Tuple[float, float]]
    approved_words: List[Dict[str, Any]]


class RetakeDetector:
    """Detects and eliminates false starts, stumbles, and multiple takes of the same sentence

    from raw creator footage, keeping only the final clean take.
    """

    ABORT_KEYWORDS_EN = [
        "wait", "no", "let me start again", "let me redo", "scratch that",
        "sorry", "cut", "again", "start over", "let me try that again", "oops"
    ]

    ABORT_KEYWORDS_TA = [
        "இருங்க", "திரும்ப", "இல்லை", "தப்பா சொல்லிட்டேன்", "wait", "மறுபடியும்", "அடடா"
    ]

    def __init__(self, similarity_threshold: float = 0.45):
        self.similarity_threshold = similarity_threshold

    def group_words_into_sentences(self, words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Groups word tokens into coherent sentences based on punctuation and speech pauses."""
        if not words:
            return []

        sentences = []
        curr_words = []
        curr_start = words[0]["start"]

        for i, w in enumerate(words):
            curr_words.append(w)
            # Sentence boundary if word ends with punctuation or pause to next word > 0.65s
            word_text = w["word"].strip()
            ends_punct = word_text.endswith((".", "!", "?"))
            pause_next = False
            if i < len(words) - 1:
                pause_next = (words[i+1]["start"] - w["end"]) > 0.65

            if ends_punct or pause_next or i == len(words) - 1:
                s_text = " ".join(item["word"] for item in curr_words).strip()
                s_end = curr_words[-1]["end"]
                sentences.append({
                    "start": curr_start,
                    "end": s_end,
                    "text": s_text,
                    "words": list(curr_words),
                    "duration": round(s_end - curr_start, 2)
                })
                curr_words = []
                if i < len(words) - 1:
                    curr_start = words[i+1]["start"]

        return sentences

    def _token_jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """Computes word-level Jaccard similarity between two spoken segments."""
        set_a = set(re.findall(r"\w+", text_a.lower()))
        set_b = set(re.findall(r"\w+", text_b.lower()))
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        return intersection / union if union > 0 else 0.0

    def _has_prefix_overlap(self, text_a: str, text_b: str, min_words: int = 3) -> bool:
        """Checks if two spoken takes begin with identical opening words (e.g. false starts)."""
        tokens_a = re.findall(r"\w+", text_a.lower())
        tokens_b = re.findall(r"\w+", text_b.lower())
        if len(tokens_a) >= min_words and len(tokens_b) >= min_words:
            return tokens_a[:min_words] == tokens_b[:min_words]
        return False

    def detect_and_purge_retakes(
        self,
        words: List[Dict[str, Any]],
        language: str = "en"
    ) -> RetakeDetectionResult:
        """Scans transcript sequentially. When consecutive segments share high similarity

        or false-start markers, discards earlier takes and preserves the final successful take.
        """
        sentences = self.group_words_into_sentences(words)
        if not sentences:
            return RetakeDetectionResult(
                total_segments_analyzed=0,
                approved_segments_count=0,
                eliminated_takes_count=0,
                time_saved_sec=0.0,
                eliminated_takes=[],
                approved_intervals=[],
                approved_words=[]
            )

        abort_keywords = self.ABORT_KEYWORDS_TA if language in ["ta", "tamil"] else self.ABORT_KEYWORDS_EN
        eliminated: List[EliminatedTake] = []
        is_discarded = [False] * len(sentences)

        for i in range(len(sentences) - 1):
            curr_s = sentences[i]
            next_s = sentences[i + 1]

            curr_text_lower = curr_s["text"].lower()

            # 1. False start abort keyword check (e.g. "...wait let me redo that")
            has_abort_kw = any(kw in curr_text_lower for kw in abort_keywords)
            
            # 2. Vocabulary similarity & Prefix overlap with next take
            similarity = self._token_jaccard_similarity(curr_s["text"], next_s["text"])
            prefix_match = self._has_prefix_overlap(curr_s["text"], next_s["text"], min_words=2)

            if has_abort_kw or similarity >= self.similarity_threshold or prefix_match:
                is_discarded[i] = True
                reason = "false_start_abort" if has_abort_kw else ("repeated_take_overlap" if similarity >= self.similarity_threshold else "restarted_sentence")
                eliminated.append(EliminatedTake(
                    take_index=i + 1,
                    start_sec=curr_s["start"],
                    end_sec=curr_s["end"],
                    duration_sec=curr_s["duration"],
                    spoken_text=curr_s["text"],
                    reason=reason,
                    replaced_by_take_text=next_s["text"]
                ))

        # Compile approved segments
        approved_intervals = []
        approved_words = []
        time_saved = sum(e.duration_sec for e in eliminated)

        for i, s in enumerate(sentences):
            if not is_discarded[i]:
                approved_intervals.append((s["start"], s["end"]))
                approved_words.extend(s["words"])

        return RetakeDetectionResult(
            total_segments_analyzed=len(sentences),
            approved_segments_count=len(approved_intervals),
            eliminated_takes_count=len(eliminated),
            time_saved_sec=round(time_saved, 2),
            eliminated_takes=eliminated,
            approved_intervals=approved_intervals,
            approved_words=approved_words
        )
