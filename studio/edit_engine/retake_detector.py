import re
from typing import List, Dict, Any, Tuple, Optional
from pydantic import BaseModel, Field
from studio.edit_engine.multilingual_nlp import (
    MULTILINGUAL_ABORT_PHRASES,
    char_ngram_cosine,
    normalize_unicode,
    segment_words_into_sentences,
)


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
    across any language (English, Tamil, Hindi, Spanish, Japanese, Arabic, etc.) keeping only the final clean take.
    """

    ABORT_KEYWORDS_EN = [
        "wait a second", "wait let me", "no wait", "no let me", "let me start again",
        "let me redo", "scratch that", "sorry cut", "cut that", "try that again",
        "start over", "let me try that again", "oops", "redo that"
    ]

    ABORT_KEYWORDS_TA = [
        "இருங்க", "திரும்ப", "இல்லை இல்ல", "தப்பா சொல்லிட்டேன்", "மறுபடியும்", "அடடா"
    ]

    def __init__(self, similarity_threshold: float = 0.45):
        self.similarity_threshold = similarity_threshold

    def group_words_into_sentences(self, words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Groups word tokens into coherent sentences based on Unicode punctuation and speech pauses."""
        return segment_words_into_sentences(words, pause_threshold_sec=0.65)

    def _token_jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """Computes hybrid word Jaccard + character n-gram cosine similarity (works across any language/script)."""
        norm_a = normalize_unicode(text_a).lower()
        norm_b = normalize_unicode(text_b).lower()
        set_a = set(re.findall(r"[^\s\.,!?;:\"'।。？！؟]+", norm_a))
        set_b = set(re.findall(r"[^\s\.,!?;:\"'।。？！؟]+", norm_b))
        jacc = (len(set_a & set_b) / len(set_a | set_b)) if (set_a and set_b) else 0.0
        ngram_sim = char_ngram_cosine(norm_a, norm_b, n=3)
        return max(jacc, ngram_sim)

    def _has_prefix_overlap(self, text_a: str, text_b: str, min_words: int = 3) -> bool:
        """Checks if two spoken takes begin with identical opening words (>=3) or strongly matching opening phrase."""
        tokens_a = re.findall(r"[^\s\.,!?;:\"'।。？！؟]+", normalize_unicode(text_a).lower())
        tokens_b = re.findall(r"[^\s\.,!?;:\"'।。？！؟]+", normalize_unicode(text_b).lower())
        if len(tokens_a) >= min_words and len(tokens_b) >= min_words:
            if tokens_a[:min_words] == tokens_b[:min_words]:
                return True
        # Cross-script / CJK fallback: first 16 chars must match closely
        prefix_a = normalize_unicode(text_a).lower()[:16]
        prefix_b = normalize_unicode(text_b).lower()[:16]
        if len(prefix_a) >= 12 and len(prefix_b) >= 12:
            return char_ngram_cosine(prefix_a, prefix_b, n=3) >= 0.85
        return False

    def detect_and_purge_retakes(
        self,
        words: List[Dict[str, Any]],
        language: str = "en"
    ) -> RetakeDetectionResult:
        """Scans transcript sequentially. When consecutive segments share high similarity
        or false-start markers in any language, discards earlier takes and preserves the final successful take.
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

        lang_l = (language or "").lower()
        safe_multi = [p for p in MULTILINGUAL_ABORT_PHRASES if p not in {"wait", "cut", "again", "no", "sorry"}]
        if lang_l in ["ta", "tamil"]:
            abort_keywords = list(set(self.ABORT_KEYWORDS_TA + safe_multi))
        elif lang_l in ["en", "english"]:
            abort_keywords = list(set(self.ABORT_KEYWORDS_EN + safe_multi))
        else:
            abort_keywords = list(set(self.ABORT_KEYWORDS_EN + self.ABORT_KEYWORDS_TA + safe_multi))

        eliminated: List[EliminatedTake] = []
        is_discarded = [False] * len(sentences)

        for i in range(len(sentences) - 1):
            curr_s = sentences[i]
            next_s = sentences[i + 1]

            curr_text_lower = normalize_unicode(curr_s["text"]).lower()

            # 1. False start abort keyword check using whole-phrase boundary matching
            has_abort_kw = any(
                bool(re.search(r"(?:^|\s|[^\w])" + re.escape(kw) + r"(?:$|\s|[^\w])", curr_text_lower))
                for kw in abort_keywords
            )
            # Also trigger explicit "wait" / "sorry" when at very start/end of a short aborted clip (< 5 words)
            if not has_abort_kw and len(curr_s["words"]) <= 5:
                if any(w in curr_text_lower.split() for w in ["wait", "sorry", "oops"]):
                    has_abort_kw = True

            # 2. Cross-lingual vocabulary & character n-gram similarity + 3-word prefix overlap
            similarity = self._token_jaccard_similarity(curr_s["text"], next_s["text"])
            prefix_match = self._has_prefix_overlap(curr_s["text"], next_s["text"], min_words=3)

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
