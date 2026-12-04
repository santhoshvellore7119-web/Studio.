import re
import math
import unicodedata
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional


MULTILINGUAL_FILLERS = {
    "en": {"um", "uh", "erm", "er", "ah", "hmm", "like", "you know", "sort of", "kind of"},
    "ta": {"அந்த", "அதாவது", "வந்து", "அப்புறம்", "ம்ம்", "ஆ", "என்னன்னா"},
    "hi": {"मतलब", "अरे", "हम्म", "वो", "यानी", "तो"},
    "te": {"అంటే", "ఆ", "మరి", "ఇంకా", "ఉమ్"},
    "es": {"eh", "este", "pues", "bueno", "o sea", "mmm", "archivo"},
    "fr": {"euh", "ben", "bah", "enfin", "quoi", "genre"},
    "de": {"äh", "ähm", "hm", "halt", "sozusagen", "quasi"},
    "ar": {"يعني", "آه", "امم", "طيب"},
    "ja": {"あの", "えっと", "えーと", "まあ", "その"},
    "ko": {"어", "음", "그", "뭐지", "막"},
}

MULTILINGUAL_ABORT_PHRASES = [
    # English
    "wait", "let me start again", "let me redo", "scratch that", "start over",
    "let me try that again", "oops", "cut that", "redo", "my bad",
    # Tamil
    "இருங்க", "திரும்ப", "தப்பா சொல்லிட்டேன்", "மறுபடியும்", "அடடா",
    # Hindi
    "रुकिए", "फिर से", "गलत बोल दिया", "दुबारा",
    # Telugu
    "ఆగండి", "మళ్ళీ", "తప్పు చెప్పాను",
    # Spanish
    "espera", "otra vez", "me equivoqué", "corte",
    # French
    "attends", "on recommence", "je me suis trompé",
    # German
    "warte", "nochmal", "moment mal",
    # Arabic
    "لحظة", "عيد", "غلطت",
    # Japanese
    "ちょっと待って", "もう一回", "やり直し",
]

MULTILINGUAL_HIGH_VALUE_MARKERS = [
    # English
    "because", "reason", "benchmark", "result", "tested", "proves", "important",
    "first", "second", "third", "finally", "step", "fix", "solution", "money",
    "faster", "speed", "performance", "price", "worth", "conclusion", "verdict",
    "secret", "mistake", "warning", "truth", "hack", "tip", "actually",
    # Tamil
    "ரகசியம்", "முடிவு", "டெஸ்ட்", "முக்கியம்", "தப்பு", "உண்மை", "விலை", "சிறந்தது",
    # Hindi
    "सच्चाई", "रिजल्ट", "सीक्रेट", "गलती", "कीमत", "बेस्ट", "टेस्ट", "फायदा",
    # Spanish / European
    "resultado", "secreto", "precio", "error", "verdad", "prueba", "mejor",
    "résultat", "erreur", "prix", "meilleur", "ergebnis", "preis", "fehler",
    # East Asian / Arabic
    "結果", "秘密", "比較", "注意点", "النتيجة", "السر", "السعر",
]

SENTENCE_END_CHARS = (".", "!", "?", "।", "。", "？", "！", "؟", ":", ";")


def normalize_unicode(text: str) -> str:
    """NFC-normalize Unicode text so Indic/Arabic/Latin combining marks remain intact."""
    return unicodedata.normalize("NFC", text or "").strip()


def clean_word_token(word: str) -> str:
    """Strip surrounding punctuation while preserving Unicode letters, marks, and numbers."""
    w = normalize_unicode(word).lower()
    # Strip punctuation from edges without breaking internal combining diacritics/vowel signs
    w = re.sub(r"^[\s\.,!?;:\"'“”‘’\(\)\[\]\{\}—\-।。？！؟]+", "", w)
    w = re.sub(r"[\s\.,!?;:\"'“”‘’\(\)\[\]\{\}—\-।。？！؟]+$", "", w)
    return w


def get_fillers_for_language(language: Optional[str]) -> set:
    """Return language fillers combined with universal hesitation sounds."""
    base = {"um", "uh", "erm", "ah", "hmm", "mm", "mmm", "eh", "äh", "euh", "ம்ம்", "हम्म"}
    if not language:
        # Union across major supported scripts when language is unknown/auto
        out = set(base)
        for vals in MULTILINGUAL_FILLERS.values():
            out.update(vals)
        return out
    lang_code = language.lower().strip()[:2]
    return base.union(MULTILINGUAL_FILLERS.get(lang_code, set()))


def char_ngram_cosine(text_a: str, text_b: str, n: int = 3) -> float:
    """Compute language-agnostic character n-gram cosine similarity (works for any script/CJK/Indic)."""
    a = re.sub(r"\s+", " ", normalize_unicode(text_a).lower())
    b = re.sub(r"\s+", " ", normalize_unicode(text_b).lower())
    if not a or not b:
        return 0.0
    if len(a) < n or len(b) < n:
        return 1.0 if a == b else 0.0

    grams_a = Counter(a[i:i + n] for i in range(len(a) - n + 1))
    grams_b = Counter(b[i:i + n] for i in range(len(b) - n + 1))

    common = set(grams_a.keys()) & set(grams_b.keys())
    dot = sum(grams_a[k] * grams_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in grams_a.values()))
    norm_b = math.sqrt(sum(v * v for v in grams_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def is_filler_token(word_obj: Dict[str, Any], language: Optional[str] = None) -> bool:
    """Detect whether a spoken token is a hesitation/filler across any language."""
    clean = clean_word_token(word_obj.get("word", ""))
    if not clean:
        return False
    fillers = get_fillers_for_language(language)
    if clean in fillers:
        return True
    # Acoustic heuristic: stretched repeated vowel fillers ("uhhh", "ummm", "ahhh", "hmmmmm")
    if re.fullmatch(r"(u+h+|u+m+|e+r+m*|h+m+|a+h+|o+h+)", clean):
        return True
    return False


def segment_words_into_sentences(
    words: List[Dict[str, Any]],
    pause_threshold_sec: float = 0.60
) -> List[Dict[str, Any]]:
    """Group word tokens into coherent multilingual sentences/clauses using Unicode boundaries + pauses."""
    if not words:
        return []

    sentences: List[Dict[str, Any]] = []
    curr_words: List[Dict[str, Any]] = []
    curr_start = float(words[0]["start"])

    for i, w in enumerate(words):
        curr_words.append(w)
        raw_txt = normalize_unicode(w.get("word", ""))
        ends_punct = raw_txt.endswith(SENTENCE_END_CHARS)
        pause_next = False
        pause_dur = 0.0
        if i < len(words) - 1:
            pause_dur = float(words[i + 1]["start"]) - float(w["end"])
            pause_next = pause_dur > pause_threshold_sec

        # Split overly long continuous run-on ASR captions (> 22 words) on minor pauses (>0.32s)
        too_long_runon = len(curr_words) >= 22 and pause_dur > 0.32

        if ends_punct or pause_next or too_long_runon or i == len(words) - 1:
            s_text = " ".join(normalize_unicode(item.get("word", "")) for item in curr_words).strip()
            s_end = float(curr_words[-1]["end"])
            sentences.append({
                "start": round(curr_start, 3),
                "end": round(s_end, 3),
                "duration": round(max(0.05, s_end - curr_start), 3),
                "text": s_text,
                "words": list(curr_words),
                "pause_after": round(max(0.0, pause_dur), 3)
            })
            curr_words = []
            if i < len(words) - 1:
                curr_start = float(words[i + 1]["start"])

    return sentences


def score_segment_information_density(text: str) -> float:
    """Estimate semantic value / hook intensity of a spoken segment in any language [0.0, 1.0]."""
    norm = normalize_unicode(text)
    if not norm:
        return 0.0
    lower = norm.lower()
    tokens = [clean_word_token(t) for t in norm.split() if clean_word_token(t)]
    if not tokens:
        return 0.0

    # 1. Lexical diversity (type-token ratio)
    ttr = len(set(tokens)) / max(1, len(tokens))

    # 2. Numeric / pricing / metric proof density
    has_numbers = 1.0 if re.search(r"\d+", norm) else 0.0
    has_currency_or_pct = 1.0 if any(c in norm for c in ("%", "$", "₹", "€", "£", "¥")) else 0.0

    # 3. High-value impact markers
    marker_hits = sum(1 for m in MULTILINGUAL_HIGH_VALUE_MARKERS if m in lower)
    marker_score = min(1.0, marker_hits * 0.30)

    # 4. Question / curiosity punctuation
    has_question = 0.25 if ("?" in norm or "？" in norm or "؟" in norm) else 0.0

    score = (0.30 * ttr) + (0.25 * has_numbers) + (0.15 * has_currency_or_pct) + (0.30 * marker_score) + has_question
    return round(min(1.0, max(0.0, score)), 4)


def extract_callout_candidates(
    words: List[Dict[str, Any]],
    language: Optional[str] = None,
    max_callouts: int = 5
) -> List[Dict[str, Any]]:
    """Identify high-impact spoken moments (stats, warnings, key terms) in any language for B-roll/callouts."""
    sentences = segment_words_into_sentences(words)
    candidates = []
    for s in sentences:
        text = s["text"]
        score = score_segment_information_density(text)
        if score < 0.38:
            continue
        # Pick crisp headline from numbers or key tokens
        num_match = re.search(r"([$₹€£]?\d[\d,\.]*\s*%?[^\s,;\.]{0,18})", text)
        if num_match:
            headline = num_match.group(1).strip().upper()[:26]
            sfx = "ding"
            pos = "top_right"
        else:
            words_clean = [clean_word_token(w["word"]) for w in s["words"] if not is_filler_token(w, language)]
            key_toks = [t for t in words_clean if len(t) >= 4][:3]
            if not key_toks:
                continue
            headline = " ".join(key_toks).upper()[:28]
            sfx = "pop"
            pos = "lower_third"

        candidates.append({
            "timestamp_sec": s["start"],
            "duration_sec": min(3.5, max(2.0, s["duration"])),
            "trigger_keyword": headline,
            "text_content": headline,
            "position": pos,
            "sound_effect": sfx,
            "importance": score
        })

    # Space callouts by at least 6 seconds so screen isn't cluttered
    candidates.sort(key=lambda c: c["importance"], reverse=True)
    spaced: List[Dict[str, Any]] = []
    for c in candidates:
        if all(abs(c["timestamp_sec"] - kept["timestamp_sec"]) >= 6.0 for kept in spaced):
            spaced.append(c)
        if len(spaced) >= max_callouts:
            break
    spaced.sort(key=lambda c: c["timestamp_sec"])
    return spaced


def extract_smart_chapters(
    keep_intervals: List[Tuple[float, float]],
    words: List[Dict[str, Any]],
    intro_headline: str = "Intro & Hook",
    max_chapters: int = 6
) -> str:
    """Build real topic-driven YouTube timecode chapters from spoken timeline words."""
    if not keep_intervals:
        return f"00:00 - {intro_headline}"

    total_final = sum(e - s for s, e in keep_intervals)
    chapters = [f"00:00 - {intro_headline}"]
    if total_final < 25.0 or not words:
        # Even for short clips, add a midpoint/outro marker if > 15s
        if total_final >= 15.0:
            mid = int(total_final // 2)
            chapters.append(f"{mid // 60:02d}:{mid % 60:02d} - Key Breakdown & Takeaway")
        return "\n".join(chapters)

    # Map original word timestamps onto compressed timeline timestamps
    compressed_sentences = []
    elapsed = 0.0
    sentences = segment_words_into_sentences(words)

    for s, e in keep_intervals:
        seg_sents = [sent for sent in sentences if sent["end"] > s and sent["start"] < e]
        for sent in seg_sents:
            offset_in_keep = max(0.0, sent["start"] - s)
            compressed_sentences.append((elapsed + offset_in_keep, sent["text"]))
        elapsed += (e - s)

    if not compressed_sentences:
        return "\n".join(chapters)

    # Sample evenly spaced chapter pivots beyond 15% of runtime
    num_pivots = min(max_chapters - 1, max(1, int(total_final // 45) + 1))
    last_t = 0.0
    for k in range(1, num_pivots + 1):
        target_t = (k / (num_pivots + 1)) * total_final
        # Pick highest info-density sentence near target_t
        window = [cs for cs in compressed_sentences if abs(cs[0] - target_t) <= max(10.0, total_final * 0.12) and cs[0] - last_t >= 10.0]
        if not window:
            continue
        best_t, best_txt = max(window, key=lambda x: score_segment_information_density(x[1]))
        # Extract concise 4-6 word label
        toks = [w for w in normalize_unicode(best_txt).split() if len(w) > 1][:6]
        label = " ".join(toks).rstrip(".,!?;:")
        if len(label) > 42:
            label = label[:42].rsplit(" ", 1)[0]
        if label:
            sec_int = int(best_t)
            chapters.append(f"{sec_int // 60:02d}:{sec_int % 60:02d} - {label}")
            last_t = best_t

    return "\n".join(chapters)
