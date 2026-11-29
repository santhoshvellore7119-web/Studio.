import os
from typing import List, Dict, Any, Optional
from pathlib import Path


class MultilingualTranscriber:
    """Multilingual audio transcription with word-level timestamps and VAD."""

    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self._whisper_model = None

    def _get_model(self):
        if self._whisper_model is None:
            try:
                from faster_whisper import WhisperModel
                # CTranslate2 backend
                self._whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            except Exception:
                self._whisper_model = False
        return self._whisper_model

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe audio file into word-level timestamps."""
        model = self._get_model()

        if model and os.path.exists(audio_path):
            try:
                segments, info = model.transcribe(
                    audio_path,
                    language=language,
                    word_timestamps=True,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=400)
                )

                word_tokens = []
                full_text = []

                for segment in segments:
                    full_text.append(segment.text.strip())
                    if segment.words:
                        for w in segment.words:
                            word_tokens.append({
                                "word": w.word.strip(),
                                "start": round(w.start, 3),
                                "end": round(w.end, 3),
                                "probability": round(w.probability, 3)
                            })

                if word_tokens or full_text:
                    return {
                        "language": info.language if hasattr(info, "language") else (language or "en"),
                        "duration": info.duration if hasattr(info, "duration") else 0.0,
                        "full_text": " ".join(full_text),
                        "words": word_tokens,
                        "is_simulated": False,
                        "engine": "faster-whisper",
                        "warning": None
                    }
            except Exception:
                pass

        # Fallback / offline simulation
        return self._generate_simulated_transcript(audio_path, language)

    def _generate_simulated_transcript(self, audio_path: str, language: Optional[str]) -> Dict[str, Any]:
        """Generate realistic word tokens with realistic pauses and filler words."""
        lang = language or "en"
        
        if lang == "ta":
            sample = [
                ("வணக்கம்", 0.2, 0.6), ("நண்பர்களே", 0.65, 1.1),
                ("இன்னைக்கு", 1.8, 2.3), ("வீடியோல", 2.35, 2.8),
                ("அந்த", 3.0, 3.4),  # filler word
                ("மிகப்பெரிய", 3.7, 4.3), ("ரகசியத்தை", 4.35, 4.9),
                ("பார்க்கலாம்", 5.0, 5.5), ("அதாவது", 6.2, 6.7),  # filler word
                ("DaVinci", 7.1, 7.6), ("Resolve", 7.65, 8.1),
                ("எடிட்டிங்", 8.2, 8.7), ("செட்டப்", 8.75, 9.2)
            ]
        else:
            sample = [
                ("Welcome", 0.1, 0.5), ("back", 0.55, 0.8),
                ("today", 1.4, 1.8),
                ("um", 2.1, 2.5),  # filler word
                ("we", 2.8, 3.0), ("are", 3.05, 3.2),
                ("testing", 3.25, 3.7), ("the", 3.75, 3.9),
                ("new", 3.95, 4.2), ("AI", 4.25, 4.5),
                ("video", 4.55, 4.9), ("pipeline", 4.95, 5.4),
                ("uh", 6.2, 6.6),  # filler word
                ("which", 7.1, 7.4), ("runs", 7.45, 7.8),
                ("completely", 7.85, 8.4), ("offline", 8.45, 8.9)
            ]

        words = []
        for word, start, end in sample:
            words.append({
                "word": word,
                "start": start,
                "end": end,
                "probability": 0.95
            })

        duration = sample[-1][2] + 1.0
        full_text = " ".join(w[0] for w in sample)

        return {
            "language": lang,
            "duration": duration,
            "full_text": full_text,
            "words": words,
            "is_simulated": True,
            "engine": "simulated_fallback",
            "warning": "Speech recognition engine (faster-whisper) not loaded or failed. Returning simulated transcript tokens."
        }
