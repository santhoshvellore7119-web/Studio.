import os
import subprocess
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from studio.config import settings


class MultilingualTranscriber:
    """Multilingual audio transcription with word-level timestamps, VAD, and FFmpeg PCM decoding."""

    def __init__(self, model_size: str = "tiny"):
        self.model_size = model_size
        self._whisper_model = None

    def _get_model(self):
        if self._whisper_model is None:
            try:
                from faster_whisper import WhisperModel
                # Try cached local files first for zero-latency startup, then allow HF download
                try:
                    self._whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8", local_files_only=True)
                except Exception:
                    self._whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            except Exception:
                self._whisper_model = False
        return self._whisper_model

    @staticmethod
    def _decode_audio_pcm16k(media_path: str) -> Optional[np.ndarray]:
        """Decode any audio/video container to 16kHz mono float32 waveform via FFmpeg.
        Bypasses faster_whisper/PyAV `metadata_errors` incompatibility with av>=14.
        """
        cmd = [
            settings.ffmpeg_path,
            "-v", "error",
            "-i", str(media_path),
            "-vn",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "1",
            "-ar", "16000",
            "pipe:1",
        ]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.PIPE)
            if not raw or len(raw) < 640:
                return None
            arr = np.frombuffer(raw, dtype=np.float32)
            return arr.copy()
        except Exception:
            return None

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe any audio or video file into word-level timestamps in any spoken language."""
        model = self._get_model()

        # Normalize auto-detect flags so Whisper detects any spoken language natively
        target_lang = None if (not language or language.lower() in {"auto", "any", "detect", "all"}) else language

        if model and os.path.exists(audio_path):
            try:
                audio_np = self._decode_audio_pcm16k(audio_path)
                if audio_np is not None and len(audio_np) > 0:
                    duration_sec = round(len(audio_np) / 16000.0, 2)
                    # With tiny model, forcing ultra-low-resource UTF-8 Indic byte languages can loop in DTW;
                    # use auto-detect + beam_size=1 for fast reliable multilingual decoding unless model_size >= base
                    effective_lang = target_lang
                    if self.model_size == "tiny" and target_lang in {"ta", "te", "ml", "kn"}:
                        effective_lang = None

                    segments, info = model.transcribe(
                        audio_np,
                        language=effective_lang,
                        beam_size=1,
                        max_new_tokens=112,
                        word_timestamps=True,
                        vad_filter=True,
                        condition_on_previous_text=False,
                        no_speech_threshold=0.55,
                        vad_parameters=dict(min_silence_duration_ms=350)
                    )

                    word_tokens = []
                    full_text = []

                    for segment in segments:
                        txt = segment.text.strip()
                        if txt:
                            full_text.append(txt)
                        if segment.words:
                            for w in segment.words:
                                clean_w = w.word.strip()
                                if clean_w:
                                    word_tokens.append({
                                        "word": clean_w,
                                        "start": round(float(w.start), 3),
                                        "end": round(float(w.end), 3),
                                        "probability": round(float(w.probability), 3)
                                    })

                    if word_tokens or full_text:
                        return {
                            "language": info.language if hasattr(info, "language") else (target_lang or "en"),
                            "language_probability": round(float(getattr(info, "language_probability", 0.95)), 3),
                            "duration": round(float(getattr(info, "duration", duration_sec) or duration_sec), 2),
                            "full_text": " ".join(full_text),
                            "words": word_tokens,
                            "is_simulated": False,
                            "engine": f"faster-whisper-{self.model_size}",
                            "warning": None
                        }
            except Exception:
                pass

        # Fallback / offline simulation (used when file missing, no speech/sine tone, or Whisper unavailable)
        return self._generate_simulated_transcript(audio_path, target_lang)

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
