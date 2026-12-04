import os
import subprocess
import numpy as np
from typing import Dict, Any, List, Optional
from studio.config import settings


class PhysicalMediaAnalyzer:
    """Multi-modal physical signal analyzer for audio loudness/RMS dynamics and video scene/motion detection.
    Uses FFmpeg PCM extraction + PyAV frame decoding so cutting & RL decisions are grounded in real media signals.
    """

    def analyze_audio_dynamics(self, media_path: str, window_sec: float = 0.25) -> Dict[str, Any]:
        """Extract frame-by-frame RMS acoustic energy envelope and test-tone diagnostics."""
        if not media_path or not os.path.exists(media_path):
            return {
                "valid": False,
                "duration_sec": 0.0,
                "window_sec": window_sec,
                "energy_curve": [],
                "is_flat_tone": False,
                "mean_rms_db": -60.0
            }

        sr = 8000  # Fast 8kHz mono analysis
        cmd = [
            settings.ffmpeg_path,
            "-v", "error",
            "-i", str(media_path),
            "-vn",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "1",
            "-ar", str(sr),
            "pipe:1",
        ]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.PIPE)
            if not raw or len(raw) < 128:
                return {"valid": False, "duration_sec": 0.0, "window_sec": window_sec, "energy_curve": [], "is_flat_tone": False, "mean_rms_db": -60.0}
            samples = np.frombuffer(raw, dtype=np.float32)
        except Exception:
            return {"valid": False, "duration_sec": 0.0, "window_sec": window_sec, "energy_curve": [], "is_flat_tone": False, "mean_rms_db": -60.0}

        duration_sec = len(samples) / float(sr)
        win_len = max(1, int(sr * window_sec))
        n_wins = max(1, len(samples) // win_len)
        trimmed = samples[:n_wins * win_len].reshape(n_wins, win_len)

        rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
        rms_db = 20.0 * np.log10(rms + 1e-9)

        # Normalize to [0, 1] over dynamic range [-55dB, -5dB]
        norm_energy = np.clip((rms_db + 55.0) / 50.0, 0.0, 1.0)

        # Flat constant sine tone check: extremely low RMS std across windows
        db_std = float(np.std(rms_db))
        is_flat_tone = (db_std < 0.8) and (duration_sec >= 2.0)

        return {
            "valid": True,
            "duration_sec": round(duration_sec, 2),
            "window_sec": window_sec,
            "energy_curve": [round(float(x), 4) for x in norm_energy],
            "rms_db_std": round(db_std, 3),
            "is_flat_tone": is_flat_tone,
            "mean_rms_db": round(float(np.mean(rms_db)), 2),
        }

    def analyze_visual_scenes(
        self,
        media_path: str,
        sample_interval_sec: float = 0.5,
        max_samples: int = 240
    ) -> Dict[str, Any]:
        """Decode real video frames via PyAV to measure visual motion energy and shot/scene boundaries."""
        if not media_path or not os.path.exists(media_path):
            return {"valid": False, "motion_curve": [], "scene_cuts_sec": [], "avg_motion": 0.0}

        try:
            import av
            container = av.open(str(media_path))
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                container.close()
                return {"valid": False, "motion_curve": [], "scene_cuts_sec": [], "avg_motion": 0.0}

            stream = v_streams[0]
            fps = float(stream.average_rate or 24.0)
            frame_step = max(1, int(round(fps * sample_interval_sec)))

            prev_thumb: Optional[np.ndarray] = None
            motion_curve: List[Dict[str, float]] = []
            scene_cuts_sec: List[float] = []

            idx = 0
            sampled = 0
            for frame in container.decode(video=0):
                if idx % frame_step == 0:
                    t_sec = float(frame.pts * stream.time_base) if frame.pts is not None else (idx / fps)
                    small = frame.reformat(width=64, height=36, format="gray")
                    arr = small.to_ndarray().astype(np.float32) / 255.0

                    if prev_thumb is not None:
                        sad = float(np.mean(np.abs(arr - prev_thumb)))
                        # Scene boundary when mean pixel delta jumps sharply
                        is_cut = sad > 0.16
                        if is_cut:
                            scene_cuts_sec.append(round(t_sec, 2))
                        motion_score = min(1.0, sad * 4.0)
                    else:
                        motion_score = 0.25

                    motion_curve.append({"t": round(t_sec, 2), "motion": round(motion_score, 4)})
                    prev_thumb = arr
                    sampled += 1
                    if sampled >= max_samples:
                        break
                idx += 1

            container.close()
            avg_m = float(np.mean([m["motion"] for m in motion_curve])) if motion_curve else 0.0
            return {
                "valid": True,
                "sample_interval_sec": sample_interval_sec,
                "motion_curve": motion_curve,
                "scene_cuts_sec": scene_cuts_sec,
                "avg_motion": round(avg_m, 4)
            }
        except Exception:
            return {"valid": False, "motion_curve": [], "scene_cuts_sec": [], "avg_motion": 0.0}

    def analyze_media(self, media_path: str) -> Dict[str, Any]:
        """Run unified audio + visual analysis on a video/audio file."""
        audio_info = self.analyze_audio_dynamics(media_path)
        visual_info = self.analyze_visual_scenes(media_path)
        return {
            "audio": audio_info,
            "visual": visual_info
        }

    @staticmethod
    def get_interval_signals(analysis: Dict[str, Any], start_sec: float, end_sec: float) -> Dict[str, float]:
        """Query aligned audio energy and visual motion features for any candidate timeline interval."""
        audio = analysis.get("audio", {})
        visual = analysis.get("visual", {})

        avg_energy = 0.55
        peak_energy = 0.70
        energy_curve = audio.get("energy_curve", [])
        win = float(audio.get("window_sec", 0.25) or 0.25)
        if energy_curve:
            i0 = max(0, int(start_sec / win))
            i1 = min(len(energy_curve), max(i0 + 1, int(np.ceil(end_sec / win))))
            slice_e = energy_curve[i0:i1]
            if slice_e:
                avg_energy = float(np.mean(slice_e))
                peak_energy = float(np.max(slice_e))

        avg_motion = float(visual.get("avg_motion", 0.35) or 0.35)
        motion_curve = visual.get("motion_curve", [])
        if motion_curve:
            m_vals = [m["motion"] for m in motion_curve if start_sec <= m["t"] <= end_sec]
            if m_vals:
                avg_motion = float(np.mean(m_vals))

        cuts = visual.get("scene_cuts_sec", [])
        has_scene_cut = 1.0 if any((start_sec - 0.3) <= c <= (end_sec + 0.3) for c in cuts) else 0.0

        return {
            "avg_energy": round(avg_energy, 4),
            "peak_energy": round(peak_energy, 4),
            "avg_motion": round(avg_motion, 4),
            "has_scene_cut": has_scene_cut,
        }
