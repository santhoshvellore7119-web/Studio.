import os
import re
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from pydantic import BaseModel, Field
from studio.config import settings


class LoudnessMetrics(BaseModel):
    integrated_lufs: float = Field(..., description="EBU R128 Integrated Loudness in LUFS")
    loudness_range_lu: float = Field(..., description="EBU R128 Loudness Range in LU")
    true_peak_dbfs: float = Field(..., description="Maximum True Peak in dBFS/dBTP")
    threshold_lufs: float = Field(..., description="Gating threshold in LUFS")
    youtube_compliant: bool = Field(..., description="Whether audio conforms to YouTube -14 LUFS (+/- 1.0) with TP <= -1.0")
    status: str = Field(..., description="COMPLIANT, BORDERLINE, or NON_COMPLIANT")
    true_peak_status: str = Field(..., description="SAFE, WARNING, or CLIPPING_RISK")


class StreamMetrics(BaseModel):
    duration_sec: float
    bitrate_kbs: Optional[int] = None
    container: Optional[str] = None
    video_codec: Optional[str] = None
    video_resolution: Optional[str] = None
    video_fps: Optional[float] = None
    audio_codec: Optional[str] = None
    audio_sample_rate_hz: Optional[int] = None
    audio_channels: Optional[str] = None
    valid: bool = True


class MasterEvaluationReport(BaseModel):
    overall_score: int = Field(..., description="Readiness score from 0 to 100")
    grade: str = Field(..., description="Letter grade: A+, A, B, C, F")
    youtube_ready: bool
    badges: List[str]
    loudness: LoudnessMetrics
    stream: StreamMetrics
    cut_efficiency: Dict[str, Any]
    feedback_notes: List[str]
    is_simulated_media: bool = False


class ProductionEvaluator:
    """Production benchmark suite that tests media streams against broadcast & YouTube delivery standards."""

    def __init__(self, ffmpeg_bin: Optional[str] = None):
        self.ffmpeg_bin = ffmpeg_bin or settings.ffmpeg_path

    def evaluate_loudness(self, media_path: str) -> LoudnessMetrics:
        """Analyze integrated loudness, LRA, and true peak via FFmpeg ebur128."""
        if not os.path.exists(media_path):
            raise FileNotFoundError(f"Media file not found: {media_path}")

        cmd = [
            self.ffmpeg_bin,
            "-nostats",
            "-i", str(media_path),
            "-filter_complex", "ebur128=peak=true",
            "-f", "null",
            "-"
        ]

        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stderr = res.stderr

        # Regex patterns for ebur128 summary block
        # Integrated loudness:
        #   I:         -14.0 LUFS
        #   Threshold: -24.0 LUFS
        # Loudness range:
        #   LRA:         0.0 LU
        # True peak:
        #   Peak:       -6.6 dBFS
        i_match = re.search(r"Integrated loudness:\s*\n\s*I:\s*([-\d\.]+)\s*LUFS", stderr)
        thresh_match = re.search(r"Integrated loudness:.*?\n.*?Threshold:\s*([-\d\.]+)\s*LUFS", stderr, re.DOTALL)
        lra_match = re.search(r"Loudness range:\s*\n\s*LRA:\s*([-\d\.]+)\s*LU", stderr)
        tp_match = re.search(r"True peak:\s*\n\s*Peak:\s*([-\d\.]+)\s*dBFS", stderr)

        file_size = os.path.getsize(media_path) if os.path.exists(media_path) else 0
        if file_size < 1024 or i_match is None:
            return LoudnessMetrics(
                integrated_lufs=-70.0,
                loudness_range_lu=0.0,
                true_peak_dbfs=0.0,
                threshold_lufs=-70.0,
                youtube_compliant=False,
                status="NON_COMPLIANT",
                true_peak_status="UNKNOWN",
            )

        integrated_lufs = float(i_match.group(1))
        threshold_lufs = float(thresh_match.group(1)) if thresh_match else -24.0
        lra_lu = float(lra_match.group(1)) if lra_match else 0.0
        true_peak_dbfs = float(tp_match.group(1)) if tp_match else 0.0

        # Evaluate against YouTube criteria (-14 LUFS target, +/- 1.0 tolerance, TP <= -1.0)
        target_diff = abs(integrated_lufs - (-14.0))
        if target_diff <= 1.0:
            status = "COMPLIANT"
        elif target_diff <= 2.5:
            status = "BORDERLINE"
        else:
            status = "NON_COMPLIANT"

        if true_peak_dbfs <= -1.0:
            tp_status = "SAFE"
        elif true_peak_dbfs <= -0.2:
            tp_status = "WARNING"
        else:
            tp_status = "CLIPPING_RISK"

        youtube_compliant = (status == "COMPLIANT") and (tp_status != "CLIPPING_RISK")

        return LoudnessMetrics(
            integrated_lufs=round(integrated_lufs, 2),
            loudness_range_lu=round(lra_lu, 2),
            true_peak_dbfs=round(true_peak_dbfs, 2),
            threshold_lufs=round(threshold_lufs, 2),
            youtube_compliant=youtube_compliant,
            status=status,
            true_peak_status=tp_status
        )

    def inspect_stream(self, media_path: str) -> StreamMetrics:
        """Inspect media container, codecs, resolution, and fps via FFmpeg header output."""
        if not os.path.exists(media_path):
            return StreamMetrics(duration_sec=0.0, valid=False)

        cmd = [self.ffmpeg_bin, "-i", str(media_path)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stderr = res.stderr

        # Duration: 00:00:08.10
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):([\d\.]+)", stderr)
        duration_sec = 0.0
        if dur_match:
            hours = int(dur_match.group(1))
            minutes = int(dur_match.group(2))
            seconds = float(dur_match.group(3))
            duration_sec = round(hours * 3600 + minutes * 60 + seconds, 2)

        # Bitrate: 393 kb/s
        br_match = re.search(r"bitrate:\s*(\d+)\s*kb/s", stderr)
        bitrate_kbs = int(br_match.group(1)) if br_match else None

        # Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], 195 kb/s, 24 fps
        v_match = re.search(r"Stream #\d+:\d+.*?Video:\s*([a-zA-Z0-9_\-]+).*?,\s*([a-zA-Z0-9_\(\)]+)?.*?,\s*(\d+x\d+).*?,\s*([\d\.]+)\s*fps", stderr)
        video_codec = v_match.group(1) if v_match else None
        video_res = v_match.group(3) if v_match else None
        video_fps = float(v_match.group(4)) if v_match else None

        if not video_res:
            res_alt = re.search(r"(\d{3,4}x\d{3,4})", stderr)
            if res_alt:
                video_res = res_alt.group(1)

        # Audio: aac (LC) (mp4a / 0x6134706D), 96000 Hz, mono
        a_match = re.search(r"Stream #\d+:\d+.*?Audio:\s*([a-zA-Z0-9_\-]+).*?,\s*(\d+)\s*Hz,\s*([a-zA-Z0-9_]+)", stderr)
        audio_codec = a_match.group(1) if a_match else None
        audio_sr = int(a_match.group(2)) if a_match else None
        audio_ch = a_match.group(3) if a_match else None

        # Container
        container_match = re.search(r"Input #0,\s*([a-zA-Z0-9_,]+),", stderr)
        container = container_match.group(1) if container_match else "mp4"

        file_size = os.path.getsize(media_path) if os.path.exists(media_path) else 0
        is_valid = (
            file_size >= 4096
            and duration_sec >= 0.25
            and bool(video_codec or audio_codec)
        )

        return StreamMetrics(
            duration_sec=duration_sec,
            bitrate_kbs=bitrate_kbs,
            container=container,
            video_codec=video_codec,
            video_resolution=video_res,
            video_fps=video_fps,
            audio_codec=audio_codec,
            audio_sample_rate_hz=audio_sr,
            audio_channels=audio_ch,
            valid=is_valid,
        )

    def evaluate_cut_efficiency(
        self,
        original_path: str,
        rendered_path: str,
        keep_intervals: List[Tuple[float, float]]
    ) -> Dict[str, Any]:
        """Verify non-destructive cut preservation, duration savings, and timeline accuracy."""
        orig_stream = self.inspect_stream(original_path)
        rend_stream = self.inspect_stream(rendered_path)

        intervals_valid = bool(keep_intervals) and all(
            isinstance(iv, (list, tuple)) and len(iv) == 2 and iv[0] >= 0 and iv[1] > iv[0]
            for iv in keep_intervals
        )
        expected_duration = (
            round(sum(end - start for start, end in keep_intervals), 2)
            if intervals_valid
            else 0.0
        )
        actual_rendered_duration = rend_stream.duration_sec
        duration_delta = round(abs(actual_rendered_duration - expected_duration), 2)

        # In frame-accurate FFmpeg cuts, delta should normally be within 0.5s container muxing margin
        cut_accurate = intervals_valid and rend_stream.valid and duration_delta <= 0.60

        saved_seconds = round(max(0.0, orig_stream.duration_sec - actual_rendered_duration), 2)
        compression_ratio = round((saved_seconds / orig_stream.duration_sec) * 100, 1) if orig_stream.duration_sec > 0 else 0.0

        return {
            "original_duration_sec": orig_stream.duration_sec,
            "expected_duration_sec": expected_duration,
            "actual_rendered_duration_sec": actual_rendered_duration,
            "duration_delta_sec": duration_delta,
            "time_saved_sec": saved_seconds,
            "cut_compression_pct": compression_ratio,
            "cut_accuracy_pass": cut_accurate,
            "cuts_count": len(keep_intervals)
        }

    def evaluate_full_master(
        self,
        original_path: str,
        rendered_path: str,
        keep_intervals: List[Tuple[float, float]]
    ) -> MasterEvaluationReport:
        """Comprehensive verification against broadcast specs, YouTube mastering, and container integrity."""
        loudness = self.evaluate_loudness(rendered_path)
        stream = self.inspect_stream(rendered_path)
        efficiency = self.evaluate_cut_efficiency(original_path, rendered_path, keep_intervals)

        score = 100
        notes = []
        badges = []

        intervals_valid = bool(keep_intervals) and all(
            isinstance(iv, (list, tuple)) and len(iv) == 2 and iv[0] >= 0 and iv[1] > iv[0]
            for iv in keep_intervals
        )
        rendered_size = os.path.getsize(rendered_path) if os.path.exists(rendered_path) else 0
        media_broken = (
            rendered_size < 4096
            or not stream.valid
            or stream.duration_sec < 0.25
            or (not stream.video_codec)
            or (not stream.audio_codec)
            or loudness.true_peak_status == "UNKNOWN"
        )

        if not intervals_valid:
            badges.append("INVALID_CUT_INTERVALS")
            notes.append("Critical failure: keep_intervals contains empty, negative, or reversed timestamps (end <= start).")
            score -= 60

        if media_broken:
            badges.append("INVALID_OR_CORRUPT_MEDIA")
            notes.append(
                f"Critical failure: rendered media is corrupt, truncated ({rendered_size} bytes), "
                f"or missing valid video/audio streams (duration={stream.duration_sec}s, v={stream.video_codec}, a={stream.audio_codec})."
            )
            score = min(score, 15)

        # Loudness assessment
        if loudness.youtube_compliant:
            badges.append("YOUTUBE_LOUDNORM_PASS")
            notes.append(f"Audio mastering meets YouTube broadcast standards: {loudness.integrated_lufs} LUFS.")
        elif loudness.status == "BORDERLINE":
            score -= 15
            notes.append(f"Loudness is borderline ({loudness.integrated_lufs} LUFS). YouTube target is -14.0 LUFS.")
        else:
            score -= 30
            notes.append(f"Loudness non-compliant ({loudness.integrated_lufs} LUFS). Video will be auto-normalized by YouTube.")

        if loudness.true_peak_status == "SAFE":
            badges.append("ZERO_CLIPPING_HEADROOM")
        elif loudness.true_peak_status == "CLIPPING_RISK":
            score -= 20
            notes.append("True Peak exceeds -0.5 dBFS. Risk of inter-sample digital clipping on mobile DACs.")

        # Stream & Codec assessment
        if stream.video_codec in ["h264", "libx264"]:
            badges.append("AVC_H264_BROADCAST")
        else:
            score -= 10
            notes.append(f"Video codec '{stream.video_codec}' may have lower hardware compatibility than H.264.")

        if stream.audio_codec in ["aac", "mp4a"]:
            badges.append("AAC_HIGH_FIDELITY")

        # Resolution badge grading - strictly differentiate 4K UHD, 2K QHD, Full HD 1080p, and HD 720p
        if stream.video_resolution in ["3840x2160", "2160x3840"]:
            badges.append("4K_UHD_RESOLUTION")
        elif stream.video_resolution in ["2560x1440", "1440x2560"]:
            badges.append("2K_QHD_RESOLUTION")
        elif stream.video_resolution in ["1920x1080", "1080x1920"]:
            badges.append("FULL_HD_1080P")
        elif stream.video_resolution in ["1280x720", "720x1280"]:
            badges.append("HD_720P")

        # Audio dynamic range & synthetic tone check
        # Constant amplitude sine tone or flat test signal has loudness_range_lu == 0.0
        is_synthetic_tone = loudness.loudness_range_lu <= 0.5
        if is_synthetic_tone:
            score -= 10
            badges.append("SYNTHETIC_TEST_TONE")
            notes.append(f"Zero/flat audio dynamic range detected (LRA: {loudness.loudness_range_lu} LU). Synthetic test tone or heavy gating detected; real speech/music required for true master audio quality.")
        elif loudness.loudness_range_lu >= 4.0:
            badges.append("NATURAL_DYNAMIC_RANGE")

        # Check if source or rendered media was generated from offline synthetic simulation
        is_sim_media = is_synthetic_tone
        for p in [original_path, rendered_path]:
            if p:
                meta_p = Path(p).with_suffix(".meta.json")
                if meta_p.exists():
                    try:
                        with open(meta_p, "r", encoding="utf-8") as mf:
                            m_dict = json.load(mf)
                            if m_dict.get("is_simulated"):
                                is_sim_media = True
                    except Exception:
                        pass

        if is_sim_media:
            badges.append("OFFLINE_SIMULATED_BENCHMARK")
            notes.append("Notice: Evaluated using simulated/synthetic media benchmark.")

        # Cut fidelity
        if efficiency["cut_accuracy_pass"]:
            badges.append("FRAME_ACCURATE_CUTS")
            notes.append(f"Cuts compiled with {efficiency['cut_compression_pct']}% dead-air trimmed.")
        else:
            score -= 15
            notes.append(f"Cut duration delta ({efficiency['duration_delta_sec']}s) exceeds expected frame tolerances.")

        if media_broken or not intervals_valid:
            score = min(score, 15)

        score = max(0, min(100, score))
        if score >= 90:
            grade = "A+"
        elif score >= 80:
            grade = "A"
        elif score >= 70:
            grade = "B"
        elif score >= 60:
            grade = "C"
        else:
            grade = "F"

        youtube_ready = (
            score >= 75
            and loudness.youtube_compliant
            and not media_broken
            and intervals_valid
        )

        return MasterEvaluationReport(
            overall_score=score,
            grade=grade,
            youtube_ready=youtube_ready,
            badges=badges,
            loudness=loudness,
            stream=stream,
            cut_efficiency=efficiency,
            feedback_notes=notes,
            is_simulated_media=is_sim_media
        )
