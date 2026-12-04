import json
import shutil
import subprocess
from typing import Dict, Any, Optional, Tuple
from studio.config import settings
from studio.security import sanitize_output_name

RAW_VIDEOS_DIR = settings.raw_videos_dir
RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)


class MediaDownloader:
    """Downloads and extracts real raw video and audio streams from YouTube and online platforms using yt-dlp."""

    # Curated real Creative Commons / creator sample sources across multiple genres
    CURATED_SAMPLES = {
        "tech_review": {
            "title": "Talking Head Video Editing Tips (Real Creator Sample)",
            "genre": "Tech & Creator",
            "url": "https://www.youtube.com/watch?v=xCl_zqJdjAc",
            "clip_range": (0, 25)
        },
        "coding_tutorial": {
            "title": "Blender Open Movie 4K Reference Clip",
            "genre": "3D & Creative Production",
            "url": "https://www.youtube.com/watch?v=aqz-KE-bpKQ",
            "clip_range": (15, 45)
        },
        "podcast_talk": {
            "title": "Conversational Talking Head Studio Breakdown",
            "genre": "Podcast & Creator",
            "url": "https://www.youtube.com/watch?v=-LYs3h2RyeU",
            "clip_range": (0, 25)
        },
        "tamil_tech": {
            "title": "Tamil Tech Creator Sample Clip",
            "genre": "Tamil Tech & Creator",
            "url": "ytsearch1:tamil tech review smartphone unboxing",
            "clip_range": (0, 25)
        }
    }

    @staticmethod
    def _ensure_ytdlp_runtime_env() -> Dict[str, Any]:
        """Configure canonical ffmpeg shim on PATH and Node.js JS runtime for yt-dlp."""
        _ = settings.ffmpeg_path  # triggers BIN_DIR ffmpeg shim + PATH update
        js_runtimes = {}
        if shutil.which("node"):
            js_runtimes["node"] = {}
        elif shutil.which("deno"):
            js_runtimes["deno"] = {}
        return js_runtimes

    def download_media(
        self,
        url_or_id: str,
        output_name: Optional[str] = None,
        clip_range: Optional[Tuple[float, float]] = None,
        max_height: int = 1080,
        allow_synthetic_fallback: bool = True
    ) -> Dict[str, Any]:
        """Download video and extract separate audio stream using yt-dlp or direct download."""
        preset = self.CURATED_SAMPLES.get(url_or_id, {})
        target_url = preset.get("url", url_or_id)
        effective_range = clip_range or preset.get("clip_range")

        safe_name = sanitize_output_name(
            output_name,
            default_prefix=f"video_{abs(hash(target_url)) % 100000}",
        )
        video_out = (RAW_VIDEOS_DIR / f"{safe_name}.mp4").resolve()
        audio_out = (RAW_VIDEOS_DIR / f"{safe_name}.wav").resolve()
        meta_out = (RAW_VIDEOS_DIR / f"{safe_name}.meta.json").resolve()
        raw_root = RAW_VIDEOS_DIR.resolve()
        if not (
            video_out.is_relative_to(raw_root)
            and audio_out.is_relative_to(raw_root)
            and meta_out.is_relative_to(raw_root)
        ):
            raise ValueError("Resolved download target escapes raw_videos directory.")

        # If already downloaded, return cached paths with metadata
        if video_out.exists() and audio_out.exists():
            cached_meta = {}
            if meta_out.exists():
                try:
                    with open(meta_out, "r", encoding="utf-8") as mf:
                        cached_meta = json.load(mf)
                except Exception:
                    pass
            return {
                "status": "cached",
                "is_simulated": cached_meta.get("is_simulated", False),
                "warning": cached_meta.get("warning"),
                "video_path": str(video_out),
                "audio_path": str(audio_out),
                "source_url": target_url,
                "metadata": cached_meta.get("video_info", {})
            }

        is_simulated = False
        warning = None
        video_info: Dict[str, Any] = {}

        try:
            import yt_dlp
            js_runtimes = self._ensure_ytdlp_runtime_env()
            ydl_opts: Dict[str, Any] = {
                "format": f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/bv*+ba/b",
                "outtmpl": str(RAW_VIDEOS_DIR / f"{safe_name}.%(ext)s"),
                "merge_output_format": "mp4",
                "quiet": True,
                "no_warnings": True,
                "overwrites": True,
                "noplaylist": True,
            }
            if js_runtimes:
                ydl_opts["js_runtimes"] = js_runtimes
            if effective_range is not None:
                ydl_opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [effective_range])

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(target_url, download=True)
                if info and "entries" in info and info["entries"]:
                    info = info["entries"][0]
                if info:
                    video_info = {
                        "video_id": info.get("id"),
                        "title": info.get("title"),
                        "duration": info.get("duration"),
                        "view_count": info.get("view_count"),
                        "channel": info.get("channel") or info.get("uploader"),
                        "channel_follower_count": info.get("channel_follower_count"),
                        "has_heatmap": bool(info.get("heatmap")),
                    }

            if not video_out.exists():
                # Check if yt-dlp wrote .webm or .mkv and remux cleanly to .mp4
                for alt_ext in [".mkv", ".webm", ".mov"]:
                    alt_path = RAW_VIDEOS_DIR / f"{safe_name}{alt_ext}"
                    if alt_path.exists():
                        subprocess.run(
                            [settings.ffmpeg_path, "-y", "-i", str(alt_path), "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(video_out)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
                        )
                        break

            if not video_out.exists() or video_out.stat().st_size < 1024:
                raise RuntimeError("yt-dlp finished without producing a valid MP4 file.")

        except Exception as e:
            # Try direct HTTP download if target_url is a direct MP4
            direct_success = False
            if target_url.startswith("http") and ".mp4" in target_url.lower():
                try:
                    import urllib.request
                    urllib.request.urlretrieve(target_url, str(video_out))
                    direct_success = video_out.exists() and video_out.stat().st_size > 1024
                except Exception:
                    direct_success = False

            if not direct_success:
                if not allow_synthetic_fallback:
                    raise RuntimeError(f"Real media download failed: {e}") from e
                # Fallback to FFmpeg synthetic test video generator
                self._generate_synthetic_test_video(str(video_out))
                is_simulated = True
                warning = f"Live media download failed ({e}). Generated synthetic test pattern with sine tone for offline testing."

        # Extract 16kHz mono WAV for high-accuracy Whisper speech recognition
        self._extract_audio(str(video_out), str(audio_out))

        # Persist metadata for cache queries
        try:
            with open(meta_out, "w", encoding="utf-8") as mf:
                json.dump({
                    "is_simulated": is_simulated,
                    "warning": warning,
                    "source_url": target_url,
                    "video_info": video_info
                }, mf, indent=2)
        except Exception:
            pass

        return {
            "status": "simulated_fallback" if is_simulated else "downloaded",
            "is_simulated": is_simulated,
            "warning": warning,
            "video_path": str(video_out),
            "audio_path": str(audio_out),
            "source_url": target_url,
            "metadata": video_info
        }

    def _extract_audio(self, video_path: str, audio_path: str):
        """Extract clean 16kHz mono WAV audio stream using FFmpeg."""
        cmd = [
            settings.ffmpeg_path,
            "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            audio_path
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except Exception:
            pass

    def _generate_synthetic_test_video(self, output_path: str, duration_sec: int = 15):
        """Generates a valid physical test MP4 video with audio tone and test patterns using FFmpeg."""
        cmd = [
            settings.ffmpeg_path,
            "-y",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration_sec}:size=1920x1080:rate=24",
            "-f", "lavfi",
            "-i", f"sine=frequency=440:duration={duration_sec}",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            output_path
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except Exception:
            pass
