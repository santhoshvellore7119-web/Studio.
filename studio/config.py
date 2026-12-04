import os
import shutil
from pathlib import Path
from pydantic import BaseModel, Field

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
EXPORTS_DIR = DATA_DIR / "exports"
MODELS_DIR = DATA_DIR / "models"
DPO_DIR = DATA_DIR / "dpo_datasets"
BIN_DIR = DATA_DIR / "bin"
CORPUS_DIR = DATA_DIR / "corpus"

for d in [DATA_DIR, DATA_DIR / "raw_videos", CACHE_DIR, EXPORTS_DIR, MODELS_DIR, DPO_DIR, BIN_DIR, CORPUS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_ffmpeg_path() -> str:
    """Resolve FFmpeg binary: checks system PATH, imageio_ffmpeg, or environment, and creates a canonical ffmpeg shim."""
    custom_ffmpeg = os.getenv("FFMPEG_PATH")
    resolved = None
    if custom_ffmpeg and os.path.exists(custom_ffmpeg):
        resolved = custom_ffmpeg

    if not resolved:
        resolved = shutil.which("ffmpeg")

    if not resolved:
        try:
            import imageio_ffmpeg
            resolved = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            resolved = "ffmpeg"

    # Ensure canonical ffmpeg binary name exists in BIN_DIR on PATH so yt-dlp detects it reliably
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    shim_path = BIN_DIR / exe_name
    try:
        if resolved and os.path.exists(resolved) and not shim_path.exists():
            shutil.copy2(resolved, shim_path)
        bin_str = str(BIN_DIR)
        if bin_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

    return resolved or "ffmpeg"


class Settings(BaseModel):
    app_name: str = "Autonomous YouTube Studio"
    version: str = "1.0.0"
    debug: bool = False

    # Base Directories
    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    cache_dir: Path = CACHE_DIR
    exports_dir: Path = EXPORTS_DIR
    models_dir: Path = MODELS_DIR
    dpo_dir: Path = DPO_DIR
    bin_dir: Path = BIN_DIR
    corpus_dir: Path = CORPUS_DIR
    raw_videos_dir: Path = DATA_DIR / "raw_videos"

    # Storage & DB
    database_url: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR}/studio.db"))

    # FFmpeg & Audio Processing
    ffmpeg_path: str = Field(default_factory=get_ffmpeg_path)
    target_lufs: float = -14.0
    silence_db_threshold: float = -32.0
    silence_min_duration_sec: float = 0.35

    # Ollama & LLM
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3.5:4b"))

    # YouTube API
    youtube_api_key: str = Field(default_factory=lambda: os.getenv("YOUTUBE_API_KEY", ""))

    # Security & CORS (set STUDIO_API_KEY when deploying beyond localhost)
    studio_api_key: str = Field(default_factory=lambda: os.getenv("STUDIO_API_KEY", ""))
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "STUDIO_CORS_ORIGINS",
                "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if origin.strip()
        ]
    )

    # Supported Languages
    supported_languages: list[str] = ["en", "ta", "hi", "te", "es"]
    default_language: str = "en"


settings = Settings()
