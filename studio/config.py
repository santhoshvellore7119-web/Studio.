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

for d in [DATA_DIR, CACHE_DIR, EXPORTS_DIR, MODELS_DIR, DPO_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_ffmpeg_path() -> str:
    """Resolve FFmpeg binary: checks system PATH, imageio_ffmpeg, or environment."""
    custom_ffmpeg = os.getenv("FFMPEG_PATH")
    if custom_ffmpeg and os.path.exists(custom_ffmpeg):
        return custom_ffmpeg
    
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
        
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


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
    raw_videos_dir: Path = DATA_DIR / "raw_videos"
    
    # Storage & DB
    database_url: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR}/studio.db"))
    cache_dir: Path = CACHE_DIR
    exports_dir: Path = EXPORTS_DIR
    dpo_dir: Path = DPO_DIR
    
    # FFmpeg & Audio Processing
    ffmpeg_path: str = Field(default_factory=get_ffmpeg_path)
    target_lufs: float = -14.0
    silence_db_threshold: float = -32.0
    silence_min_duration_sec: float = 0.35
    
    # Ollama & LLM
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_BASE_URL", "http://localhost:11434"))
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3.5:4b"))
    
    # YouTube API
    youtube_api_key: str = Field(default_factory=lambda: os.getenv("YOUTUBE_API_KEY", ""))
    
    # Supported Languages
    supported_languages: list[str] = ["en", "ta", "hi", "te", "es"]
    default_language: str = "en"


settings = Settings()
