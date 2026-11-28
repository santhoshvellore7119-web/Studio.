from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class VideoEditTemplate(BaseModel):
    """Specification template governing video pacing, visual layout, and audio mastering."""
    id: str
    name: str
    description: str
    target_aspect_ratio: str = "16:9"  # "16:9", "9:16", "1:1"
    silence_threshold_sec: float = 0.35
    silence_padding_sec: float = 0.04
    remove_fillers: bool = True
    broll_interval_sec: float = 10.0
    broll_style: str = "fast_cut"  # "fast_cut", "cinematic_pan", "split_screen"
    caption_style: str = "karaoke_ass"  # "karaoke_ass", "clean_lower_third", "minimal_srt"
    caption_font: str = "Montserrat"
    caption_color_primary: str = "#00F5FF"
    caption_color_secondary: str = "#FFFFFF"
    loudness_target_lufs: float = -14.0
    zoom_pattern_interrupts: bool = True
    zoom_interval_sec: float = 35.0
    music_ducking_db: float = -18.0


# Standard Production Presets
TECH_REVIEW_TEMPLATE = VideoEditTemplate(
    id="tech_review",
    name="Tech Review / Product Breakdown",
    description="Fast-paced, high retention. Tight cuts (280ms), frequent B-roll overlays (every 8s), glowing yellow/cyan karaoke captions, and 35s zoom pattern interrupts.",
    target_aspect_ratio="16:9",
    silence_threshold_sec=0.28,
    silence_padding_sec=0.03,
    remove_fillers=True,
    broll_interval_sec=8.0,
    broll_style="fast_cut",
    caption_style="karaoke_ass",
    caption_font="Montserrat",
    caption_color_primary="#00F5FF",
    caption_color_secondary="#FFFFFF",
    loudness_target_lufs=-14.0,
    zoom_pattern_interrupts=True,
    zoom_interval_sec=30.0,
    music_ducking_db=-18.0
)

VIRAL_SHORTS_TEMPLATE = VideoEditTemplate(
    id="viral_shorts",
    name="Viral Shorts & TikTok (Vertical)",
    description="Hyper-aggressive jump cuts (180ms), zero dead air, 9:16 blurred background reframing, animated high-energy captions, and rapid B-roll bursts.",
    target_aspect_ratio="9:16",
    silence_threshold_sec=0.18,
    silence_padding_sec=0.02,
    remove_fillers=True,
    broll_interval_sec=5.0,
    broll_style="fast_cut",
    caption_style="karaoke_ass",
    caption_font="Montserrat",
    caption_color_primary="#FFE600",
    caption_color_secondary="#FFFFFF",
    loudness_target_lufs=-14.0,
    zoom_pattern_interrupts=True,
    zoom_interval_sec=15.0,
    music_ducking_db=-16.0
)

CINEMATIC_DOC_TEMPLATE = VideoEditTemplate(
    id="cinematic_doc",
    name="Cinematic Documentary / Video Essay",
    description="Deliberate pacing allowing natural pauses (480ms), slow panning B-roll, clean lower-third subtitles, ambient audio bed.",
    target_aspect_ratio="16:9",
    silence_threshold_sec=0.48,
    silence_padding_sec=0.08,
    remove_fillers=False,
    broll_interval_sec=14.0,
    broll_style="cinematic_pan",
    caption_style="clean_lower_third",
    caption_font="Georgia",
    caption_color_primary="#FFFFFF",
    caption_color_secondary="#D3D3D3",
    loudness_target_lufs=-15.0,
    zoom_pattern_interrupts=False,
    zoom_interval_sec=60.0,
    music_ducking_db=-22.0
)

PODCAST_TALKING_HEAD_TEMPLATE = VideoEditTemplate(
    id="podcast_interview",
    name="Podcast & Conversational Talking Head",
    description="Natural conversational rhythm with mild pause trimming (380ms), minimal filler cuts, clean subtle subtitles, and balanced dialogue leveling.",
    target_aspect_ratio="16:9",
    silence_threshold_sec=0.38,
    silence_padding_sec=0.06,
    remove_fillers=True,
    broll_interval_sec=20.0,
    broll_style="split_screen",
    caption_style="minimal_srt",
    caption_font="Helvetica",
    caption_color_primary="#FFFFFF",
    caption_color_secondary="#888888",
    loudness_target_lufs=-14.0,
    zoom_pattern_interrupts=False,
    zoom_interval_sec=45.0,
    music_ducking_db=-20.0
)

ULTRA_LONGFORM_MASTERCLASS_TEMPLATE = VideoEditTemplate(
    id="ultra_longform",
    name="Ultra Long-Form Masterclass / Deep-Dive (30–120+ min)",
    description="Engineered for high-retention long-form videos: Podcasts, 1-2 hour coding courses, livestream VODs, and masterclasses. Natural pause retention (420ms), distributed B-roll pacing every 45-60s, automated chapter markers every 4-6 minutes, and dual-track -14 LUFS dialogue leveling.",
    target_aspect_ratio="16:9",
    silence_threshold_sec=0.42,
    silence_padding_sec=0.06,
    remove_fillers=True,
    broll_interval_sec=45.0,
    broll_style="split_screen",
    caption_style="clean_lower_third",
    caption_font="Helvetica",
    caption_color_primary="#FFFFFF",
    caption_color_secondary="#888888",
    loudness_target_lufs=-14.0,
    zoom_pattern_interrupts=True,
    zoom_interval_sec=90.0,
    music_ducking_db=-22.0
)

BUILTIN_TEMPLATES: Dict[str, VideoEditTemplate] = {
    t.id: t for t in [
        TECH_REVIEW_TEMPLATE,
        VIRAL_SHORTS_TEMPLATE,
        CINEMATIC_DOC_TEMPLATE,
        PODCAST_TALKING_HEAD_TEMPLATE,
        ULTRA_LONGFORM_MASTERCLASS_TEMPLATE
    ]
}


class TemplateManager:
    """Manages built-in and user-customized video edit templates."""

    def __init__(self):
        self.templates = dict(BUILTIN_TEMPLATES)

    def get_template(self, template_id: str) -> VideoEditTemplate:
        return self.templates.get(template_id, TECH_REVIEW_TEMPLATE)

    def list_templates(self) -> List[VideoEditTemplate]:
        return list(self.templates.values())

    def register_custom_template(self, template: VideoEditTemplate) -> VideoEditTemplate:
        self.templates[template.id] = template
        return template
