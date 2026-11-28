from typing import Dict, Any


class VisualProcessor:
    """Handles smart 9:16 vertical video reframing for YouTube Shorts and TikTok."""

    def build_vertical_crop_filter(
        self,
        style: str = "blurred_background",
        target_width: int = 1080,
        target_height: int = 1920
    ) -> str:
        """
        Generates FFmpeg filter complex for 16:9 -> 9:16 conversion.
        - 'blurred_background': High-end creator aesthetic (main video centered, blurred video filling sides).
        - 'center_crop': Direct 9:16 punch-in.
        """
        if style == "center_crop":
            return (
                f"[0:v]crop=ih*(9/16):ih:(iw-ow)/2:0,"
                f"scale={target_width}:{target_height}[v]"
            )

        # blurred_background (Default for high-end Shorts)
        return (
            f"[0:v]scale={target_width}:{target_height}:force_original_aspect_ratio=increase,"
            f"crop={target_width}:{target_height},"
            f"boxblur=luma_radius=min(h\\,w)/20:luma_power=2[bg];"
            f"[0:v]scale={target_width}:-1[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
        )
