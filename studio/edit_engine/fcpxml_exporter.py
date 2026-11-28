import os
from pathlib import Path
from typing import List, Tuple, Dict, Any


def seconds_to_timecode(seconds: float, fps: int = 24) -> str:
    """Convert float seconds to SMPTE timecode (HH:MM:SS:FF)."""
    total_frames = int(round(seconds * fps))
    frames = total_frames % fps
    total_seconds = total_frames // fps
    secs = total_seconds % 60
    mins = (total_seconds // 60) % 60
    hrs = total_seconds // 3600
    return f"{hrs:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


def seconds_to_fractional_time(seconds: float, timescale: int = 2400) -> str:
    """Convert float seconds to FCPXML fractional time representation (e.g. '1200/2400s')."""
    units = int(round(seconds * timescale))
    return f"{units}/{timescale}s"


class DaVinciExporter:
    """Exports non-destructive timeline projects into FCPXML and CMX 3600 EDL for DaVinci Resolve."""

    def __init__(self, fps: int = 24, width: int = 1920, height: int = 1080):
        self.fps = fps
        self.width = width
        self.height = height

    def generate_fcpxml(
        self,
        media_filepath: str,
        keep_intervals: List[Tuple[float, float]],
        project_name: str = "YouTube Studio Auto-Cut"
    ) -> str:
        """
        Generates standard FCPXML v1.9 markup.
        Importable into DaVinci Resolve, Final Cut Pro, and Adobe Premiere.
        """
        media_name = Path(media_filepath).name
        # Absolute file URI
        media_uri = Path(media_filepath).resolve().as_uri()
        total_edited_sec = sum(end - start for start, end in keep_intervals)
        timescale = self.fps * 100

        total_duration_str = seconds_to_fractional_time(total_edited_sec, timescale)
        media_duration_str = seconds_to_fractional_time(keep_intervals[-1][1] if keep_intervals else 300.0, timescale)

        xml_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<!DOCTYPE fcpxml>',
            '<fcpxml version="1.9">',
            '  <resources>',
            f'    <format id="r1" name="FFVideoFormat1080p24" frameDuration="100/{timescale}s" width="{self.width}" height="{self.height}"/>',
            f'    <asset id="r2" name="{media_name}" src="{media_uri}" start="0s" duration="{media_duration_str}" hasVideo="1" hasAudio="1" format="r1"/>',
            '  </resources>',
            '  <library>',
            f'    <event name="Autonomous YouTube Studio">',
            f'      <project name="{project_name}">',
            f'        <sequence format="r1" duration="{total_duration_str}">',
            '          <spine>'
        ]

        current_offset_sec = 0.0
        for idx, (start_sec, end_sec) in enumerate(keep_intervals, 1):
            dur_sec = end_sec - start_sec
            offset_str = seconds_to_fractional_time(current_offset_sec, timescale)
            clip_start_str = seconds_to_fractional_time(start_sec, timescale)
            clip_dur_str = seconds_to_fractional_time(dur_sec, timescale)

            xml_lines.append(
                f'            <asset-clip ref="r2" name="Cut {idx:03d}" offset="{offset_str}" start="{clip_start_str}" duration="{clip_dur_str}"/>'
            )
            current_offset_sec += dur_sec

        xml_lines.extend([
            '          </spine>',
            '        </sequence>',
            '      </project>',
            '    </event>',
            '  </library>',
            '</fcpxml>'
        ])

        return "\n".join(xml_lines)

    def generate_edl(
        self,
        media_filepath: str,
        keep_intervals: List[Tuple[float, float]],
        title: str = "YOUTUBE_STUDIO"
    ) -> str:
        """Generates standard CMX 3600 EDL for universal NLE compatibility."""
        media_name = Path(media_filepath).name.upper()
        lines = [
            f"TITLE: {title}",
            "FCM: NON-DROP FRAME",
            ""
        ]

        rec_start_sec = 0.0

        for idx, (src_in_sec, src_out_sec) in enumerate(keep_intervals, 1):
            dur_sec = src_out_sec - src_in_sec
            rec_out_sec = rec_start_sec + dur_sec

            src_in_tc = seconds_to_timecode(src_in_sec, self.fps)
            src_out_tc = seconds_to_timecode(src_out_sec, self.fps)
            rec_in_tc = seconds_to_timecode(rec_start_sec, self.fps)
            rec_out_tc = seconds_to_timecode(rec_out_sec, self.fps)

            # CMX 3600 Edit format:
            # Event# Reel Track EditType SrcIn SrcOut RecIn RecOut
            lines.append(f"{idx:03d}  AX       V     C        {src_in_tc} {src_out_tc} {rec_in_tc} {rec_out_tc}")
            lines.append(f"* FROM CLIP NAME: {media_name}")
            lines.append(f"{idx:03d}  AX       A     C        {src_in_tc} {src_out_tc} {rec_in_tc} {rec_out_tc}")
            lines.append(f"* FROM CLIP NAME: {media_name}")
            lines.append("")

            rec_start_sec = rec_out_sec

        return "\n".join(lines)
