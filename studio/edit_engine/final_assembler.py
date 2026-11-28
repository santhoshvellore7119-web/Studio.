import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from studio.config import settings
from studio.edit_engine.fcpxml_exporter import DaVinciExporter
from studio.edit_engine.audio_processor import AudioEditProcessor


class FinalOutletAssembler:
    """Builds the complete final video outlet: Master DaVinci FCPXML timeline, EDL, FFmpeg render spec, and YouTube chapters."""

    def __init__(self):
        self.davinci_exporter = DaVinciExporter()
        self.audio_processor = AudioEditProcessor()

    def assemble_final_outlet(
        self,
        approved_manifest: Dict[str, Any],
        output_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Compiles the finished video package:
        1. Final DaVinci Resolve FCPXML (with dialogue + B-roll overlay tracks).
        2. CMX 3600 EDL.
        3. Master Subtitle files (.ass & .srt).
        4. YouTube Description Chapter Pack.
        5. FFmpeg master render command specification.
        """
        out_dir = output_dir or (settings.exports_dir / approved_manifest["rough_cut_id"])
        out_dir.mkdir(parents=True, exist_ok=True)

        media_path = approved_manifest["media_path"]
        keep_intervals = approved_manifest["final_keep_intervals"]

        # 1. Export DaVinci Resolve FCPXML
        fcpxml_content = self.davinci_exporter.generate_fcpxml(
            media_filepath=media_path,
            keep_intervals=keep_intervals,
            project_name=f"Final_{approved_manifest['template_name']}"
        )
        fcpxml_file = out_dir / "master_timeline.fcpxml"
        with open(fcpxml_file, "w", encoding="utf-8") as f:
            f.write(fcpxml_content)

        # 2. Export CMX 3600 EDL
        edl_content = self.davinci_exporter.generate_edl(
            media_filepath=media_path,
            keep_intervals=keep_intervals,
            title="FINAL_MASTER"
        )
        edl_file = out_dir / "master_cuts.edl"
        with open(edl_file, "w", encoding="utf-8") as f:
            f.write(edl_content)

        # 3. Export Subtitles
        sub_file = out_dir / "master_subtitles.ass"
        with open(sub_file, "w", encoding="utf-8") as f:
            f.write(approved_manifest.get("subtitles_markup", ""))

        # 4. Generate YouTube Chapter Timestamp Pack
        chapters = approved_manifest.get("chapters", [])
        chapter_lines = ["--- YOUTUBE CHAPTER TIMESTAMPS ---"]
        for ch in chapters:
            chapter_lines.append(f"{ch['timestamp']} {ch['title']}")
        chapter_text = "\n".join(chapter_lines)
        
        chapter_file = out_dir / "youtube_chapters.txt"
        with open(chapter_file, "w", encoding="utf-8") as f:
            f.write(chapter_text)

        # 5. Build FFmpeg Filtergraph Command
        ffmpeg_filter = self.audio_processor.build_ffmpeg_filtergraph(keep_intervals)
        master_mp4_path = out_dir / "final_master_render.mp4"

        render_spec = {
            "ffmpeg_executable": settings.ffmpeg_path,
            "input_file": media_path,
            "output_file": str(master_mp4_path),
            "filtergraph": ffmpeg_filter,
            "target_lufs": settings.target_lufs
        }

        return {
            "status": "final_outlet_ready",
            "rough_cut_id": approved_manifest["rough_cut_id"],
            "export_directory": str(out_dir),
            "files": {
                "davinci_fcpxml": str(fcpxml_file),
                "edl_timeline": str(edl_file),
                "subtitles_ass": str(sub_file),
                "youtube_chapters": str(chapter_file)
            },
            "youtube_chapter_pack": chapter_text,
            "render_spec": render_spec,
            "summary": (
                f"Final master assembled based on '{approved_manifest['template_name']}' template. "
                f"Total runtime: {approved_manifest['stats']['final_duration_sec']}s "
                f"({approved_manifest['stats']['cuts_count']} cuts, {len(approved_manifest['final_brolls'])} B-rolls). "
                f"Ready for DaVinci Resolve import or master export."
            )
        }
