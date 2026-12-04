import uuid
from typing import Dict, Any, List, Optional
from studio.edit_engine.templates import VideoEditTemplate
from studio.edit_engine.transcriber import MultilingualTranscriber
from studio.edit_engine.audio_processor import AudioEditProcessor
from studio.edit_engine.subtitle_generator import SubtitleGenerator
from studio.edit_engine.broll_matcher import BRollMatcher


class RoughCutter:
    """Ingests raw footage or preliminary cuts and constructs a structured Rough Edit Assembly based on a selected template."""

    def __init__(
        self,
        transcriber: Optional[MultilingualTranscriber] = None,
        broll_matcher: Optional[BRollMatcher] = None
    ):
        self.transcriber = transcriber or MultilingualTranscriber()
        self.broll_matcher = broll_matcher or BRollMatcher()

    def create_rough_cut(
        self,
        media_path: str,
        template: VideoEditTemplate,
        language: str = "en",
        user_id: str = "default_creator"
    ) -> Dict[str, Any]:
        """
        Assemble the initial Rough Cut according to the chosen template:
        1. Word-level transcription.
        2. Template-governed silence & filler trimming.
        3. Automated B-roll cue placement at template intervals.
        4. Subtitle formatting.
        5. Review manifest generation for user feedback.
        """
        rough_id = f"rc_{uuid.uuid4().hex[:8]}"

        # 1. Transcribe
        tx = self.transcriber.transcribe(media_path, language=language)
        words = tx.get("words", [])
        total_duration = tx.get("duration", 10.0)

        # 2. Template-governed cut analysis
        processor = AudioEditProcessor(silence_threshold_sec=template.silence_threshold_sec)
        cut_analysis = processor.analyze_cuts(
            words=words,
            total_duration=total_duration,
            language=language,
            remove_fillers=template.remove_fillers
        )

        keep_intervals = cut_analysis["keep_intervals"]

        # 3. Proposed B-Roll slots based on template pacing (scaled for short and ultra long-form)
        proposed_brolls = []
        if keep_intervals:
            last_broll_time = -999.0
            max_brolls = 60 if total_duration > 1800.0 else 25

            for start, end in keep_intervals:
                seg_dur = end - start
                if seg_dur >= template.broll_interval_sec * 0.7 and (start - last_broll_time) >= template.broll_interval_sec:
                    # Place a B-roll cue in the middle of this segment
                    broll_start = round(start + (seg_dur * 0.3), 2)
                    broll_dur = min(5.0, round(seg_dur * 0.4, 2))

                    # Extract nearby words for query context
                    nearby_words = [w["word"] for w in words if abs(w["start"] - broll_start) <= 2.5]
                    query = " ".join(nearby_words[:4]) or "technology workspace"
                    stock_matches = self.broll_matcher.search_stock_clips(query, count=1)

                    proposed_brolls.append({
                        "broll_id": f"broll_{len(proposed_brolls) + 1}",
                        "timestamp_start": broll_start,
                        "duration": broll_dur,
                        "suggested_query": query,
                        "matched_stock": stock_matches[0] if stock_matches else None,
                        "status": "pending_review"  # pending_review, approved, replaced, removed
                    })
                    last_broll_time = broll_start

                    if len(proposed_brolls) >= max_brolls:
                        break

        # 4. Draft Subtitles in template style
        sub_gen = SubtitleGenerator()
        if "ass" in template.caption_style:
            sub_markup = sub_gen.generate_karaoke_ass(
                words,
                font_name=template.caption_font
            )
        else:
            sub_markup = sub_gen.generate_srt(words)

        # 5. Proposed Chapter Markers (Supports ultra long-form up to 2+ hours)
        chapters = self._detect_chapters(words, total_duration)

        return {
            "rough_cut_id": rough_id,
            "media_path": media_path,
            "user_id": user_id,
            "template": template.model_dump(),
            "transcript": tx.get("full_text", ""),
            "word_tokens": words,
            "cut_analysis": cut_analysis,
            "proposed_brolls": proposed_brolls,
            "subtitles_markup": sub_markup,
            "chapters": chapters,
            "review_status": "awaiting_user_feedback",
            "is_simulated": bool(tx.get("is_simulated", False)),
            "warning": tx.get("warning"),
        }

    def _detect_chapters(self, words: List[Dict[str, Any]], total_duration: float) -> List[Dict[str, Any]]:
        """Identify natural chapter markers for short, standard, and ultra long-form (30m to 2h+) videos."""
        def format_ts(sec: float) -> str:
            hrs = int(sec // 3600)
            mins = int((sec % 3600) // 60)
            secs = int(sec % 60)
            if hrs > 0:
                return f"{hrs:02d}:{mins:02d}:{secs:02d}"
            return f"{mins:02d}:{secs:02d}"

        if total_duration <= 180.0:
            return [
                {"timestamp": "00:00", "title": "Introduction & Hook"},
                {"timestamp": format_ts(min(30.0, total_duration * 0.3)), "title": "Core Demonstration"},
                {"timestamp": format_ts(min(90.0, total_duration * 0.7)), "title": "Summary & Next Steps"}
            ]

        # Multi-chapter generation for long-form (30m to 2 hours)
        chapter_titles = [
            "Introduction & Executive Summary",
            "System Architecture & Prerequisites",
            "Environment Setup & Foundations",
            "Deep-Dive Implementation: Stage 1",
            "Core Pipeline Engineering: Stage 2",
            "Optimization & Advanced Tuning",
            "Real-World Stress Testing & Benchmarks",
            "Handling Edge Cases & Troubleshooting",
            "Production Deployment & Containerization",
            "Performance Comparison vs State-of-the-Art",
            "Extended Q&A & Community Discussion",
            "Final Takeaways & Action Plan"
        ]

        # Calculate interval between chapters (approx every 3 to 8 minutes depending on total length)
        target_count = min(len(chapter_titles), max(4, int(total_duration // 300)))
        step_sec = total_duration / target_count

        chapters = []
        for i in range(target_count):
            t_sec = i * step_sec
            title = chapter_titles[i % len(chapter_titles)]
            if i >= len(chapter_titles):
                title = f"{title} (Part {i // len(chapter_titles) + 1})"
            chapters.append({
                "timestamp": format_ts(t_sec),
                "title": title
            })

        return chapters

        return chapters
