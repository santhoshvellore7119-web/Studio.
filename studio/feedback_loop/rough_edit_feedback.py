from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from studio.personalization.persona_engine import PersonaEngine


class RoughEditFeedbackEngine:
    """Processes interactive creator feedback on a rough cut, adjusts the timeline, and updates creator persona."""

    def __init__(self, persona_engine: Optional[PersonaEngine] = None):
        self.persona_engine = persona_engine or PersonaEngine()

    def apply_user_feedback(
        self,
        rough_cut: Dict[str, Any],
        feedback: Dict[str, Any],
        db: Optional[Session] = None
    ) -> Dict[str, Any]:
        """
        Takes user feedback and modifies the rough cut into the approved final assembly:
        - feedback['pacing_delta_sec']: e.g. -0.05 (tighter) or +0.08 (looser)
        - feedback['restored_cut_indices']: indices of cuts the user wants to un-cut
        - feedback['broll_approvals']: dict of {broll_id: 'approved' | 'removed' | 'replaced'}
        - feedback['subtitle_font_override']: optional font
        - feedback['subtitle_color_override']: optional color
        """
        user_id = rough_cut.get("user_id", "default_creator")
        orig_cuts = rough_cut["cut_analysis"]
        keep_intervals = list(orig_cuts["keep_intervals"])
        cut_intervals = list(orig_cuts["cut_intervals"])

        pacing_delta = float(feedback.get("pacing_delta_sec", 0.0))
        restored_indices = set(feedback.get("restored_cut_indices", []))
        broll_approvals = feedback.get("broll_approvals", {})

        # 1. Apply Pacing Delta & Restorations
        adjusted_keeps = []
        for idx, (k_start, k_end) in enumerate(keep_intervals):
            # Apply padding adjustment
            new_start = max(0.0, k_start - (pacing_delta * 0.5))
            new_end = k_end + (pacing_delta * 0.5)
            adjusted_keeps.append((round(new_start, 3), round(new_end, 3)))

        # Handle restored cut intervals
        if restored_indices:
            for c_idx in sorted(restored_indices):
                if 0 <= c_idx < len(cut_intervals):
                    c_start, c_end, _ = cut_intervals[c_idx]
                    adjusted_keeps.append((c_start, c_end))

        # Re-sort and merge overlapping intervals
        adjusted_keeps = self._merge_intervals(adjusted_keeps)

        # 2. Apply B-Roll Decisions
        final_brolls = []
        for b in rough_cut.get("proposed_brolls", []):
            b_id = b["broll_id"]
            action = broll_approvals.get(b_id, "approved")
            if action != "removed":
                b_copy = dict(b)
                b_copy["status"] = "approved"
                if action == "replaced" and "replacement_query" in broll_approvals:
                    b_copy["custom_query"] = broll_approvals.get(f"{b_id}_query", b["suggested_query"])
                final_brolls.append(b_copy)

        # 3. Update Creator Profile with Learned Feedback
        if db:
            try:
                # If user adjusted pacing, tune their profile's preferred silence threshold
                profile = self.persona_engine.get_or_create_profile(db, user_id)
                if abs(pacing_delta) > 0.01:
                    new_thresh = max(0.15, min(0.60, profile.silence_threshold_sec + pacing_delta))
                    profile.silence_threshold_sec = round(new_thresh, 3)

                sub_font = feedback.get("subtitle_font_override")
                sub_color = feedback.get("subtitle_color_override")
                if sub_font:
                    profile.subtitle_font = sub_font
                if sub_color:
                    profile.subtitle_color_primary = sub_color

                db.commit()
            except Exception:
                pass

        total_dur = orig_cuts["original_duration"]
        final_edited_dur = sum(end - start for start, end in adjusted_keeps)
        saved_sec = total_dur - final_edited_dur

        return {
            "rough_cut_id": rough_cut["rough_cut_id"],
            "media_path": rough_cut["media_path"],
            "user_id": user_id,
            "template_name": rough_cut["template"]["name"],
            "final_keep_intervals": adjusted_keeps,
            "final_brolls": final_brolls,
            "chapters": rough_cut.get("chapters", []),
            "subtitles_markup": rough_cut.get("subtitles_markup", ""),
            "stats": {
                "original_duration_sec": total_dur,
                "final_duration_sec": round(final_edited_dur, 2),
                "saved_time_sec": round(saved_sec, 2),
                "cuts_count": len(adjusted_keeps)
            },
            "feedback_applied": {
                "pacing_delta_sec": pacing_delta,
                "restored_cuts_count": len(restored_indices),
                "approved_brolls_count": len(final_brolls)
            },
            "status": "ready_for_final_outlet"
        }

    def _merge_intervals(self, intervals: List[tuple]) -> List[tuple]:
        if not intervals:
            return []
        sorted_ints = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_ints[0]]
        for start, end in sorted_ints[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end + 0.08:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged
