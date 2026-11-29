import re
from typing import List, Dict, Any, Tuple, Optional
from pydantic import BaseModel, Field


class CondensedSegment(BaseModel):
    segment_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str
    importance_score: float
    section_role: str  # "hook_intro", "core_insight", "benchmark_proof", "conclusion"


class CondensationReport(BaseModel):
    original_duration_sec: float
    target_duration_sec: float
    final_duration_sec: float
    compression_ratio_pct: float
    kept_segments_count: int
    discarded_segments_count: int
    selected_intervals: List[Tuple[float, float]]
    retained_words: List[Dict[str, Any]]
    narrative_summary: str


class NarrativeCondenser:
    """Condenses long raw footage (e.g. 20-30 minutes) into a concise, high-retention video

    (e.g. 6-10 minutes) by identifying core insights, proofs, and removing rambling and tangents.
    """

    PRESETS = {
        "punchy_retention": 450.0,    # ~7.5 minutes
        "balanced_deepdive": 660.0,   # ~11 minutes
        "ultra_longform": 900.0,      # ~15 minutes
        "viral_short": 55.0,          # ~55 seconds
        "full_polish": 999999.0       # Full length polish: 100% content kept, retakes & dead air purged
    }

    HIGH_VALUE_INDICATORS = [
        "because", "reason", "benchmark", "result", "tested", "proves", "important",
        "first", "second", "third", "finally", "step", "fix", "solution", "money",
        "faster", "speed", "performance", "price", "worth", "conclusion", "verdict"
    ]

    RAMBLING_INDICATORS = [
        "anyway", "by the way", "as i was saying", "you know what i mean",
        "sort of", "kind of", "etcetera", "so yeah", "basically like"
    ]

    def condense_narrative(
        self,
        words: List[Dict[str, Any]],
        keep_intervals: List[Tuple[float, float]],
        target_preset: str = "punchy_retention",
        custom_target_sec: Optional[float] = None
    ) -> CondensationReport:
        """Evaluates each candidate spoken interval, scores narrative importance,

        and selects the top continuous segments to fit the requested target duration.
        """
        if not keep_intervals:
            return CondensationReport(
                original_duration_sec=0.0,
                target_duration_sec=0.0,
                final_duration_sec=0.0,
                compression_ratio_pct=0.0,
                kept_segments_count=0,
                discarded_segments_count=0,
                selected_intervals=[],
                retained_words=[],
                narrative_summary="No footage intervals provided."
            )

        original_total_dur = round(sum(end - start for start, end in keep_intervals), 2)
        target_budget = custom_target_sec or self.PRESETS.get(target_preset, 450.0)

        # If raw footage is already shorter than target budget, keep all
        if original_total_dur <= target_budget * 1.05:
            return CondensationReport(
                original_duration_sec=original_total_dur,
                target_duration_sec=target_budget,
                final_duration_sec=original_total_dur,
                compression_ratio_pct=0.0,
                kept_segments_count=len(keep_intervals),
                discarded_segments_count=0,
                selected_intervals=keep_intervals,
                retained_words=words,
                narrative_summary=f"Footage ({original_total_dur}s) fits comfortably within target budget ({target_budget}s)."
            )

        # 1. Map words to intervals and score each segment
        scored_segments: List[CondensedSegment] = []
        for idx, (start, end) in enumerate(keep_intervals, 1):
            seg_words = [w for w in words if w["start"] >= (start - 0.1) and w["end"] <= (end + 0.1)]
            seg_text = " ".join(w["word"] for w in seg_words).strip()
            dur = round(end - start, 2)

            # Score segment based on position and content
            score = 50.0
            lower = seg_text.lower()

            # Hook anchor: First 60s of footage is given maximum priority
            if start <= 60.0:
                score += 55.0
                role = "hook_intro"
            # Conclusion anchor: Final 60s of footage
            elif start >= (keep_intervals[-1][1] - 60.0):
                score += 40.0
                role = "conclusion"
            else:
                role = "core_insight"

            # Content value signals
            if any(w in lower for w in self.HIGH_VALUE_INDICATORS):
                score += 20.0
            if re.search(r"\d+", seg_text) or any(s in seg_text for s in ["₹", "$", "%"]):
                score += 15.0
                role = "benchmark_proof" if role == "core_insight" else role

            # Penalty for rambling markers
            if any(w in lower for w in self.RAMBLING_INDICATORS):
                score -= 25.0

            scored_segments.append(CondensedSegment(
                segment_id=idx,
                start_sec=start,
                end_sec=end,
                duration_sec=dur,
                text=seg_text,
                importance_score=score,
                section_role=role
            ))

        # 2. Greedy selection to hit target duration budget while respecting narrative flow
        # Always prioritize hook and conclusion, then fill with highest-scoring insights
        selected_indices = set()
        current_dur = 0.0

        # Pass 1: Mandatory Hook & Conclusion
        for i, s in enumerate(scored_segments):
            if s.section_role in ["hook_intro", "conclusion"] and (current_dur + s.duration_sec) <= target_budget:
                selected_indices.add(i)
                current_dur += s.duration_sec

        # Pass 2: Sort remaining segments by importance density (score / duration)
        remaining = [i for i in range(len(scored_segments)) if i not in selected_indices]
        remaining.sort(key=lambda i: scored_segments[i].importance_score / max(1.0, scored_segments[i].duration_sec), reverse=True)

        for i in remaining:
            s = scored_segments[i]
            if (current_dur + s.duration_sec) <= target_budget * 1.05:
                selected_indices.add(i)
                current_dur += s.duration_sec

        # 3. Restore chronological order
        final_indices = sorted(list(selected_indices))
        selected_intervals = [(scored_segments[i].start_sec, scored_segments[i].end_sec) for i in final_indices]
        
        # Merge adjacent intervals that are less than 0.4s apart
        merged_intervals = []
        for s, e in selected_intervals:
            if not merged_intervals:
                merged_intervals.append([s, e])
            else:
                prev_s, prev_e = merged_intervals[-1]
                if s - prev_e <= 0.40:
                    merged_intervals[-1][1] = e
                else:
                    merged_intervals.append([s, e])

        final_intervals = [(round(s, 2), round(e, 2)) for s, e in merged_intervals]
        final_dur = round(sum(e - s for s, e in final_intervals), 2)
        compression = round(((original_total_dur - final_dur) / original_total_dur) * 100, 1)

        # Filter words
        retained_words = []
        for s, e in final_intervals:
            retained_words.extend([w for w in words if w["start"] >= (s - 0.1) and w["end"] <= (e + 0.1)])

        summary = (
            f"Condensed from {original_total_dur}s down to {final_dur}s (-{compression}% reduction). "
            f"Preserved {len(final_intervals)} high-impact segments covering Hook, Core Proofs, and Verdict."
        )

        return CondensationReport(
            original_duration_sec=original_total_dur,
            target_duration_sec=target_budget,
            final_duration_sec=final_dur,
            compression_ratio_pct=compression,
            kept_segments_count=len(final_intervals),
            discarded_segments_count=len(scored_segments) - len(final_indices),
            selected_intervals=final_intervals,
            retained_words=retained_words,
            narrative_summary=summary
        )
