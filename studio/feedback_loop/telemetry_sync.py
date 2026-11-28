import json
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from studio.database.models import YouTubeTelemetry


class TelemetrySyncEngine:
    """Ingests and evaluates post-publishing creator metrics to close the learning loop."""

    def record_telemetry(
        self,
        db: Session,
        video_id: str,
        impression_ctr: float,
        avg_view_percentage: float,
        views_24h: int,
        views_7d: int,
        retention_curve: Optional[List[float]] = None,
        script_id: Optional[int] = None
    ) -> YouTubeTelemetry:
        """Log real YouTube video performance."""
        record = YouTubeTelemetry(
            video_id=video_id,
            script_id=script_id,
            impression_ctr=round(impression_ctr, 2),
            avg_view_percentage=round(avg_view_percentage, 2),
            views_24h=views_24h,
            views_7d=views_7d,
            retention_curve_json=json.dumps(retention_curve or [])
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    def evaluate_retention_curve(self, retention_curve: List[float]) -> Dict[str, Any]:
        """
        Analyze drop-off at key milestone seconds:
        - 15s Retention: Primary test of verbal hook.
        - 30s Retention: Test of core value promise.
        - 60s Retention: Test of pattern interrupt.
        """
        if not retention_curve:
            return {"status": "insufficient_data", "retention_at_15s": 0.0, "retention_at_30s": 0.0}

        ret_15 = retention_curve[min(15, len(retention_curve) - 1)]
        ret_30 = retention_curve[min(30, len(retention_curve) - 1)]
        ret_60 = retention_curve[min(60, len(retention_curve) - 1)]

        hook_grade = "A+" if ret_15 >= 75.0 else ("B" if ret_15 >= 60.0 else "C (Needs Hook Redesign)")
        
        return {
            "retention_at_15s": ret_15,
            "retention_at_30s": ret_30,
            "retention_at_60s": ret_60,
            "hook_grade": hook_grade,
            "is_viral_candidate": ret_30 >= 70.0
        }
