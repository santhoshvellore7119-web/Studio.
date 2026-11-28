import json
from pathlib import Path
from typing import List, Dict, Any
from sqlalchemy.orm import Session
from studio.config import settings
from studio.database.models import DPOPreferencePair


class DPOCurator:
    """Manages Direct Preference Optimization (DPO) datasets generated from creator feedback."""

    def __init__(self, export_dir: Path = settings.dpo_dir):
        self.export_dir = export_dir
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def record_feedback(
        self,
        db: Session,
        prompt: str,
        chosen: str,
        rejected: str,
        language: str = "en",
        source: str = "creator_diff"
    ) -> DPOPreferencePair:
        """Save a new preference pair to DB."""
        pair = DPOPreferencePair(
            prompt=prompt,
            chosen_response=chosen,
            rejected_response=rejected,
            language=language,
            source=source
        )
        db.add(pair)
        db.commit()
        db.refresh(pair)
        return pair

    def export_dataset_jsonl(self, db: Session, filename: str = "dpo_training_dataset.jsonl") -> Path:
        """Export all recorded preference pairs to JSONL file ready for fine-tuning."""
        pairs = db.query(DPOPreferencePair).all()
        filepath = self.export_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            for p in pairs:
                line = json.dumps(p.to_dict(), ensure_ascii=False)
                f.write(line + "\n")

        return filepath

    def get_stats(self, db: Session) -> Dict[str, Any]:
        """Summary of accumulated alignment data."""
        total = db.query(DPOPreferencePair).count()
        by_source = {}
        for p in db.query(DPOPreferencePair).all():
            by_source[p.source] = by_source.get(p.source, 0) + 1

        return {
            "total_preference_pairs": total,
            "by_source": by_source,
            "export_location": str(self.export_dir)
        }
