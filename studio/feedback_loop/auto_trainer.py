from typing import Dict, Any, List
from sqlalchemy.orm import Session
from studio.database.vector_store import LocalVectorStore
from studio.idea_engine.outlier_scorer import OutlierScorer
from studio.feedback_loop.dpo_curator import DPOCurator
from studio.database.models import ScriptRevisionDiff, YouTubeTelemetry, ScriptDocument, VideoSnapshot


class AutoTrainer:
    """Orchestrates continuous self-training across vector exemplars, Outlier ML weights, and DPO datasets."""

    def __init__(
        self,
        vector_store: LocalVectorStore,
        outlier_scorer: OutlierScorer,
        dpo_curator: DPOCurator
    ):
        self.vector_store = vector_store
        self.outlier_scorer = outlier_scorer
        self.dpo_curator = dpo_curator

    def run_training_cycle(self, db: Session) -> Dict[str, Any]:
        """
        Executes a complete self-improvement step:
        1. Ingests 5-star user-edited hooks into the Vector Exemplar store for few-shot prompt adaptation.
        2. Re-trains the LightGBM/GradientBoosting Outlier Scorer on latest observed channel ratios.
        3. Exports accumulated DPO preference dataset.
        """
        # 1. Update Vector Store with 5-star creator revisions
        five_star_revs = db.query(ScriptRevisionDiff).filter(ScriptRevisionDiff.creator_rating >= 4).all()
        new_exemplars_added = 0

        for rev in five_star_revs:
            script = db.query(ScriptDocument).filter(ScriptDocument.id == rev.script_id).first()
            if script and rev.edited_text:
                # Add edited text hook as positive exemplar
                self.vector_store.add_exemplar(
                    db=db,
                    text=rev.edited_text[:250],
                    category="hook",
                    language=script.language,
                    performance_score=float(rev.creator_rating),
                    metadata={"source": "user_revision", "script_id": script.id}
                )
                new_exemplars_added += 1

        # 2. Re-train Outlier Scorer on real video snapshots
        snapshots = db.query(VideoSnapshot).all()
        training_pairs = []
        for s in snapshots:
            if s.title and s.views_per_sub_ratio > 0:
                training_pairs.append((s.title, float(s.views_per_sub_ratio)))

        model_retrained = False
        if len(training_pairs) >= 5:
            self.outlier_scorer.retrain(training_pairs)
            model_retrained = True

        # 3. Export DPO Dataset
        dpo_export_path = self.dpo_curator.export_dataset_jsonl(db)
        dpo_stats = self.dpo_curator.get_stats(db)

        return {
            "status": "success",
            "new_exemplars_indexed": new_exemplars_added,
            "outlier_model_retrained": model_retrained,
            "training_samples_used": len(training_pairs),
            "dpo_dataset_exported": str(dpo_export_path),
            "total_dpo_pairs": dpo_stats["total_preference_pairs"]
        }
