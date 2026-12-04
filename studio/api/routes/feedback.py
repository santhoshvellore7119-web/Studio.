from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import List, Optional
from sqlalchemy.orm import Session
from studio.database.session import get_db
from studio.database.vector_store import LocalVectorStore
from studio.idea_engine.outlier_scorer import OutlierScorer
from studio.feedback_loop.dpo_curator import DPOCurator
from studio.feedback_loop.telemetry_sync import TelemetrySyncEngine
from studio.feedback_loop.auto_trainer import AutoTrainer
from studio.training.trainer_harness import IterativeTrainingHarness
from studio.security import require_api_auth

router = APIRouter(
    prefix="/api/feedback",
    tags=["Feedback & Self-Training"],
    dependencies=[Depends(require_api_auth)],
)

vector_store = LocalVectorStore()
outlier_scorer = OutlierScorer()
dpo_curator = DPOCurator()
telemetry_engine = TelemetrySyncEngine()
auto_trainer = AutoTrainer(vector_store, outlier_scorer, dpo_curator)
trainer_harness = IterativeTrainingHarness(outlier_scorer, dpo_curator=dpo_curator, vector_store=vector_store)


class TelemetryRequest(BaseModel):
    video_id: str
    impression_ctr: float
    avg_view_percentage: float
    views_24h: int
    views_7d: int
    retention_curve: Optional[List[float]] = None
    script_id: Optional[int] = None


class BenchmarkTrainRequest(BaseModel):
    n_samples: int = 500
    n_epochs: int = 4
    user_id: str = "santhosh_creator"


@router.post("/telemetry")
def record_telemetry(req: TelemetryRequest, db: Session = Depends(get_db)):
    """Ingest post-publishing YouTube telemetry and evaluate retention."""
    record = telemetry_engine.record_telemetry(
        db=db,
        video_id=req.video_id,
        impression_ctr=req.impression_ctr,
        avg_view_percentage=req.avg_view_percentage,
        views_24h=req.views_24h,
        views_7d=req.views_7d,
        retention_curve=req.retention_curve,
        script_id=req.script_id
    )

    evaluation = telemetry_engine.evaluate_retention_curve(req.retention_curve or [])
    return {
        "status": "telemetry_recorded",
        "id": record.id,
        "evaluation": evaluation
    }


@router.post("/train-now")
def run_auto_training(db: Session = Depends(get_db)):
    """Trigger the continuous learning and model alignment cycle."""
    report = auto_trainer.run_training_cycle(db)
    return {"training_report": report}


@router.get("/stats")
def get_feedback_stats(db: Session = Depends(get_db)):
    """View status of self-training dataset and preference pairs."""
    return dpo_curator.get_stats(db)


@router.post("/benchmark-train")
def run_benchmark_training(req: BenchmarkTrainRequest, db: Session = Depends(get_db)):
    """Execute large-scale multi-format training and persona adaptation simulation."""
    summary = trainer_harness.run_training_simulation(
        db=db,
        n_samples=req.n_samples,
        n_epochs=req.n_epochs,
        user_id=req.user_id
    )
    return summary
