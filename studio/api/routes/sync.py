from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from sqlalchemy.orm import Session

from studio.database.session import get_db
from studio.integrations.youtube_studio_sync import YouTubeStudioSyncManager
from studio.models.training_orchestrator import NeuralRLTrainingOrchestrator
from studio.security import require_api_auth, resolve_safe_data_path

router = APIRouter(
    prefix="/api/sync",
    tags=["YouTube Studio Sync & Neural Training"],
    dependencies=[Depends(require_api_auth)],
)

sync_manager = YouTubeStudioSyncManager()
orchestrator = NeuralRLTrainingOrchestrator()


class PublicSyncRequest(BaseModel):
    channel_handle_or_url: str
    max_videos: int = 10
    include_heatmaps: bool = True


class PushStudioDraftRequest(BaseModel):
    video_path: str
    title: str
    description: str
    tags: List[str] = []
    privacy_status: str = "private"
    captions_path: Optional[str] = None


class NeuralRLTrainRequest(BaseModel):
    harvest_new: bool = False
    max_new_videos: int = 40
    outlier_epochs: int = 35
    retention_epochs: int = 40
    rl_updates: int = 35


@router.get("/status")
def get_studio_sync_status():
    """Return exact credential & integration status for YouTube Studio Sync."""
    return sync_manager.get_sync_status()


@router.post("/public-channel")
def sync_public_channel(req: PublicSyncRequest, db: Session = Depends(get_db)):
    """Zero-credential live sync of public YouTube channel metrics, heatmaps, and transcripts into Studio DB."""
    return sync_manager.sync_public_channel(
        channel_handle_or_url=req.channel_handle_or_url,
        db=db,
        max_videos=req.max_videos,
        include_heatmaps=req.include_heatmaps,
    )


@router.post("/upload-studio-csv")
async def import_studio_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Import official YouTube Studio Analytics CSV export into Studio DB."""
    raw = await file.read()
    return sync_manager.import_studio_analytics_csv(raw.decode("utf-8", errors="replace"), db=db)


@router.post("/push-draft")
def push_draft_to_studio(req: PushStudioDraftRequest):
    """Upload rendered Master MP4, metadata, chapters, and captions to YouTube Studio (requires OAuth)."""
    try:
        safe_video = str(resolve_safe_data_path(req.video_path))
        safe_captions = str(resolve_safe_data_path(req.captions_path)) if req.captions_path else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return sync_manager.push_video_draft_to_studio(
        video_path=safe_video,
        title=req.title,
        description=req.description,
        tags=req.tags,
        privacy_status=req.privacy_status,
        captions_path=safe_captions,
    )


@router.post("/train-neural-rl")
def train_neural_and_rl_models(req: NeuralRLTrainRequest):
    """Train PyTorch Neural Outlier Net, Neural Retention Transformer, and RL PPO Editing Policy on real internet corpus."""
    return orchestrator.train_all_models(
        harvest_new=req.harvest_new,
        max_new_videos=req.max_new_videos,
        outlier_epochs=req.outlier_epochs,
        retention_epochs=req.retention_epochs,
        rl_updates=req.rl_updates,
    )


@router.get("/training-report")
def get_latest_neural_rl_report():
    """Fetch latest saved PyTorch Neural & RL training metrics report."""
    rep = orchestrator.load_latest_report()
    if not rep:
        return {"status": "not_trained_yet"}
    return rep
