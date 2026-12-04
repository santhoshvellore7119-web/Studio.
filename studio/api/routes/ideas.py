from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session
from studio.database.session import get_db
from studio.database.models import Channel, VideoSnapshot, IdeaConcept
from studio.idea_engine.ingestion.youtube_client import YouTubeDataClient
from studio.idea_engine.clustering import TopicClusteringEngine
from studio.idea_engine.outlier_scorer import OutlierScorer
from studio.idea_engine.generator import IdeaGenerator
from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer
from studio.idea_engine.channel_studio_analyzer import ChannelStudioAnalyzer
from studio.security import require_api_auth

router = APIRouter(
    prefix="/api/ideas",
    tags=["Idea Engine"],
    dependencies=[Depends(require_api_auth)],
)

clustering_engine = TopicClusteringEngine()
outlier_scorer = OutlierScorer()
idea_generator = IdeaGenerator(outlier_scorer)
algorithm_analyzer = YouTubeAlgorithmAnalyzer()
channel_studio_analyzer = ChannelStudioAnalyzer()


class IngestChannelRequest(BaseModel):
    channel_name_or_id: str
    max_videos: int = 20


class GenerateIdeasRequest(BaseModel):
    topic: str
    niche: str = "Technology"
    language: str = "en"
    audience: str = "Creators & Developers"
    count: int = 5


class ScoreTitleRequest(BaseModel):
    title: str
    subscribers: int = 50000


@router.post("/ingest")
def ingest_channel(req: IngestChannelRequest, db: Session = Depends(get_db)):
    """Ingest channel metadata, populate snapshots, and calculate views/subscribers ratios."""
    yt_client = YouTubeDataClient()
    data = yt_client.fetch_channel_videos(req.channel_name_or_id, req.max_videos)

    # Save or update channel
    ch = db.query(Channel).filter(Channel.channel_id == data["channel_id"]).first()
    if not ch:
        ch = Channel(
            channel_id=data["channel_id"],
            title=data["title"],
            subscriber_count=data["subscriber_count"]
        )
        db.add(ch)
        db.commit()
    else:
        ch.subscriber_count = data["subscriber_count"]

    # Save video snapshots
    added = 0
    for v in data["videos"]:
        existing = db.query(VideoSnapshot).filter(VideoSnapshot.video_id == v["video_id"]).first()
        if not existing:
            snap = VideoSnapshot(
                video_id=v["video_id"],
                channel_id=data["channel_id"],
                title=v["title"],
                description=v["description"],
                view_count=v["views"],
                like_count=v["likes"],
                comment_count=v["comments"],
                views_per_sub_ratio=v["views_per_sub_ratio"],
                outlier_score=outlier_scorer.score_idea(v["title"], data["subscriber_count"]),
                topic_cluster=clustering_engine.assign_cluster(v["title"])
            )
            db.add(snap)
            added += 1

    db.commit()
    return {
        "status": "success",
        "channel_title": data["title"],
        "subscribers": data["subscriber_count"],
        "videos_ingested": added,
        "total_available": len(data["videos"]),
        "is_simulated": bool(data.get("is_simulated", False)),
        "source": data.get("source"),
        "warning": data.get("warning"),
    }


@router.get("/clusters")
def get_topic_clusters(db: Session = Depends(get_db)):
    """Analyze cluster saturation and identify Blue Ocean content gaps."""
    snapshots = db.query(VideoSnapshot).all()
    videos_data = [
        {"title": s.title, "views": s.view_count, "views_per_sub_ratio": s.views_per_sub_ratio}
        for s in snapshots
    ]
    clusters = clustering_engine.analyze_clusters(videos_data)
    return {"clusters": clusters}


@router.post("/generate")
def generate_ideas(req: GenerateIdeasRequest, db: Session = Depends(get_db)):
    """Generate ideas ranked by Alpha Outlier Score."""
    results = idea_generator.generate_ideas(
        topic=req.topic,
        niche=req.niche,
        language=req.language,
        audience=req.audience,
        count=req.count
    )

    # Save to idea_concepts table
    saved = []
    for item in results:
        concept = IdeaConcept(
            title=item["title"],
            niche=req.niche,
            topic_cluster=clustering_engine.assign_cluster(item["title"]),
            language=req.language,
            target_audience=req.audience,
            estimated_alpha_score=item["alpha_score"],
            rationale=item["hook_premise"]
        )
        db.add(concept)
        db.commit()
        db.refresh(concept)
        saved.append({
            "id": concept.id,
            "title": concept.title,
            "alpha_score": concept.estimated_alpha_score,
            "angle": item["angle"],
            "hook_premise": item["hook_premise"],
            "format": item["format"]
        })

    return {"ideas": saved}


@router.post("/score")
def score_title(req: ScoreTitleRequest):
    """Predict performance score for any custom title."""
    score = outlier_scorer.score_idea(req.title, req.subscribers)
    return {
        "title": req.title,
        "alpha_score": score,
        "predicted_outperformance": f"{round(score * 100)}% of channel average"
    }


class AlgorithmSuggestRequest(BaseModel):
    genre: str = "Tech"
    interest: str = "AI Video Editing"
    language: str = "en"
    target_goal: str = "balanced"  # "faster_reach", "high_remuneration", "balanced"
    count: int = 5


class ChannelAuditRequest(BaseModel):
    channel_handle_or_id: str
    max_videos: int = 20
    studio_export_json: Optional[str] = None


@router.post("/algorithm-suggest")
def suggest_algorithm_topics(req: AlgorithmSuggestRequest):
    """Suggest data-backed topics optimized for algorithmic reach velocity and high remuneration (RPM)."""
    suggestions = algorithm_analyzer.suggest_algorithm_topics(
        genre=req.genre,
        interest=req.interest,
        language=req.language,
        target_goal=req.target_goal,
        count=req.count
    )
    return {"suggestions": [s.model_dump() for s in suggestions]}


@router.post("/channel-audit")
def audit_channel_metrics(req: ChannelAuditRequest):
    """Perform diagnostic audit on channel studio metrics, CTR packaging, and profile SEO."""
    if req.studio_export_json:
        report = channel_studio_analyzer.audit_studio_export_json(req.studio_export_json)
    else:
        report = channel_studio_analyzer.audit_channel_by_handle(req.channel_handle_or_id, req.max_videos)
    return report.model_dump()

