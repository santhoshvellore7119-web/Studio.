import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from sqlalchemy.orm import Session
from studio.database.session import get_db
from studio.personalization.persona_engine import PersonaEngine
from studio.personalization.style_transfer import StyleTransferInjector
from studio.security import require_api_auth, sanitize_output_name

router = APIRouter(
    prefix="/api/personalization",
    tags=["Personalization & Style DNA"],
    dependencies=[Depends(require_api_auth)],
)

persona_engine = PersonaEngine()
style_injector = StyleTransferInjector()


class CloneStyleRequest(BaseModel):
    user_id: str = "default_creator"
    transcripts: List[str]


class UpdateEditPrefsRequest(BaseModel):
    user_id: str = "default_creator"
    silence_threshold_sec: Optional[float] = None
    preferred_broll_pace: Optional[str] = None
    subtitle_color: Optional[str] = None
    subtitle_font: Optional[str] = None


@router.get("/profile/{user_id}")
def get_creator_profile(user_id: str, db: Session = Depends(get_db)):
    """Retrieve creator's learned Style DNA, signature catchphrases, and forbidden phrases."""
    profile = persona_engine.get_or_create_profile(db, user_id)
    return {
        "user_id": profile.user_id,
        "display_name": profile.display_name,
        "channel_handle": profile.channel_handle,
        "primary_language": profile.primary_language,
        "dialect_style": profile.dialect_style,
        "avg_hook_words": profile.avg_hook_words,
        "silence_threshold_sec": profile.silence_threshold_sec,
        "signature_catchphrases": json.loads(profile.signature_catchphrases or "[]"),
        "forbidden_words": json.loads(profile.forbidden_words or "[]"),
        "total_revisions_learned": profile.total_revisions_learned,
        "style_dna_summary": profile.style_dna_summary,
        "updated_at": profile.updated_at.isoformat() if profile.updated_at else ""
    }


@router.post("/clone-style")
def clone_creator_style(req: CloneStyleRequest, db: Session = Depends(get_db)):
    """Analyze past scripts/transcripts to immediately clone creator voice 'to a T'."""
    result = persona_engine.clone_from_past_transcripts(db, req.user_id, req.transcripts)
    return result


@router.post("/update-preferences")
def update_edit_preferences(req: UpdateEditPrefsRequest, db: Session = Depends(get_db)):
    """Update creator's personalized video editing rhythm and visual aesthetics."""
    profile = persona_engine.update_edit_preferences(
        db=db,
        user_id=req.user_id,
        silence_threshold_sec=req.silence_threshold_sec,
        preferred_broll_pace=req.preferred_broll_pace,
        subtitle_color=req.subtitle_color,
        subtitle_font=req.subtitle_font
    )
    return {
        "status": "preferences_updated",
        "silence_threshold_sec": profile.silence_threshold_sec,
        "preferred_broll_pace": profile.preferred_broll_pace,
        "subtitle_color": profile.subtitle_color_primary
    }


@router.post("/export-modelfile/{user_id}")
def export_modelfile(user_id: str, db: Session = Depends(get_db)):
    """Generate a custom Ollama Modelfile tailored specifically for this creator."""
    try:
        safe_user_id = sanitize_output_name(user_id, default_prefix="creator")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    profile = persona_engine.get_or_create_profile(db, safe_user_id)
    modelfile_path = style_injector.generate_creator_modelfile(profile)
    return {
        "status": "modelfile_generated",
        "user_id": safe_user_id,
        "modelfile_path": modelfile_path,
        "ollama_command": f"ollama create {safe_user_id}_model -f {modelfile_path}"
    }
