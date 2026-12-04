import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session
from studio.database.session import get_db
from studio.database.models import ScriptDocument, ScriptRevisionDiff
from studio.database.vector_store import LocalVectorStore
from studio.idea_engine.scriptwriter import RetentionScriptwriter
from studio.feedback_loop.diff_engine import ScriptDiffEngine
from studio.feedback_loop.dpo_curator import DPOCurator
from studio.personalization.persona_engine import PersonaEngine
from studio.security import require_api_auth

router = APIRouter(
    prefix="/api/scripts",
    tags=["Scriptwriting"],
    dependencies=[Depends(require_api_auth)],
)

vector_store = LocalVectorStore()
scriptwriter = RetentionScriptwriter(vector_store)
diff_engine = ScriptDiffEngine()
dpo_curator = DPOCurator()
persona_engine = PersonaEngine()


class GenerateScriptRequest(BaseModel):
    title: str
    idea_id: Optional[int] = None
    user_id: str = "default_creator"
    niche: str = "Technology"
    language: str = "en"
    video_type: str = "Long-form (6-10 min)"
    target_audience: str = "Creators & Enthusiasts"


class ReviseScriptRequest(BaseModel):
    edited_text: str
    user_id: str = "default_creator"
    creator_rating: int = 5
    feedback_notes: Optional[str] = ""


@router.post("/generate")
def generate_script(req: GenerateScriptRequest, db: Session = Depends(get_db)):
    """Generate retention-engineered script with B-roll cues personalized 'to a T'."""
    script_data = scriptwriter.generate_script(
        title=req.title,
        niche=req.niche,
        language=req.language,
        video_type=req.video_type,
        target_audience=req.target_audience,
        db_session=db,
        user_id=req.user_id
    )

    doc = ScriptDocument(
        idea_id=req.idea_id,
        title=req.title,
        language=req.language,
        hook_text=script_data["hook_text"],
        hook_alternatives=json.dumps(script_data["hook_alternatives"]),
        full_script_content=script_data["full_script_content"],
        visual_cues=json.dumps(script_data["visual_cues"]),
        sfx_cues=json.dumps(script_data["sfx_cues"]),
        version=1
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    return {
        "id": doc.id,
        "title": doc.title,
        "language": doc.language,
        "hook_text": doc.hook_text,
        "hook_alternatives": script_data["hook_alternatives"],
        "full_script": doc.full_script_content,
        "visual_cues": script_data["visual_cues"],
        "sfx_cues": script_data["sfx_cues"],
        "word_count": script_data["word_count"],
        "estimated_duration_sec": script_data["estimated_duration_sec"]
    }


@router.post("/{script_id}/revise")
def revise_script(script_id: int, req: ReviseScriptRequest, db: Session = Depends(get_db)):
    """Record creator modifications, calculate diffs, and generate DPO preference pairs."""
    doc = db.query(ScriptDocument).filter(ScriptDocument.id == script_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Script not found")

    original_text = doc.full_script_content
    diff_data = diff_engine.compute_diff(original_text, req.edited_text)

    # Save revision diff
    revision = ScriptRevisionDiff(
        script_id=doc.id,
        original_text=original_text,
        edited_text=req.edited_text,
        diff_summary=json.dumps(diff_data),
        creator_rating=req.creator_rating,
        feedback_notes=req.feedback_notes or ""
    )
    db.add(revision)

    # Update script doc
    doc.full_script_content = req.edited_text
    doc.is_user_edited = True
    doc.version += 1
    db.commit()

    # Hyper-tune creator persona 'to a T'
    persona_learning = persona_engine.learn_from_edit(
        db=db,
        user_id=req.user_id,
        original_text=original_text,
        edited_text=req.edited_text
    )

    # Extract DPO training pairs if modified
    pairs = diff_engine.extract_preference_pairs(
        prompt=doc.title,
        original_text=original_text,
        edited_text=req.edited_text,
        language=doc.language
    )

    created_pairs_count = 0
    for p in pairs:
        dpo_curator.record_feedback(
            db=db,
            prompt=p["prompt"],
            chosen=p["chosen"],
            rejected=p["rejected"],
            language=p["language"],
            source=p["source"]
        )
        created_pairs_count += 1

    return {
        "status": "revision_saved",
        "script_id": doc.id,
        "new_version": doc.version,
        "similarity_ratio": diff_data["similarity_ratio"],
        "hook_modified": diff_data["hook_modified"],
        "dpo_pairs_generated": created_pairs_count,
        "persona_tuning": persona_learning
    }


@router.get("/{script_id}")
def get_script(script_id: int, db: Session = Depends(get_db)):
    """Retrieve script details and revision history."""
    doc = db.query(ScriptDocument).filter(ScriptDocument.id == script_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Script not found")

    return {
        "id": doc.id,
        "title": doc.title,
        "language": doc.language,
        "hook_text": doc.hook_text,
        "hook_alternatives": json.loads(doc.hook_alternatives or "[]"),
        "full_script": doc.full_script_content,
        "visual_cues": json.loads(doc.visual_cues or "[]"),
        "sfx_cues": json.loads(doc.sfx_cues or "[]"),
        "version": doc.version,
        "is_user_edited": doc.is_user_edited
    }
