import pytest
from studio.database.session import SessionLocal, init_db
from studio.edit_engine.templates import TemplateManager, TECH_REVIEW_TEMPLATE, VIRAL_SHORTS_TEMPLATE
from studio.edit_engine.rough_cutter import RoughCutter
from studio.feedback_loop.rough_edit_feedback import RoughEditFeedbackEngine
from studio.edit_engine.final_assembler import FinalOutletAssembler
from fastapi.testclient import TestClient
from studio.api.app import app

client = TestClient(app)


def test_template_manager():
    tm = TemplateManager()
    templates = tm.list_templates()
    assert len(templates) >= 4
    tech = tm.get_template("tech_review")
    assert tech.silence_threshold_sec == 0.28
    assert tech.caption_style == "karaoke_ass"


def test_rough_cutter_assembly():
    cutter = RoughCutter()
    manifest = cutter.create_rough_cut(
        media_path="sample.mp4",
        template=TECH_REVIEW_TEMPLATE,
        language="en",
        user_id="test_editor_user"
    )
    assert manifest["rough_cut_id"].startswith("rc_")
    assert "cut_analysis" in manifest
    assert len(manifest["cut_analysis"]["keep_intervals"]) >= 1
    assert "subtitles_markup" in manifest
    assert len(manifest["chapters"]) >= 1


def test_rough_edit_feedback_application():
    init_db()
    db = SessionLocal()
    cutter = RoughCutter()
    engine = RoughEditFeedbackEngine()

    rc = cutter.create_rough_cut("sample.mp4", TECH_REVIEW_TEMPLATE, user_id="test_feedback_user")
    
    # User decides to loosen cuts slightly (+0.04s) and approve B-rolls
    feedback = {
        "pacing_delta_sec": 0.04,
        "restored_cut_indices": [0],
        "broll_approvals": {"broll_1": "approved"}
    }

    approved = engine.apply_user_feedback(rc, feedback, db=db)
    assert approved["status"] == "ready_for_final_outlet"
    assert "final_keep_intervals" in approved
    assert approved["feedback_applied"]["pacing_delta_sec"] == 0.04
    db.close()


def test_final_outlet_assembly(tmp_path):
    cutter = RoughCutter()
    engine = RoughEditFeedbackEngine()
    assembler = FinalOutletAssembler()

    rc = cutter.create_rough_cut("sample.mp4", TECH_REVIEW_TEMPLATE)
    approved = engine.apply_user_feedback(rc, {"pacing_delta_sec": 0.0})
    
    outlet = assembler.assemble_final_outlet(approved, output_dir=tmp_path)
    assert outlet["status"] == "final_outlet_ready"
    assert "davinci_fcpxml" in outlet["files"]
    assert "youtube_chapters" in outlet["files"]
    assert (tmp_path / "master_timeline.fcpxml").exists()
    assert (tmp_path / "youtube_chapters.txt").exists()


def test_api_template_workflow():
    # 1. List templates
    res_t = client.get("/api/editing/templates")
    assert res_t.status_code == 200
    assert len(res_t.json()["templates"]) >= 4

    # 2. Generate rough cut
    res_rc = client.post(
        "/api/editing/rough-cut",
        json={"media_path": "mock.mp4", "template_id": "tech_review", "language": "en"}
    )
    assert res_rc.status_code == 200
    rc_data = res_rc.json()
    assert "rough_cut_id" in rc_data

    # 3. Submit feedback
    res_fb = client.post(
        "/api/editing/submit-feedback",
        json={
            "rough_cut": rc_data,
            "pacing_delta_sec": -0.02,
            "restored_cut_indices": [],
            "broll_approvals": {}
        }
    )
    assert res_fb.status_code == 200
    approved_data = res_fb.json()
    assert approved_data["status"] == "ready_for_final_outlet"

    # 4. Finalize
    res_fn = client.post(
        "/api/editing/finalize",
        json={"approved_manifest": approved_data}
    )
    assert res_fn.status_code == 200
    fn_data = res_fn.json()
    assert fn_data["status"] == "final_outlet_ready"
    assert "youtube_chapter_pack" in fn_data
