import pytest
from studio.feedback_loop.diff_engine import ScriptDiffEngine
from studio.feedback_loop.dpo_curator import DPOCurator
from studio.database.session import SessionLocal, init_db


def test_script_diff_and_dpo_pair_extraction():
    init_db()
    diff_engine = ScriptDiffEngine()
    orig = "### HOOK\nIn this video we will discuss budget GPUs.\n[B-ROLL: desk setup]\nHere is the test."
    edited = "### HOOK\n₹15,000-க்கு GPU வாங்கலாமா? 5 Cards Real Test results!\n[B-ROLL: desk setup]\nHere is the test."

    diff_data = diff_engine.compute_diff(orig, edited)
    assert diff_data["is_significantly_edited"] is True
    assert diff_data["hook_modified"] is True

    pairs = diff_engine.extract_preference_pairs("Budget GPUs in Tamil", orig, edited, language="ta")
    assert len(pairs) >= 1
    hook_pair = pairs[0]
    assert "₹15,000" in hook_pair["chosen"]
    assert "In this video" in hook_pair["rejected"]


def test_dpo_curator_export(tmp_path):
    init_db()
    db = SessionLocal()
    curator = DPOCurator(export_dir=tmp_path)
    curator.record_feedback(
        db,
        prompt="Viral hook test",
        chosen="High CTR chosen text",
        rejected="Boring rejected text",
        language="en"
    )
    exp = curator.export_dataset_jsonl(db, "test_dpo.jsonl")
    assert exp.exists()
    content = exp.read_text(encoding="utf-8")
    assert "High CTR chosen text" in content
    assert "Boring rejected text" in content
    db.close()
