import pytest
from studio.database.session import SessionLocal, init_db
from studio.training.dataset_generator import LargeScaleDatasetGenerator
from studio.training.trainer_harness import IterativeTrainingHarness
from studio.personalization.persona_engine import PersonaEngine
from fastapi.testclient import TestClient
from studio.api.app import app

client = TestClient(app)


def test_dataset_generator_volume_and_diversity():
    gen = LargeScaleDatasetGenerator()
    dataset = gen.generate_dataset(n_samples=250)
    assert len(dataset) == 250

    genres = {d["genre"] for d in dataset}
    formats = {d["format"] for d in dataset}
    languages = {d["language"] for d in dataset}

    assert len(genres) >= 6
    assert len(formats) >= 4
    assert "ta" in languages or "en" in languages

    # Check virality distribution
    outliers = [d for d in dataset if d["is_viral_outlier"]]
    assert len(outliers) > 0


def test_iterative_training_harness_multi_epoch():
    init_db()
    db = SessionLocal()
    harness = IterativeTrainingHarness()

    report = harness.run_training_simulation(
        db=db,
        n_samples=150,
        n_epochs=3,
        user_id="test_large_scale_user"
    )

    assert report["status"] == "training_complete"
    assert len(report["epochs"]) == 3
    assert report["dpo_pairs_accumulated"] > 0
    assert "final_accuracy" in report

    first_epoch = report["epochs"][0]
    last_epoch = report["epochs"][-1]

    # Verify that cliché leakage decreased across epochs
    assert last_epoch["cliche_leakage_pct"] <= first_epoch["cliche_leakage_pct"]
    # Verify that signature adoption increased across epochs
    assert last_epoch["signature_adoption_pct"] >= first_epoch["signature_adoption_pct"]

    db.close()


def test_persona_self_modification_convergence():
    init_db()
    db = SessionLocal()
    engine = PersonaEngine()
    user_id = "test_convergence_user"

    # Start with initial profile
    profile = engine.get_or_create_profile(db, user_id)
    initial_revisions = profile.total_revisions_learned

    # Simulate 5 iterative cycles of user feedback
    feedback_samples = [
        ("Welcome to another video friends.", "வணக்கம் நண்பர்களே! Reality test."),
        ("In today's video we will discuss.", "நேர்மையா உண்மையை பேசுவோம்."),
        ("Please subscribe to my channel.", "2026 Test Results இதோ!"),
        ("Here is the general introduction.", "இந்த ஒரு ரகசியம் போதும்!"),
        ("Click the notification bell icon.", "உண்மை என்னன்னா இதுதான்.")
    ]

    for orig, edited in feedback_samples:
        engine.learn_from_edit(db, user_id, orig, edited)

    updated_profile = engine.get_or_create_profile(db, user_id)
    assert updated_profile.total_revisions_learned == initial_revisions + 5
    db.close()


def test_benchmark_train_api():
    res = client.post(
        "/api/feedback/benchmark-train",
        json={"n_samples": 80, "n_epochs": 2, "user_id": "test_api_bench_user"}
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "training_complete"
    assert "epochs" in data
    assert len(data["epochs"]) == 2
