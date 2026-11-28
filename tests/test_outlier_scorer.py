import pytest
import numpy as np
from studio.idea_engine.outlier_scorer import OutlierScorer


def test_feature_extraction():
    scorer = OutlierScorer()
    feats = scorer.extract_features(
        "I Tested 7 Budget AI Tools (Don't Buy Until You See This)",
        subscriber_count=50000,
        topic_tsi=0.4
    )
    assert isinstance(feats, np.ndarray)
    assert len(feats) == 9
    # Check that parenthesis and numbers are detected
    assert feats[2] == 1.0  # has_parenthesis
    assert feats[3] == 1.0  # has_number


def test_score_prediction():
    scorer = OutlierScorer()
    viral_title = "₹15,000-க்கு Best Editing PC Build பண்ணலாமா? 2026 Reality Test!"
    score = scorer.score_idea(viral_title)
    assert isinstance(score, float)
    assert score > 0.0


def test_online_retraining():
    scorer = OutlierScorer()
    pairs = [
        ("High Performing Viral Case Study #1", 4.5),
        ("Why Everyone Fails at Coding in 2026", 3.2),
        ("Vlog Daily Update 1", 0.3),
        ("Generic Lecture Topic", 0.2),
        ("Another Random Topic Video", 0.8),
    ]
    scorer.retrain(pairs)
    new_score = scorer.score_idea("High Performing Viral Case Study #1")
    assert new_score > 1.0
