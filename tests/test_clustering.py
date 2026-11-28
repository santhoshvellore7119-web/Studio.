import pytest
from studio.idea_engine.clustering import TopicClusteringEngine


def test_cluster_assignment():
    engine = TopicClusteringEngine()
    assert engine.assign_cluster("How to install Ollama local LLM") == "AI & Local LLMs"
    assert engine.assign_cluster("DaVinci Resolve 19 Jump Cut Tutorial") == "Video Editing & DaVinci"
    assert engine.assign_cluster("Budget GPU Comparison Test") == "Hardware & PC Builds"


def test_saturation_and_content_gaps():
    engine = TopicClusteringEngine()
    videos = [
        {"title": "Local LLM video #1", "views": 150000, "views_per_sub_ratio": 3.2},
        {"title": "Local LLM video #2", "views": 90000, "views_per_sub_ratio": 2.1},
        {"title": "General Vlog #1", "views": 1000, "views_per_sub_ratio": 0.2},
    ]
    clusters = engine.analyze_clusters(videos)
    assert len(clusters) > 0
    top_cluster = clusters[0]
    assert "topic_saturation_index" in top_cluster
    assert "is_content_gap" in top_cluster
