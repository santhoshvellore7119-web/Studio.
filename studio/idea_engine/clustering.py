import math
from typing import List, Dict, Any
from collections import defaultdict
import numpy as np


class TopicClusteringEngine:
    """Clusters video titles into semantic topics and computes Topic Saturation Index (TSI)."""

    def __init__(self):
        # Canonical cluster keywords for grouping
        self.clusters = {
            "AI & Local LLMs": ["ai", "llm", "ollama", "gpt", "model", "claude", "local", "deepseek", "qwen", "coding"],
            "Video Editing & DaVinci": ["editing", "davinci", "resolve", "cut", "b-roll", "subtitles", "capcut", "premiere", "short"],
            "Hardware & PC Builds": ["gpu", "pc", "build", "m4", "mac", "benchmark", "budget", "hardware", "rtx", "card"],
            "Creator Growth & Strategy": ["algorithm", "views", "subscribers", "retention", "hook", "100k", "youtube", "earn"],
            "Productivity & Workflow": ["routine", "notion", "docker", "setup", "tips", "terminal", "automate", "free"]
        }

    def assign_cluster(self, title: str) -> str:
        """Assign title to semantic cluster based on token overlap or return General."""
        lower = title.lower()
        best_cluster = "General"
        max_score = 0

        for cluster, keywords in self.clusters.items():
            score = sum(1 for kw in keywords if kw in lower)
            if score > max_score:
                max_score = score
                best_cluster = cluster

        return best_cluster

    def analyze_clusters(self, videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Group video records into clusters, compute Topic Saturation Index and identify content gaps."""
        grouped = defaultdict(list)
        for v in videos:
            c = self.assign_cluster(v["title"])
            grouped[c].append(v)

        results = []
        for cluster_name, vids in grouped.items():
            video_count = len(vids)
            total_views = sum(v.get("views", 0) for v in vids)
            avg_views = total_views / video_count if video_count > 0 else 0
            avg_ratio = sum(v.get("views_per_sub_ratio", 1.0) for v in vids) / video_count if video_count > 0 else 1.0

            # Topic Saturation Index (TSI): Higher means saturated, Lower (<0.5) means high-opportunity gap
            # Estimated viewer velocity: normalized by average ratio
            velocity_proxy = max(avg_ratio, 0.1) * 100.0
            tsi = round(video_count / (velocity_proxy + 1.0), 3)

            is_content_gap = tsi < 0.6 and avg_ratio >= 1.5

            results.append({
                "cluster": cluster_name,
                "video_count": video_count,
                "total_views": total_views,
                "avg_views_per_sub_ratio": round(avg_ratio, 2),
                "topic_saturation_index": tsi,
                "is_content_gap": is_content_gap,
                "sample_titles": [v["title"] for v in vids[:3]]
            })

        results.sort(key=lambda x: x["avg_views_per_sub_ratio"], reverse=True)
        return results
