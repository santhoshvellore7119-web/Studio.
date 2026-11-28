import datetime
from typing import List, Dict, Any


class TrendsClient:
    """Discovers trending topics, breakout keywords, and search velocity."""

    def get_trending_topics(self, category: str = "technology", geo: str = "IN") -> List[Dict[str, Any]]:
        """Fetch high-velocity search queries."""
        trends_catalog = {
            "technology": [
                {"keyword": "Local LLM coding setup", "velocity_score": 92, "growth": "+350%", "category": "AI"},
                {"keyword": "DaVinci Resolve 19 auto cut", "velocity_score": 88, "growth": "+210%", "category": "Video Editing"},
                {"keyword": "RTX 5070 video render benchmark", "velocity_score": 85, "growth": "+190%", "category": "Hardware"},
                {"keyword": "Tamil tech creator tools", "velocity_score": 79, "growth": "+140%", "category": "Creator"},
                {"keyword": "Claude Code CLI terminal workflow", "velocity_score": 95, "growth": "+480%", "category": "DevTools"},
                {"keyword": "Whisper AI speech to text local", "velocity_score": 81, "growth": "+120%", "category": "AI"},
            ],
            "creators": [
                {"keyword": "YouTube Shorts 0 views fix 2026", "velocity_score": 96, "growth": "+420%", "category": "Algorithm"},
                {"keyword": "Best free B-roll websites", "velocity_score": 76, "growth": "+80%", "category": "Editing"},
                {"keyword": "How to write retention hooks", "velocity_score": 89, "growth": "+230%", "category": "Scriptwriting"},
                {"keyword": "Viral sound effects for talking head", "velocity_score": 72, "growth": "+65%", "category": "Audio"},
            ]
        }
        return trends_catalog.get(category.lower(), trends_catalog["technology"])
