from typing import List, Dict, Any


class CommunityPainPointClient:
    """Discovers high-intent questions, creator frustrations, and underserved queries."""

    def fetch_pain_points(self, topic: str = "video editing") -> List[Dict[str, Any]]:
        sample_pain_points = [
            {
                "query": "How do I remove silence and filler words automatically in DaVinci Resolve without paying for plugins?",
                "source": "r/davinciresolve",
                "upvotes": 420,
                "sentiment_frustration": 0.88,
                "theme": "Free Workflow Automation"
            },
            {
                "query": "Why do my YouTube videos get 0 impressions after the first 2 hours?",
                "source": "r/NewTubers",
                "upvotes": 650,
                "sentiment_frustration": 0.94,
                "theme": "Hook & CTR Retention"
            },
            {
                "query": "Is there a good speech-to-text tool that understands spoken Tamil without weird English transliteration?",
                "source": "r/chennai",
                "upvotes": 280,
                "sentiment_frustration": 0.79,
                "theme": "Indic Multilingual Whisper"
            },
            {
                "query": "How to run local AI coding assistants completely offline without token limits?",
                "source": "r/LocalLLaMA",
                "upvotes": 890,
                "sentiment_frustration": 0.72,
                "theme": "Ollama / CLI Tools"
            }
        ]
        return sample_pain_points
