import re
from typing import List, Dict, Any


class BRollMatcher:
    """Matches script visual cues to royalty-free stock footage (Pexels / Pixabay / local assets)."""

    def extract_search_terms(self, broll_cue: str) -> str:
        """Clean and extract optimal search keywords from [B-ROLL: ...] cue."""
        cleaned = re.sub(r"\[B-ROLL:\s*", "", broll_cue, flags=re.IGNORECASE).rstrip("]")
        parts = [p.strip() for p in cleaned.split(",")]
        # First part is usually the descriptive noun phrase
        return parts[0] if parts else cleaned

    def search_stock_clips(self, query: str, count: int = 2) -> List[Dict[str, Any]]:
        """Query royalty-free stock libraries or return high-quality curated stock metadata."""
        cleaned_query = self.extract_search_terms(query).lower()
        
        # Curated catalog of license-safe, high-res stock visual assets
        stock_db = [
            {
                "id": "stock_001",
                "keywords": ["laptop", "coding", "desk", "developer", "terminal"],
                "title": "Developer typing code in modern dark studio",
                "duration": 6.5,
                "preview_url": "https://images.pexels.com/photos/574071/pexels-photo-574071.jpeg",
                "source": "Pexels (CC0)"
            },
            {
                "id": "stock_002",
                "keywords": ["shocked", "reaction", "person", "mistake", "frustrated"],
                "title": "Creator reacting with surprise at monitor",
                "duration": 4.2,
                "preview_url": "https://images.pexels.com/photos/3760263/pexels-photo-3760263.jpeg",
                "source": "Pexels (CC0)"
            },
            {
                "id": "stock_003",
                "keywords": ["gpu", "hardware", "motherboard", "pc", "benchmark"],
                "title": "Cinematic macro b-roll of glowing gaming graphics card",
                "duration": 5.8,
                "preview_url": "https://images.pexels.com/photos/2582937/pexels-photo-2582937.jpeg",
                "source": "Pixabay"
            },
            {
                "id": "stock_004",
                "keywords": ["analytics", "chart", "growth", "dashboard", "youtube"],
                "title": "Digital analytics graph showing exponential upward curve",
                "duration": 5.0,
                "preview_url": "https://images.pexels.com/photos/186461/pexels-photo-186461.jpeg",
                "source": "Pexels (CC0)"
            }
        ]

        matches = []
        for item in stock_db:
            score = sum(1 for kw in item["keywords"] if kw in cleaned_query)
            if score > 0:
                matches.append((score, item))

        matches.sort(key=lambda x: x[0], reverse=True)
        if matches:
            return [m[1] for m in matches[:count]]

        # Fallback default asset
        return [stock_db[0]]
