import json
import re
import httpx
from typing import List, Dict, Any, Optional
from studio.config import settings
from studio.idea_engine.outlier_scorer import OutlierScorer


class IdeaGenerator:
    """Generates data-backed YouTube ideas and ranks them via the ML Outlier Scorer."""

    def __init__(self, outlier_scorer: Optional[OutlierScorer] = None):
        self.scorer = outlier_scorer or OutlierScorer()

    def generate_ideas(
        self,
        topic: str,
        niche: str = "Technology",
        language: str = "en",
        audience: str = "Creators & Developers",
        channel_stage: str = "Growing (<50k subs)",
        count: int = 5
    ) -> List[Dict[str, Any]]:
        """Generate idea candidates and score them via Outlier ML."""
        raw_ideas = self._query_llm(topic, niche, language, audience, channel_stage, count)
        
        scored_ideas = []
        for item in raw_ideas:
            title = item.get("title", "")
            alpha = self.scorer.score_idea(title)
            scored_ideas.append({
                "title": title,
                "hook_premise": item.get("hook_premise", ""),
                "angle": item.get("angle", "Data-backed experiment"),
                "format": item.get("format", "Talking Head + Screen Capture"),
                "alpha_score": alpha,
                "language": language,
                "niche": niche
            })

        # Rank by highest Alpha Score
        scored_ideas.sort(key=lambda x: x["alpha_score"], reverse=True)
        return scored_ideas[:count]

    def _query_llm(
        self,
        topic: str,
        niche: str,
        language: str,
        audience: str,
        stage: str,
        count: int
    ) -> List[Dict[str, Any]]:
        """Call local Ollama or fallback to structured generation templates."""
        system_prompt = (
            f"You are a top 0.1% YouTube viral strategist. Generate {count} high-performing, "
            f"curiosity-driven YouTube video ideas in the language '{language}'. "
            f"Niche: {niche}. Core Topic: {topic}. Target Audience: {audience}. "
            "Output strictly a JSON array of objects with keys: 'title', 'hook_premise', 'angle', 'format'."
        )

        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json={
                        "model": settings.ollama_model,
                        "prompt": system_prompt,
                        "stream": False,
                        "format": "json"
                    }
                )
                if resp.status_code == 200:
                    text = resp.json().get("response", "")
                    parsed = self._extract_json(text)
                    if parsed and isinstance(parsed, list):
                        return parsed[:count]
        except Exception:
            pass

        # Fallback high-conversion templates with language awareness
        if language == "ta":
            return [
                {
                    "title": f"₹0 செலவில் {topic}: 2026-ல் இதை யாரும் சொல்லமாட்டாங்க!",
                    "hook_premise": "இன்றைய தேதியில் அதிக கட்டணம் செலுத்தி வாங்கும் டூல்களை விட இது எப்படி சிறந்தது என்ற நேரடி ஒப்பீடு.",
                    "angle": "Reality Test / Money Saving",
                    "format": "Talking Head + Demo"
                },
                {
                    "title": f"{topic} பயன்படுத்தும் முன் இதை கட்டாயம் பாருங்க! (Don't Make This Mistake)",
                    "hook_premise": "ஆரம்பநிலையாளர்கள் செய்யும் 3 பெரிய தவறுகளும், அதனால் ஏற்படும் நேர விரயமும்.",
                    "angle": "Caution / High Retention",
                    "format": "Tutorial with Screen Recording"
                },
                {
                    "title": f"30 நாட்கள் {topic} சோதனை செய்தேன் - Real Results!",
                    "hook_premise": "ஒரு மாதம் முழுமையாக பரிசோதித்த உண்மை அனுபவமும் இறுதி முடிவும்.",
                    "angle": "30-Day Case Study",
                    "format": "Documentary Style"
                },
                {
                    "title": f"{topic} vs Free Alternatives: எது சிறந்தது? (Hands-on Test)",
                    "hook_premise": "விலை உயர்ந்த மென்பொருளுக்கு நிகரான இலவச மென்பொருள் ஒப்பீடு.",
                    "angle": "Head-to-head comparison",
                    "format": "Split Screen Benchmark"
                }
            ]

        return [
            {
                "title": f"I Tested {topic} for 30 Days (Don't Buy Until You See This)",
                "hook_premise": "Shows the exact hidden flaws and unexpected strengths most reviewers skipped.",
                "angle": "30-Day Brutally Honest Test",
                "format": "Talking Head + Split Screen Demo"
            },
            {
                "title": f"Why 95% of Creators Fail at {topic} in 2026",
                "hook_premise": "The structural shift in the algorithm that made old playbooks obsolete.",
                "angle": "Contrarian / Industry Shift",
                "format": "Visual Essay + Motion Graphics"
            },
            {
                "title": f"How to Master {topic} in 15 Minutes (Step-by-Step Blueprint)",
                "hook_premise": "Bypasses 40 hours of beginner confusion with a 5-step rapid framework.",
                "angle": "Actionable Fast-Track Tutorial",
                "format": "Screen Capture + Highlight Overlays"
            },
            {
                "title": f"Stop Doing {topic} Like This: 3 Mistakes Killing Your Growth",
                "hook_premise": "Exposes the most common bad habit and gives the immediate drop-in replacement.",
                "angle": "Mistake Correction / Urgency",
                "format": "Fast-paced Talking Head"
            }
        ]

    def _extract_json(self, text: str) -> Optional[List[Dict[str, Any]]]:
        try:
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return json.loads(text)
        except Exception:
            return None
