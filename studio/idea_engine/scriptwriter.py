import re
import json
import httpx
from typing import List, Dict, Any, Optional
from studio.config import settings
from studio.database.vector_store import LocalVectorStore
from studio.personalization.persona_engine import PersonaEngine
from studio.personalization.style_transfer import StyleTransferInjector


class RetentionScriptwriter:
    """Algorithmic YouTube scriptwriter with 3-act retention engineering and visual/audio cues."""

    def __init__(self, vector_store: Optional[LocalVectorStore] = None):
        self.vector_store = vector_store or LocalVectorStore()
        self.persona_engine = PersonaEngine()
        self.style_injector = StyleTransferInjector()

    def generate_script(
        self,
        title: str,
        niche: str = "Technology",
        language: str = "en",
        video_type: str = "Long-form (6-10 min)",
        target_audience: str = "Creators & Enthusiasts",
        db_session=None,
        user_id: str = "default_creator"
    ) -> Dict[str, Any]:
        """Generate full retention-engineered script personalized 'to a T' for the specified creator."""
        
        # 1. Fetch winning exemplars from vector store if DB session provided
        exemplars = []
        personalized_context = ""
        profile = None

        if db_session:
            try:
                profile = self.persona_engine.get_or_create_profile(db_session, user_id)
                personalized_context = self.style_injector.build_personalized_prompt_context(profile)
                matches = self.vector_store.search_similar(db_session, title, category="hook", language=language, top_k=2)
                exemplars = [m["text"] for m in matches]
            except Exception:
                pass

        # 2. Build retention prompt
        exemplar_context = ""
        if exemplars:
            exemplar_context = f"\nStudy these proven high-retention hooks as style examples:\n" + "\n".join(f"- {e}" for e in exemplars)

        is_shorts = "short" in video_type.lower()
        is_ultra_long = any(k in video_type.lower() for k in ["ultra", "masterclass", "deep-dive", "30", "60", "120"])
        
        if is_shorts:
            duration_desc = "60-second viral Short"
        elif is_ultra_long:
            duration_desc = "45-90 minute comprehensive masterclass and deep-dive course"
        else:
            duration_desc = "7-minute retention-engineered long-form video"

        prompt = (
            f"You are a master YouTube scriptwriter who has generated over 100M views.\n"
            f"{personalized_context}\n"
            f"Write a complete, word-for-word spoken script for: '{title}'.\n"
            f"Language: {language} (use natural conversational spoken tone matching the creator's dialect).\n"
            f"Duration: {duration_desc}. Niche: {niche}. Audience: {target_audience}.\n"
            f"{exemplar_context}\n\n"
            "MANDATORY FORMAT RULES:\n"
            "1. Hook (First 15 seconds): Immediate curiosity gap matching creator's target hook length. Do not say 'Welcome back' or 'In this video'.\n"
            "2. Provide 3 Alternative Hooks (Curiosity, Negative Bias, Direct Proof).\n"
            "3. Pattern Interrupts every 45-60 seconds to reset audience drop-off.\n"
            "4. Multi-chapter structure for long-form: Include chapter titles like [CHAPTER: Title] throughout.\n"
            "5. Tag visual overlays with [B-ROLL: description, search_tags, pace].\n"
            "6. Tag screen titles with [ON-SCREEN TEXT: headline].\n"
            "7. Tag audio accents with [SFX: whoosh | pop | subtle riser].\n"
            "8. High-conversion CTA: Seamless transition into end-screen or subscribe trigger.\n\n"
            "Generate the script now."
        )

        raw_script, is_simulated, engine_name = self._query_llm(prompt, language, title, is_shorts)
        
        # 3. Parse components
        parsed = self._parse_script_components(
            raw_script, title, language, is_shorts, is_ultra_long=is_ultra_long,
            is_simulated=is_simulated, engine_name=engine_name
        )
        return parsed

    def _query_llm(self, prompt: str, language: str, title: str, is_shorts: bool) -> tuple[str, bool, str]:
        """Call Ollama model or return handcrafted retention blueprint."""
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json={
                        "model": settings.ollama_model,
                        "prompt": prompt,
                        "stream": False
                    }
                )
                if res.status_code == 200:
                    text = res.json().get("response", "").strip()
                    if len(text) > 200:
                        return text, False, "ollama"
        except Exception:
            pass

        return self._generate_template_script(title, language, is_shorts), True, "template_fallback"

    def _generate_template_script(self, title: str, language: str, is_shorts: bool) -> str:
        """Language-aware structured template."""
        if language == "ta":
            if is_shorts:
                return (
                    f"### HOOK (0:00 - 0:08)\n"
                    f"[SFX: whoosh]\n"
                    f"[ON-SCREEN TEXT: ⚠️ உண்மை தெரியுமா?]\n"
                    f"நம்மில் 90% பேர் செய்யுற மிகப்பெரிய தப்பு இதுதான்! நீங்களும் இதைப் பண்ணிட்டு இருக்கீங்களா?\n"
                    f"[B-ROLL: person looking shocked at laptop, fast-paced]\n\n"
                    f"### HOOK ALTERNATIVES:\n"
                    f"1. [Curiosity]: ₹15,000 செலவு பண்ண தேவையில்லை, இந்த ஒரு ரகசியம் தெரிஞ்சா!\n"
                    f"2. [Negative Bias]: இதை மாத்தலைனா உங்க நேரம் முழுசா வீணாகும்!\n"
                    f"3. [Direct Proof]: 30 நாள் டெஸ்ட் பண்ணேன், ரிசல்ட் என்ன தெரியுமா?\n\n"
                    f"### CORE CONTENT (0:08 - 0:45)\n"
                    f"[SFX: subtle riser]\n"
                    f"முதல் விஷயம்: பழைய வழிமுறைகளை உடனே நிறுத்துங்க. {title} பத்தி தெரிஞ்சுக்க வேண்டிய 2 முக்கியமான பாயிண்ட்ஸ்...\n"
                    f"[B-ROLL: side-by-side comparison screen, slow pan]\n"
                    f"ஒன்னு, நேரடி செயல்திறன். ரெண்டு, இலவசமாக கிடைக்கும் டூல்ஸ். இதை சரியா பயன்படுத்தினா ரிசல்ட் 10 மடங்கு வேகம்!\n"
                    f"[ON-SCREEN TEXT: 10X Faster Results]\n\n"
                    f"### CTA & LOOP (0:45 - 0:60)\n"
                    f"[SFX: pop]\n"
                    f"இதை உங்க சிஸ்டத்தில் உடனே ட்ரை பண்ணி பாருங்க. Full breakdown லிங்க் கீழே இருக்கு, Subscribe பண்ண மறந்துடாதீங்க!"
                )
            else:
                return (
                    f"### ACT 1: THE RETENTION HOOK (0:00 - 0:30)\n"
                    f"[SFX: whoosh]\n"
                    f"[ON-SCREEN TEXT: 🚨 Truth Behind {title}]\n"
                    f"இணையத்துல எல்லாரும் சொல்ற ஒரு விஷயம் முழுசா பொய்! {title} பத்தி பலரும் மறைக்கிற ஒரு ரகசியத்தை இன்னைக்கு நேர்மையா உடைக்க போறோம்.\n"
                    f"[B-ROLL: close-up typing, cinematic desk setup, medium-pace]\n"
                    f"அடுத்த 7 நிமிடத்துல, நீங்க பல மணி நேரம் வீணடிக்காம இருக்க போறீங்க.\n\n"
                    f"### HOOK ALTERNATIVES:\n"
                    f"1. [Curiosity]: இந்த ஒரு விஷயம் மட்டும் தெரிஞ்சிருந்தா நான் ₹30,000 மிச்சப்படுத்தியிருப்பேன்!\n"
                    f"2. [Negative Bias]: உங்கள் பழைய முறையை உடனே கைவிடுங்க - 2026-ல் இது வேலை செய்யாது!\n"
                    f"3. [Direct Proof]: நேரடி பெஞ்ச்மார்க் சோதனை முடிவுகள் இதோ!\n\n"
                    f"### ACT 2: ESCALATION & PROOF (0:30 - 5:00)\n"
                    f"[SFX: pop]\n"
                    f"[ON-SCREEN TEXT: Step 1: The Core Breakdown]\n"
                    f"முதலில் அடிப்படை அமைப்பை பார்ப்போம். பெரும்பாலானவங்க பண்ற முதல் தப்பு என்னன்னா...\n"
                    f"[B-ROLL: system settings screen recording, highlight box]\n"
                    f"இதை சரி பண்றதுக்கு இந்த 3 படிகளை சரியாக பின்பற்றினால் போதும்.\n"
                    f"[SFX: subtle riser]\n"
                    f"[ON-SCREEN TEXT: Step 2: Live Optimization]\n"
                    f"பாருங்க, செயல்திறன் எப்படி உடனே உயருதுன்னு!\n\n"
                    f"### ACT 3: RESOLUTION & HIGH-CONVERSION CTA (5:00 - 6:30)\n"
                    f"இறுதியாக, உங்களுக்கான முடிவு: நீங்கள் ஆரம்பநிலையாளராக இருந்தால் இந்த செட்டப் உங்களுக்கு சிறந்த பலனை தரும்.\n"
                    f"[B-ROLL: final finished dashboard export, smooth zoom]\n"
                    f"அடுத்த வீடியோவுல DaVinci Resolve-ல் இதை எப்படி எடிட் பண்றதுன்னு பார்க்கலாம். சேனலை Subscribe பண்ணிடுங்க!"
                )

        # English template
        if is_shorts:
            return (
                f"### HOOK (0:00 - 0:08)\n"
                f"[SFX: whoosh]\n"
                f"[ON-SCREEN TEXT: ⚠️ Don't Make This Mistake]\n"
                f"Stop doing this right now! 95% of people get {title} completely backwards.\n"
                f"[B-ROLL: frustrated person at desk, fast cut]\n\n"
                f"### HOOK ALTERNATIVES:\n"
                f"1. [Curiosity]: I wasted 40 hours until I discovered this hidden trick.\n"
                f"2. [Negative Bias]: Why your current setup is quietly failing.\n"
                f"3. [Direct Proof]: Here is the raw benchmark proof in 30 seconds.\n\n"
                f"### CORE CONTENT (0:08 - 0:45)\n"
                f"[SFX: subtle riser]\n"
                f"Here is what actually works in 2026. Instead of wasting money on paid tools, use this open pipeline.\n"
                f"[B-ROLL: screen recording of workflow running, smooth pan]\n"
                f"[ON-SCREEN TEXT: 3X Efficiency Boost]\n"
                f"Notice how the latency drops instantly.\n\n"
                f"### CTA & LOOP (0:45 - 0:60)\n"
                f"[SFX: pop]\n"
                f"Save this for your next project, and hit follow for more builder secrets!"
            )
        else:
            return (
                f"### ACT 1: THE RETENTION HOOK (0:00 - 0:30)\n"
                f"[SFX: whoosh]\n"
                f"[ON-SCREEN TEXT: The Reality of {title}]\n"
                f"Most tutorials on this topic are completely outdated. Over the past 30 days, I put {title} to the test against real-world benchmarks.\n"
                f"[B-ROLL: hands on mechanical keyboard, dark studio aesthetics, medium-pace]\n"
                f"What I uncovered surprised me—and if you're building this yourself, it'll save you at least 20 hours of frustration.\n\n"
                f"### HOOK ALTERNATIVES:\n"
                f"1. [Curiosity]: This one configuration saved my workflow when everything else failed.\n"
                f"2. [Negative Bias]: Stop using outdated advice: here is what actually works today.\n"
                f"3. [Direct Proof]: 5 live tests with zero marketing fluff.\n\n"
                f"### ACT 2: ESCALATION & VALUE RESET (0:30 - 5:30)\n"
                f"[SFX: pop]\n"
                f"[ON-SCREEN TEXT: Step 1: The Foundation]\n"
                f"Let's start with the root bottleneck. When we inspect the underlying pipeline...\n"
                f"[B-ROLL: terminal execution logs, clean UI code walkthrough]\n"
                f"[SFX: subtle riser]\n"
                f"[ON-SCREEN TEXT: Step 2: The Breakthrough]\n"
                f"By piping the data directly into our local model, look at how the latency collapses.\n\n"
                f"### ACT 3: RESOLUTION & SEAMLESS CTA (5:30 - 7:00)\n"
                f"So here is the final verdict: skip the expensive subscriptions and self-host this pipeline.\n"
                f"[B-ROLL: final rendered timeline, smooth zoom]\n"
                f"If you want the full code, check the repo link below. Hit subscribe, and I'll see you in the next breakdown."
            )

    def _parse_script_components(
        self,
        raw_text: str,
        title: str,
        language: str,
        is_shorts: bool,
        is_ultra_long: bool = False,
        is_simulated: bool = False,
        engine_name: str = "ollama"
    ) -> Dict[str, Any]:
        """Extract structured visual cues, SFX tags, hooks, and alternatives."""
        # Visual cues
        broll_pattern = r"\[B-ROLL:\s*([^\]]+)\]"
        broll_matches = re.findall(broll_pattern, raw_text, re.IGNORECASE)
        
        # SFX cues
        sfx_pattern = r"\[SFX:\s*([^\]]+)\]"
        sfx_matches = re.findall(sfx_pattern, raw_text, re.IGNORECASE)

        # Hook alternatives
        hook_alts = []
        alt_section = re.search(r"### HOOK ALTERNATIVES:(.*?)(###|$)", raw_text, re.DOTALL)
        if alt_section:
            lines = alt_section.group(1).strip().split("\n")
            for line in lines:
                cleaned = re.sub(r"^\d+\.\s*", "", line).strip()
                if cleaned:
                    hook_alts.append(cleaned)
        
        if not hook_alts:
            hook_alts = [
                f"Curiosity Hook: You won't believe what happens when you test {title}.",
                f"Contrarian Hook: Why everything you know about {title} is wrong.",
                f"Urgency Hook: Watch this before starting your next video."
            ]

        # Extract primary spoken hook (first ~200 characters of dialogue)
        dialogue_clean = re.sub(r"\[.*?\]", "", raw_text)
        dialogue_clean = re.sub(r"###.*?\n", "", dialogue_clean).strip()
        first_para = dialogue_clean.split("\n\n")[0] if "\n\n" in dialogue_clean else dialogue_clean[:200]

        video_type_str = "Shorts" if is_shorts else ("Ultra Long-Form" if is_ultra_long else "Long-form")
        est_duration = 55 if is_shorts else (2700 if is_ultra_long else 420)

        return {
            "title": title,
            "language": language,
            "video_type": video_type_str,
            "hook_text": first_para.strip(),
            "hook_alternatives": hook_alts,
            "full_script_content": raw_text,
            "visual_cues": broll_matches,
            "sfx_cues": sfx_matches,
            "word_count": len(raw_text.split()),
            "estimated_duration_sec": est_duration,
            "is_simulated": is_simulated,
            "engine": engine_name,
            "model": settings.ollama_model if not is_simulated else "template_fallback"
        }
