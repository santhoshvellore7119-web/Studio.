import json
import re
import httpx
from typing import List, Dict, Any, Optional
from studio.config import settings
from studio.idea_engine.outlier_scorer import OutlierScorer


class IdeaGenerator:
    """Generates data-backed YouTube ideas across ANY arbitrary topic, genre, or wild thought,

    and ranks them via the ML Outlier Scorer.
    """

    def __init__(self, outlier_scorer: Optional[OutlierScorer] = None):
        self.scorer = outlier_scorer or OutlierScorer()

    @staticmethod
    def detect_topic_domain(text: str) -> str:
        """Detects the broad subject domain of any freely typed topic or thought."""
        t = text.lower()
        if any(w in t for w in ["diet", "food", "cook", "recipe", "workout", "gym", "muscle", "fat", "sleep", "health", "fasting", "nutrition", "running", "fitness", "body"]):
            return "health_fitness"
        if any(w in t for w in ["money", "invest", "stock", "crypto", "business", "side hustle", "passive", "wealth", "tax", "real estate", "earn", "income", "salary", "rich", "job"]):
            return "finance_business"
        if any(w in t for w in ["history", "ancient", "mystery", "empire", "war", "pyramid", "chola", "conspiracy", "archaeology", "secret", "island", "planet", "temple", "civilization"]):
            return "history_mystery"
        if any(w in t for w in ["physics", "space", "quantum", "astronomy", "rocket", "energy", "chemistry", "biology", "atom", "universe", "science", "star", "black hole"]):
            return "science_space"
        if any(w in t for w in ["movie", "film", "game", "gaming", "anime", "series", "actor", "cinema", "director", "lore", "character", "soundtrack"]):
            return "cinema_gaming"
        if any(w in t for w in ["habit", "brain", "focus", "psychology", "mindset", "procrastination", "motivation", "discipline", "anxiety", "dopamine", "meditation"]):
            return "psychology_growth"
        if any(w in t for w in ["build", "diy", "car", "restore", "craft", "woodworking", "mechanic", "drawing", "art", "music", "repair"]):
            return "diy_auto_crafts"
        if any(w in t for w in ["travel", "survive", "country", "challenge", "cheap", "expensive", "lifestyle", "living", "flight", "nomad"]):
            return "travel_lifestyle"
        if any(w in t for w in ["tech", "phone", "pc", "laptop", "camera", "software", "ai", "coding", "code", "app", "gpu", "apple", "gadget", "keyboard"]):
            return "tech_gadgets"
        return "general_curiosity"

    def generate_ideas(
        self,
        topic: str,
        niche: str = "General",
        language: str = "en",
        audience: str = "Curious Viewers",
        channel_stage: str = "Growing (<50k subs)",
        count: int = 6,
        angle_preference: str = "all"
    ) -> List[Dict[str, Any]]:
        """Generate diverse idea candidates across any domain and score them via Outlier ML."""
        clean_topic = topic.strip() or "Interesting Discoveries"
        
        # 1. First try LLM with a fast timeout if available
        raw_ideas = self._query_llm_fast(clean_topic, niche, language, audience, count)
        
        # 2. If LLM unavailable or slow, generate rich universal algorithmic ideas
        if not raw_ideas or len(raw_ideas) < count:
            heuristic_ideas = self._synthesize_universal_ideas(clean_topic, niche, language, audience, count, angle_preference)
            raw_ideas = (raw_ideas or []) + heuristic_ideas

        scored_ideas = []
        seen_titles = set()
        for item in raw_ideas:
            title = item.get("title", "").strip()
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)

            alpha = self.scorer.score_idea(title)
            scored_ideas.append({
                "title": title,
                "hook_premise": item.get("hook_premise", "High-curiosity hook that introduces tension in the first 5 seconds."),
                "angle": item.get("angle", "Data-Backed Deep Dive"),
                "format": item.get("format", "Talking Head + Visual Proof"),
                "target_rpm": item.get("target_rpm", "$12 - $28 RPM"),
                "alpha_score": alpha,
                "language": language,
                "niche": niche
            })

        # Rank by highest Alpha Score
        scored_ideas.sort(key=lambda x: x["alpha_score"], reverse=True)
        return scored_ideas[:count]

    def _query_llm_fast(
        self,
        topic: str,
        niche: str,
        language: str,
        audience: str,
        count: int
    ) -> Optional[List[Dict[str, Any]]]:
        """Attempt a fast call to local Ollama if responsive within 4.0s."""
        prompt = (
            f"You are a master YouTube viral strategist. The user is brainstorming about: '{topic}' (Niche: {niche}). "
            f"Generate {count} completely distinct, curiosity-driven YouTube video ideas in language '{language}'. "
            "Output strictly a JSON array of objects with keys: 'title', 'hook_premise', 'angle', 'format'."
        )
        try:
            with httpx.Client(timeout=4.0) as client:
                resp = client.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json={
                        "model": settings.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json"
                    }
                )
                if resp.status_code == 200:
                    text = resp.json().get("response", "")
                    parsed = self._extract_json(text)
                    if parsed and isinstance(parsed, list):
                        return parsed
        except Exception:
            pass
        return None

    def _synthesize_universal_ideas(
        self,
        topic: str,
        niche: str,
        language: str,
        audience: str,
        count: int,
        angle_pref: str = "all"
    ) -> List[Dict[str, Any]]:
        """Synthesizes rich, domain-accurate, viral YouTube concepts for ANY subject matter."""
        domain = self.detect_topic_domain(f"{topic} {niche}")
        is_tamil = language.lower() in ["ta", "tamil"]
        is_hindi = language.lower() in ["hi", "hindi"]

        # Clean topic string for natural grammar
        # If user typed a question like "Why do we sleep?", format appropriately
        clean_name = re.sub(r"^(why|how|can|is|what|are)\s+", "", topic, flags=re.IGNORECASE).rstrip("?.!")
        clean_name = clean_name.strip() or topic.strip()

        ideas: List[Dict[str, Any]] = []

        if is_tamil:
            ideas.extend(self._get_tamil_ideas(clean_name, topic, domain))
        elif is_hindi:
            ideas.extend(self._get_hindi_ideas(clean_name, topic, domain))
        else:
            ideas.extend(self._get_english_ideas(clean_name, topic, domain))

        return ideas

    def _get_english_ideas(self, clean_name: str, raw_topic: str, domain: str) -> List[Dict[str, Any]]:
        """Rich English templates customized by domain archetype."""
        if domain == "health_fitness":
            return [
                {
                    "title": f"I Tested {clean_name} Every Day for 30 Days (Doctor Explains Results)",
                    "hook_premise": "Show biometric before/after lab work in the first 5 seconds to hook health viewers.",
                    "angle": "30-Day Brutal Self-Experiment",
                    "format": "Talking Head + Bloodwork / Health Tracker Data",
                    "target_rpm": "$14 - $28 RPM (Supplements & Fitness Gear)"
                },
                {
                    "title": f"The Dark Truth About {clean_name} Nobody is Warning You About",
                    "hook_premise": "Exposes hidden metabolic side effects or marketing lies mainstream influencers push.",
                    "angle": "Contrarian Mythbuster / Warning",
                    "format": "Visual Essay + Research Paper Callouts",
                    "target_rpm": "$12 - $24 RPM"
                },
                {
                    "title": f"Stop Doing {clean_name} Like This: 3 Mistakes Ruining Your Progress",
                    "hook_premise": "Calls out the exact technique flaw 90% of people make, then demonstrates the fix.",
                    "angle": "Actionable Mistake Correction",
                    "format": "Gym / Kitchen Demo + Split Screen Good vs Bad",
                    "target_rpm": "$15 - $30 RPM"
                },
                {
                    "title": f"{clean_name} vs The Competition: What Actually Prolongs Your Life?",
                    "hook_premise": "Comparing popular longevity trends backed by peer-reviewed clinical studies.",
                    "angle": "Head-to-Head Science Showdown",
                    "format": "Graphic Tier List + Clinical Study Breakdowns",
                    "target_rpm": "$18 - $35 RPM"
                },
                {
                    "title": f"How to Actually Master {clean_name} (Without Obsessing Over Perfection)",
                    "hook_premise": "A sustainable, 5-step blueprint that fits into a busy modern lifestyle.",
                    "angle": "Beginner-to-Pro Fast Track",
                    "format": "Talking Head + Actionable Habit Timelines",
                    "target_rpm": "$12 - $22 RPM"
                }
            ]
        elif domain == "finance_business":
            return [
                {
                    "title": f"The Brutally Honest Truth About {clean_name} in 2026 (From $0 to $10k/Mo)",
                    "hook_premise": "Open with actual verified income dashboards and tax receipts within 10 seconds.",
                    "angle": "Transparent Financial Case Study",
                    "format": "Screen Capture + Spreadsheet Breakdown",
                    "target_rpm": "$22 - $48 RPM (Fintech, Brokerages & SaaS)"
                },
                {
                    "title": f"Why 95% of Beginners Lose Money in {clean_name} (Avoid These 3 Traps)",
                    "hook_premise": "Reveals the predatory marketing schemes and hidden fees designed to trap newcomers.",
                    "angle": "Contrarian Caution / Financial Protection",
                    "format": "High-Energy Whiteboard + Step-by-Step Defense",
                    "target_rpm": "$25 - $50 RPM"
                },
                {
                    "title": f"I Invested in {clean_name} for 1 Year: Here Are the Real Numbers",
                    "hook_premise": "Comparing real portfolio return against index baselines with zero hype.",
                    "angle": "1-Year Long-Term Audit",
                    "format": "Portfolio Walkthrough + Chart Animations",
                    "target_rpm": "$20 - $42 RPM"
                },
                {
                    "title": f"The {clean_name} Masterclass: 5 Rules the Rich Follow Secretly",
                    "hook_premise": "Breaks down institutional money movement and legal tax frameworks.",
                    "angle": "Insider Wealth Strategy",
                    "format": "Cinematic Visual Essay + Kinetic Text",
                    "target_rpm": "$28 - $55 RPM"
                }
            ]
        elif domain == "history_mystery":
            return [
                {
                    "title": f"The Mind-Bending Secret Behind {clean_name} Historians Kept Hidden",
                    "hook_premise": "Opens with an unsealed ancient archive or artifact that shatters the mainstream narrative.",
                    "angle": "Investigative Mystery / Untold Truth",
                    "format": "Cinematic Documentary + 3D Map Animations",
                    "target_rpm": "$10 - $22 RPM (Streaming & VPNs)"
                },
                {
                    "title": f"How {clean_name} Secretly Built an Empire Science Still Can't Explain",
                    "hook_premise": "Explores the lost engineering marvels and logistical feats of antiquity.",
                    "angle": "Ancient Engineering Teardown",
                    "format": "Photorealistic B-Roll + Archival Footage",
                    "target_rpm": "$9 - $20 RPM"
                },
                {
                    "title": f"The Rise and Tragic Fall of {clean_name} (The Full Story)",
                    "hook_premise": "Draws you into the psychological duel between rulers and unexpected betrayals.",
                    "angle": "Narrative Historical Drama",
                    "format": "Atmospheric Storytelling + Dynamic Soundtrack",
                    "target_rpm": "$8 - $18 RPM"
                },
                {
                    "title": f"What if {clean_name} Never Happened? The Alternate Timeline Explained",
                    "hook_premise": "Speculative geopolitical breakdown of how our modern world would look today.",
                    "angle": "Fascinating Alternate History",
                    "format": "Timeline Flowcharts + Kinetic Maps",
                    "target_rpm": "$9 - $19 RPM"
                }
            ]
        elif domain == "science_space":
            return [
                {
                    "title": f"The Terrifying Reality of {clean_name} That Breaks Modern Physics",
                    "hook_premise": "Shows an anomalous astronomical observation or paradox that scientists can't resolve.",
                    "angle": "Mind-Bending Science Paradox",
                    "format": "Space Telescope 4K Imagery + Particle Simulations",
                    "target_rpm": "$12 - $25 RPM"
                },
                {
                    "title": f"What Actually Happens if You Enter {clean_name}? (Minute by Minute)",
                    "hook_premise": "A visceral, scientifically accurate simulation of what a human observer experiences.",
                    "angle": "Hypothetical Real-Time Simulation",
                    "format": "Procedural 3D Simulation + Atmospheric Narration",
                    "target_rpm": "$11 - $24 RPM"
                },
                {
                    "title": f"How {clean_name} is About to Change Everything in 2026",
                    "hook_premise": "Unveils the latest laboratory breakthrough ready to hit commercial production.",
                    "angle": "Frontier Innovation Breakdown",
                    "format": "Lab Footage + Patent Diagrams",
                    "target_rpm": "$15 - $32 RPM"
                }
            ]
        elif domain == "psychology_growth":
            return [
                {
                    "title": f"The Neuroscience of {clean_name}: Why Your Brain is Trapped (And How to Escape)",
                    "hook_premise": "Explains the dopamine feedback loop in your brain with a clear magnetic visual.",
                    "angle": "Scientific Self-Mastery",
                    "format": "Brain Anatomy Graphics + Step-by-Step Protocol",
                    "target_rpm": "$14 - $30 RPM (Productivity Apps & Mental Wellness)"
                },
                {
                    "title": f"How to Rewire Your Habits Around {clean_name} in Exactly 7 Days",
                    "hook_premise": "A frictionless, zero-willpower protocol backed by behavioral psychology.",
                    "angle": "Actionable 7-Day Protocol",
                    "format": "Talking Head + Practical Daily Checklists",
                    "target_rpm": "$12 - $26 RPM"
                },
                {
                    "title": f"I Quit Normal Routines for {clean_name} (Here's What Happened to My Life)",
                    "hook_premise": "Personal raw confession of productivity highs and emotional hurdles.",
                    "angle": "Vulnerable Transformation Story",
                    "format": "Day-in-the-Life Vlog + Metric Tracking",
                    "target_rpm": "$10 - $22 RPM"
                }
            ]
        elif domain == "cinema_gaming":
            return [
                {
                    "title": f"The Genius Hidden Detail in {clean_name} You Completely Missed",
                    "hook_premise": "Freeze-frame a single pivotal scene that changes the entire meaning of the plot.",
                    "angle": "Obsessive Analysis / Easter Egg",
                    "format": "Scene Breakdowns + Director Commentary Quotes",
                    "target_rpm": "$8 - $18 RPM (Gaming Hardware & Streaming)"
                },
                {
                    "title": f"Why {clean_name} Was Banned (Or Almost Canceled) Before Release",
                    "hook_premise": "Uncovers the chaotic behind-the-scenes legal battle and director walkouts.",
                    "angle": "Behind-the-Scenes Production Disaster",
                    "format": "Archival Interviews + Concept Art",
                    "target_rpm": "$9 - $20 RPM"
                },
                {
                    "title": f"The Tragic Downfall of {clean_name}: How Greed Ruined a Masterpiece",
                    "hook_premise": "Contrasting beloved early releases with corporate monetization failures.",
                    "angle": "Industry Retrospective / Video Essay",
                    "format": "Cinematic Retrospective + Fan Community Quotes",
                    "target_rpm": "$10 - $21 RPM"
                }
            ]
        elif domain == "diy_auto_crafts":
            return [
                {
                    "title": f"I Restored This Ruined {clean_name} from Scratch (48-Hour Time-Lapse)",
                    "hook_premise": "Show the oxidized, broken original side-by-side with the flawless mirror finish.",
                    "angle": "Satisfying Full Restoration Time-Lapse",
                    "format": "Crisp ASMR Shop Audio + Close-Up Tool Work",
                    "target_rpm": "$12 - $25 RPM (Tool Brands & Hardware)"
                },
                {
                    "title": f"Building {clean_name} for Under $200 (Better Than the $2,000 Version?)",
                    "hook_premise": "Buying budget raw materials and using smart jig designs to beat luxury brands.",
                    "angle": "Budget Craft Showdown",
                    "format": "Workshop Build + Material Cost Breakdown",
                    "target_rpm": "$14 - $28 RPM"
                },
                {
                    "title": f"5 Beginner Mistakes in {clean_name} That Completely Ruin Your Project",
                    "hook_premise": "Prevent dangerous or costly blunders before turning on the power tools.",
                    "angle": "Practical Workshop Advisory",
                    "format": "Do's vs Don'ts Demonstration",
                    "target_rpm": "$11 - $22 RPM"
                }
            ]
        elif domain == "travel_lifestyle":
            return [
                {
                    "title": f"Can You Actually Survive on $10 a Day in {clean_name}? (Extreme Challenge)",
                    "hook_premise": "Starting the day with zero reservations and only cash in an unfamiliar city.",
                    "angle": "High-Stakes Budget Challenge",
                    "format": "GoPro Street Exploration + On-Screen Expense Counter",
                    "target_rpm": "$9 - $20 RPM (Travel Cards & Flight Engines)"
                },
                {
                    "title": f"The Dangerous Truth About Living in {clean_name} (What Travel Vlogs Hide)",
                    "hook_premise": "Interviews with real locals about crime, cost-of-living spikes, and culture shocks.",
                    "angle": "Unfiltered Reality Check",
                    "format": "Street Interviews + Raw Walking Footage",
                    "target_rpm": "$10 - $22 RPM"
                }
            ]
        elif domain == "tech_gadgets":
            return [
                {
                    "title": f"I Tested {clean_name} for 30 Days (Don't Buy Until You See This Reality Test)",
                    "hook_premise": "Expose the real battery drain and software bugs other sponsored reviews skipped.",
                    "angle": "Brutally Honest Long-Term Review",
                    "format": "Talking Head + Macro Benchmark Footage",
                    "target_rpm": "$18 - $38 RPM (Consumer Electronics & E-Commerce)"
                },
                {
                    "title": f"Why 90% of People are Buying the Wrong {clean_name} in 2026",
                    "hook_premise": "Reveals the specs that actually matter vs marketing fluff manufacturers use to overcharge.",
                    "angle": "Buyer Defense / Money Saver",
                    "format": "Spec Comparison + Price-to-Performance Chart",
                    "target_rpm": "$20 - $40 RPM"
                },
                {
                    "title": f"{clean_name} vs Budget Alternatives: Is Premium Actually Worth It?",
                    "hook_premise": "Blind testing the $1,500 flagship against a $300 alternative with real people.",
                    "angle": "Blindfold Showdown",
                    "format": "Real-World Blind Test + Speed Benchmarks",
                    "target_rpm": "$16 - $34 RPM"
                }
            ]
        else:
            return [
                {
                    "title": f"The Surprising Science of {clean_name} That Nobody Explains",
                    "hook_premise": "Take an everyday object or concept and reveal the hidden complexity underneath.",
                    "angle": "Curiosity Deep Dive",
                    "format": "Talking Head + Visual Analogies",
                    "target_rpm": "$10 - $22 RPM"
                },
                {
                    "title": f"Why Does {clean_name} Actually Exist? (The Untold Story)",
                    "hook_premise": "Trace the accidental discovery or historical coincidence that created it.",
                    "angle": "Fascinating Origin Story",
                    "format": "Documentary Essay + Archival Cuts",
                    "target_rpm": "$9 - $20 RPM"
                },
                {
                    "title": f"I Tried Doing {clean_name} for 7 Days (Here is What Happened)",
                    "hook_premise": "Document the daily struggle and unexpected breakthrough of this challenge.",
                    "angle": "Personal 7-Day Challenge",
                    "format": "Vlog Montage + Lessons Learned",
                    "target_rpm": "$11 - $24 RPM"
                },
                {
                    "title": f"3 Shocking Myths About {clean_name} You Still Believe in 2026",
                    "hook_premise": "Debunk three universally accepted 'facts' with direct counter-evidence.",
                    "angle": "Bust-A-Myth Contrarian",
                    "format": "Rapid-Fire Myth vs Fact Breakdowns",
                    "target_rpm": "$10 - $22 RPM"
                }
            ]

    def _get_tamil_ideas(self, clean_name: str, raw_topic: str, domain: str) -> List[Dict[str, Any]]:
        """Authentic, high-CTR Tamil concepts crafted for vernacular audiences."""
        return [
            {
                "title": f"{clean_name} பற்றி மறைக்கப்பட்ட உண்மை! 2026 Reality Test (Don't Miss)",
                "hook_premise": "பொதுவெளியில் யாரும் சொல்லாத உண்மை நிலவரத்தை முதல் 10 வினாடிகளில் ஆதாரத்துடன் விளக்குதல்.",
                "angle": "உண்மை நிலை அலசல் (Brutally Honest)",
                "format": "Talking Head + Live Demonstration",
                "target_rpm": "₹800 - ₹2,200 RPM"
            },
            {
                "title": f"30 நாட்கள் தொடர்ந்து {clean_name} சோதனை செய்தேன்! (Real Results)",
                "hook_premise": "ஒரு மாதம் முழுமையாக பரிசோதித்த உண்மையான அனுபவமும் முடிவுகளும்.",
                "angle": "30 நாள் நேரடி சோதனை",
                "format": "Day-by-Day Vlog + Before/After Proof",
                "target_rpm": "₹700 - ₹1,800 RPM"
            },
            {
                "title": f"{clean_name} செய்யும் முன் இதை கட்டாயம் பாருங்க! 3 பெரிய தவறுகள்",
                "hook_premise": "ஆரம்பநிலையாளர்கள் செய்யும் பண விரயமான தவறுகளை உடனடியாக தடுக்கும் வழிகாட்டி.",
                "angle": "தவறுகளை சரிசெய்யும் வழிகாட்டி",
                "format": "Step-by-step Tutorial with Warning Callouts",
                "target_rpm": "₹900 - ₹2,400 RPM"
            },
            {
                "title": f"{clean_name} vs மலிவான மாற்று: எது சிறந்தது? நேர்மையான ஒப்பீடு",
                "hook_premise": "அதிக விலை கொடுப்பது அவசியமா அல்லது குறைந்த விலையே போதுமா என்ற தெளிவான ஒப்பீடு.",
                "angle": "நேர்மையான ஒப்பீடு (Head-to-Head)",
                "format": "Split Screen Comparison + Buying Verdict",
                "target_rpm": "₹1,000 - ₹2,800 RPM"
            },
            {
                "title": f"{clean_name} பற்றி யாருமே சொல்லாத ரகசிய வரலாறு! (Untold Story)",
                "hook_premise": "ஆச்சரியமூட்டும் பின்னணி மற்றும் உலகை மாற்றிய முக்கிய திருப்பங்கள்.",
                "angle": "மர்ம ஆவணப்படம் (Documentary Essay)",
                "format": "Cinematic Visuals + Deep Narration",
                "target_rpm": "₹600 - ₹1,600 RPM"
            }
        ]

    def _get_hindi_ideas(self, clean_name: str, raw_topic: str, domain: str) -> List[Dict[str, Any]]:
        """Authentic, high-CTR Hindi concepts crafted for Hindi audiences."""
        return [
            {
                "title": f"{clean_name} का असली सच क्या है? 2026 Reality Test (Reality Exposed)",
                "hook_premise": "पहली 10 सेकंड में चौंकाने वाले सबूत और आंकड़ों के साथ शुरुआत।",
                "angle": "कड़वा सच / Reality Test",
                "format": "Talking Head + Screen Proof",
                "target_rpm": "₹700 - ₹2,000 RPM"
            },
            {
                "title": f"मैंने 30 दिनों तक {clean_name} ट्राई किया - परिणाम देखकर हैरान रह जाओगे!",
                "hook_premise": "पूरे महीने का व्यक्तिगत अनुभव और अंतिम फैसला बिना किसी स्पॉन्सरशिप के।",
                "angle": "30-दिन का असली एक्सपेरिमेंट",
                "format": "Vlog Montage + Data Tracking",
                "target_rpm": "₹650 - ₹1,800 RPM"
            },
            {
                "title": f"{clean_name} में ये 3 गलतियां भूलकर भी मत करना! (Avoid These Mistakes)",
                "hook_premise": "90% शुरुआती लोग जो गलती करते हैं उसका सीधा समाधान।",
                "angle": "गलतियां सुधारने वाला गाइड",
                "format": "Direct Action Plan + Visual Warnings",
                "target_rpm": "₹800 - ₹2,200 RPM"
            },
            {
                "title": f"{clean_name} का अनकहा इतिहास जो आपसे छुपाया गया!",
                "hook_premise": "इतिहास का एक ऐसा पन्ना जो आपकी सोच बदल देगा।",
                "angle": "रहस्यमयी डाक्यूमेंट्री",
                "format": "Cinematic Storytelling + Map Animations",
                "target_rpm": "₹600 - ₹1,500 RPM"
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
