import re
import math
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class MonetizationProfile(BaseModel):
    niche: str
    base_rpm_usd: float
    cpm_tier: str  # High, Mid, Low
    commercial_intent_weight: float
    top_advertiser_categories: List[str]
    affiliate_potential: str


class AlgorithmTopicSuggestion(BaseModel):
    title: str
    niche: str
    interest: str
    language: str
    reach_velocity_score: int = Field(..., description="0-100 score predicting algorithmic distribution speed")
    monetization_score: int = Field(..., description="0-100 score predicting advertiser revenue & RPM")
    estimated_rpm_usd: float = Field(..., description="Estimated creator revenue per 1,000 views in USD")
    estimated_rpm_inr: float = Field(..., description="Estimated creator revenue per 1,000 views in INR")
    monetization_tier: str
    primary_traffic_source: str  # "Browse & Suggested" vs "YouTube Search & SEO"
    target_ctr_benchmark: str
    target_apv_benchmark: str  # Average Percentage Viewed
    hook_framework: str
    sponsorship_angles: List[str]
    affiliate_products: List[str]
    composite_rank_score: int


class YouTubeAlgorithmAnalyzer:
    """Analyzes the YouTube recommendation algorithm and monetization landscape

    to engineer video topics maximized for rapid reach (velocity) and high remuneration (RPM/CPM).
    """

    # Industry-calibrated YouTube RPM & CPM benchmarks by genre
    GENRE_BENCHMARKS: Dict[str, MonetizationProfile] = {
        "tech": MonetizationProfile(
            niche="Tech & AI Engineering",
            base_rpm_usd=16.50,
            cpm_tier="High ($15 - $35)",
            commercial_intent_weight=1.35,
            top_advertiser_categories=["Developer Tools", "Cloud Providers", "AI SaaS", "VPNs", "Hardware"],
            affiliate_potential="Very High (Software subscriptions, hardware gear, courses)"
        ),
        "coding": MonetizationProfile(
            niche="Coding, DevOps & Software",
            base_rpm_usd=18.00,
            cpm_tier="High ($15 - $35)",
            commercial_intent_weight=1.40,
            top_advertiser_categories=["Cloud Hosting", "IDEs", "Bootcamps", "API Platforms", "Laptops"],
            affiliate_potential="Very High (Hosting, domain registrars, dev tools)"
        ),
        "finance": MonetizationProfile(
            niche="Personal Finance & Investing",
            base_rpm_usd=24.00,
            cpm_tier="Ultra-High ($20 - $50)",
            commercial_intent_weight=1.50,
            top_advertiser_categories=["Brokerages", "Credit Cards", "Fintech Apps", "Invoicing Software"],
            affiliate_potential="Ultra-High (Financial signups, trading accounts, bank bonuses)"
        ),
        "gadgets": MonetizationProfile(
            niche="Consumer Electronics & Gadgets",
            base_rpm_usd=9.50,
            cpm_tier="Mid ($6 - $14)",
            commercial_intent_weight=1.20,
            top_advertiser_categories=["Smartphone OEMs", "Audio Brands", "Amazon Electronics", "Accessories"],
            affiliate_potential="High (Amazon Associates, retailer affiliate links)"
        ),
        "podcast": MonetizationProfile(
            niche="Conversational Podcasts & Interviews",
            base_rpm_usd=8.00,
            cpm_tier="Mid ($6 - $14)",
            commercial_intent_weight=1.05,
            top_advertiser_categories=["Beverages", "Mattresses", "Direct-to-Consumer Brands", "Audible"],
            affiliate_potential="Mid (Brand discount codes, sponsor reads)"
        ),
        "tamil_tech": MonetizationProfile(
            niche="Tamil Tech & Vernacular Creator",
            base_rpm_usd=7.50,
            cpm_tier="Mid ($5 - $12)",
            commercial_intent_weight=1.15,
            top_advertiser_categories=["Budget Smartphones", "Regional EdTech", "Laptops", "E-commerce Sales"],
            affiliate_potential="High (Amazon India, Flipkart, Flipkart Creator Studio)"
        ),
        "documentary": MonetizationProfile(
            niche="Cinematic Documentaries & Video Essays",
            base_rpm_usd=7.00,
            cpm_tier="Mid ($5 - $12)",
            commercial_intent_weight=0.95,
            top_advertiser_categories=["Streaming Services", "CuriosityStream", "Language Learning Apps"],
            affiliate_potential="Mid (Digital courses, book subscriptions)"
        ),
        "gaming": MonetizationProfile(
            niche="Gaming & Entertainment",
            base_rpm_usd=3.50,
            cpm_tier="Low-to-Mid ($2 - $6)",
            commercial_intent_weight=0.75,
            top_advertiser_categories=["Gaming Peripheral Brands", "Mobile Games", "Energy Drinks"],
            affiliate_potential="Low-to-Mid (Game key stores, hardware)"
        )
    }

    HIGH_COMMERCIAL_INTENT_KEYWORDS = [
        "best", "review", "vs", "versus", "comparison", "tutorial", "guide",
        "pricing", "alternative", "how to", "setup", "api", "software",
        "course", "tool", "stack", "build", "step by step", "cheap", "budget",
        "tested", "benchmark", "reality test", "monetize", "earn", "salary"
    ]

    HIGH_VELOCITY_TRIGGERS = [
        "why", "truth", "stopped", "secret", "exposed", "warning", "mistake",
        "don't", "before you buy", "in 2026", "obsolete", "killing", "changed everything",
        "nobody is talking about", "watch this first", "wasted", "overrated"
    ]

    USD_TO_INR = 86.50

    def get_genre_profile(self, genre_or_niche: str) -> MonetizationProfile:
        """Resolve closest genre profile or dynamically synthesize a monetization profile for any custom niche."""
        clean = (genre_or_niche or "Tech & AI").lower().strip()
        
        # Exact/partial match to established benchmark presets
        for key, prof in self.GENRE_BENCHMARKS.items():
            if key in clean or any(term in clean for term in key.split("_")):
                # Clone with user's specific niche title
                return MonetizationProfile(
                    niche=genre_or_niche,
                    base_rpm_usd=prof.base_rpm_usd,
                    cpm_tier=prof.cpm_tier,
                    commercial_intent_weight=prof.commercial_intent_weight,
                    top_advertiser_categories=prof.top_advertiser_categories,
                    affiliate_potential=prof.affiliate_potential
                )

        # Dynamic synthesis for arbitrary custom genres
        base_rpm = 12.00
        cpm_tier = "Mid ($8 - $18)"
        intent_weight = 1.15
        advertisers = ["Specialized Equipment", "Direct Brands", "Digital Tools", "Courses & Certifications"]
        affiliate = "High (Domain-specific products & tools)"

        if any(w in clean for w in ["finance", "crypto", "invest", "trading", "money", "wealth", "business", "real estate"]):
            base_rpm = 22.50
            cpm_tier = "Ultra-High ($20 - $45)"
            intent_weight = 1.45
            advertisers = ["Brokerages", "Fintech Platforms", "SaaS Accounting", "Banking Apps"]
            affiliate = "Ultra-High (Financial signups, cards, courses)"
        elif any(w in clean for w in ["aero", "drone", "engineer", "robot", "hardware", "ai", "cloud", "dev", "code", "tech", "data"]):
            base_rpm = 16.50
            cpm_tier = "High ($15 - $32)"
            intent_weight = 1.35
            advertisers = ["Hardware OEMs", "Component Vendors", "Cloud Providers", "Dev Tools", "Simulators"]
            affiliate = "Very High (Components, kits, software licenses)"
        elif any(w in clean for w in ["game", "gaming", "esport", "stream", "anime"]):
            base_rpm = 4.50
            cpm_tier = "Low-to-Mid ($3 - $8)"
            intent_weight = 0.85
            advertisers = ["Gaming Gear", "Mobile Games", "Snacks & Drinks"]
            affiliate = "Mid (Game key stores, peripherals)"
        elif any(w in clean for w in ["food", "cook", "recipe", "travel", "vlog", "life"]):
            base_rpm = 7.50
            cpm_tier = "Mid ($5 - $12)"
            intent_weight = 1.00
            advertisers = ["Kitchenware", "Food Delivery", "Travel Booking", "Apparel"]
            affiliate = "High (Amazon culinary, gear, travel bookings)"
        elif any(w in clean for w in ["tamil", "hindi", "telugu", "regional", "vernacular"]):
            base_rpm = 8.50
            cpm_tier = "Mid ($6 - $14)"
            intent_weight = 1.15
            advertisers = ["Regional E-Commerce", "Smartphones", "EdTech", "Creator Tools"]
            affiliate = "High (Amazon India, Flipkart Creator Studio)"

        return MonetizationProfile(
            niche=genre_or_niche,
            base_rpm_usd=base_rpm,
            cpm_tier=cpm_tier,
            commercial_intent_weight=intent_weight,
            top_advertiser_categories=advertisers,
            affiliate_potential=affiliate
        )

    def calculate_commercial_intent(self, title: str) -> float:
        """Calculates commercial advertiser intent from 0.0 to 1.0 based on keyword density."""
        lower = title.lower()
        matches = sum(1 for kw in self.HIGH_COMMERCIAL_INTENT_KEYWORDS if kw in lower)
        # 3 or more commercial words yields maximum intent
        return min(1.0, round(0.40 + (matches * 0.20), 2))

    def calculate_velocity_potential(self, title: str) -> int:
        """Calculates browse algorithm velocity score (0-100) based on curiosity triggers, length, and packaging."""
        lower = title.lower()
        score = 50

        # High-velocity psychological triggers
        trigger_matches = sum(1 for kw in self.HIGH_VELOCITY_TRIGGERS if kw in lower)
        score += trigger_matches * 12

        # Numbers or monetary values boost CTR by ~18%
        if re.search(r"\d+", title) or any(s in title for s in ["₹", "$", "%"]):
            score += 10

        # Parenthetical or bracketed hook bonus (e.g. '(Real Test!)', '[Don't Buy]')
        if re.search(r"[\(\[\{].*?[\)\]\}]", title):
            score += 8

        # Length sweet spot: 45 to 70 characters
        char_len = len(title)
        if 40 <= char_len <= 75:
            score += 10
        elif char_len > 90:
            score -= 10

        return max(20, min(98, score))

    def estimate_rpm(self, title: str, genre_profile: MonetizationProfile) -> float:
        """Estimates RPM ($/1,000 views) based on niche baseline and commercial keyword intent."""
        intent = self.calculate_commercial_intent(title)
        # Commercial intent scales base RPM by up to +50%
        multiplier = 0.80 + (intent * 0.70)
        rpm = round(genre_profile.base_rpm_usd * multiplier, 2)
        return rpm

    def suggest_algorithm_topics(
        self,
        genre: str,
        interest: str,
        language: str = "en",
        target_goal: str = "balanced",  # "faster_reach", "high_remuneration", "balanced"
        count: int = 5
    ) -> List[AlgorithmTopicSuggestion]:
        """Generates algorithm-optimized topics tailored to creator's genre and specific interest,

        ranked by velocity (faster reach) and high remuneration (RPM/sponsorships).
        """
        prof = self.get_genre_profile(genre)
        clean_interest = interest.strip() or "Tech & Tools"
        is_tamil = language.lower() in ["ta", "tamil"]

        # Topic Blueprints combining High Reach Psychology + High Commercial Intent
        blueprints = []
        if is_tamil:
            blueprints = [
                {
                    "title": f"₹15,000-க்கு {clean_interest}: 2026 Reality Test! (வாங்கலாமா?)",
                    "traffic": "Browse & Suggested",
                    "hook": "Reality check on budget gear with direct buying verdict."
                },
                {
                    "title": f"{clean_interest} மூலம் மாதம் ₹50,000 சம்பாதிக்க முடியுமா? முழு விளக்கம்",
                    "traffic": "YouTube Search & SEO",
                    "hook": "High commercial intent case study and monetization roadmap."
                },
                {
                    "title": f"{clean_interest} இனி யாரும் வாங்காதீங்க! இந்த உண்மை தெரிஞ்சா அதிர்ச்சி ஆவீங்க",
                    "traffic": "Browse & Suggested",
                    "hook": "Contrarian warning hook driving instant click-through curiosity."
                },
                {
                    "title": f"Top 5 {clean_interest} AI Tools 2026: நேரம் 10 மடங்கு மிச்சமாகும்!",
                    "traffic": "YouTube Search & SEO",
                    "hook": "Curated productivity listicle with high software affiliate value."
                },
                {
                    "title": f"இனி {clean_interest} தேவையில்லையா? Big Tech ரகசியம் Exposed!",
                    "traffic": "Browse & Suggested",
                    "hook": "Industry disruption breakdown with high audience retention."
                },
                {
                    "title": f"{clean_interest} vs High-End Setup: எது Best? (நேர்மையான ஒப்பீடு)",
                    "traffic": "YouTube Search & SEO",
                    "hook": "Direct comparison with buyer affiliate links in description."
                }
            ]
        else:
            blueprints = [
                {
                    "title": f"I Tested Top 7 {clean_interest} Tools for 30 Days (Don't Buy Until You Watch This)",
                    "traffic": "Browse & Suggested",
                    "hook": "30-day proof-of-work test creating extreme credibility and high affiliate conversion."
                },
                {
                    "title": f"Why 90% of Creators Are Wrong About {clean_interest} in 2026",
                    "traffic": "Browse & Suggested",
                    "hook": "Contrarian industry teardown triggering broad recommendation browse velocity."
                },
                {
                    "title": f"The Complete {clean_interest} Roadmap (From Beginner to $10,000/Mo)",
                    "traffic": "YouTube Search & SEO",
                    "hook": "High-value evergreen search tutorial attracting premium business advertisers."
                },
                {
                    "title": f"{clean_interest} vs Modern Alternatives: Is It Still Worth It?",
                    "traffic": "YouTube Search & SEO",
                    "hook": "High commercial intent buyer guide capturing high-bid software ads."
                },
                {
                    "title": f"I Stopped Using {clean_interest} (And What I Switched To Instead)",
                    "traffic": "Browse & Suggested",
                    "hook": "Personal transformation story driving massive browse feature click-through."
                },
                {
                    "title": f"5 Free {clean_interest} APIs Every Developer Must Know in 2026",
                    "traffic": "YouTube Search & SEO",
                    "hook": "Resource compilation packed with developer SaaS sponsorship slots."
                }
            ]

        results = []
        for bp in blueprints:
            title = bp["title"]
            velocity = self.calculate_velocity_potential(title)
            commercial_intent = self.calculate_commercial_intent(title)
            rpm_usd = self.estimate_rpm(title, prof)
            rpm_inr = round(rpm_usd * self.USD_TO_INR, 2)

            monetization_score = int(min(99, (rpm_usd / 25.0) * 80 + (commercial_intent * 20)))

            # Composite ranking tailored to target goal
            if target_goal == "faster_reach":
                comp_score = int(round(velocity * 0.70 + monetization_score * 0.30))
            elif target_goal == "high_remuneration":
                comp_score = int(round(monetization_score * 0.70 + velocity * 0.30))
            else:  # balanced
                comp_score = int(round(velocity * 0.50 + monetization_score * 0.50))

            sponsorships = prof.top_advertiser_categories[:3]
            affiliates = [
                f"{clean_interest} Tool Subscriptions",
                "Creator Tech Gear & Amazon Links",
                "Online Course / Community Access"
            ]

            results.append(AlgorithmTopicSuggestion(
                title=title,
                niche=prof.niche,
                interest=clean_interest,
                language=language,
                reach_velocity_score=velocity,
                monetization_score=monetization_score,
                estimated_rpm_usd=rpm_usd,
                estimated_rpm_inr=rpm_inr,
                monetization_tier=prof.cpm_tier,
                primary_traffic_source=bp["traffic"],
                target_ctr_benchmark="6.5% - 9.5%" if "Browse" in bp["traffic"] else "8.0% - 13.0%",
                target_apv_benchmark="> 45% (Browse velocity threshold)",
                hook_framework=bp["hook"],
                sponsorship_angles=sponsorships,
                affiliate_products=affiliates,
                composite_rank_score=comp_score
            ))

        # Sort by composite rank descending
        results.sort(key=lambda x: x.composite_rank_score, reverse=True)
        return results[:count]
