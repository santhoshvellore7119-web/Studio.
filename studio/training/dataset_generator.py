import random
import datetime
from typing import List, Dict, Any


class LargeScaleDatasetGenerator:
    """Generates 100s to 1,000s of realistic multi-genre, multi-format video samples for stress testing and model training."""

    GENRES = [
        "Tech & Hardware", "AI & Coding", "Gaming", "Personal Finance",
        "Tamil Tech & Creator", "Hindi Tech & Gadgets", "Documentary Essay", "Productivity & SaaS"
    ]

    FORMATS = [
        "Long-form 16:9 (6-12 min)", "Viral Shorts 9:16 (60s)",
        "Podcast Split (30-60 min)", "Coding Screen Tutorial (10-20 min)", "Fast Talking Head (5-8 min)",
        "Ultra Long-Form Masterclass (45-120 min)", "Full Livestream VOD & Deep-Dive (60-150 min)"
    ]

    TITLE_PATTERNS = {
        "Tech & Hardware": [
            "I Tested 7 Budget {item} for 30 Days (Don't Buy Until You See This)",
            "Why {item} in 2026 is a Complete Waste of Money",
            "{item} vs High-End Setup: Brutal Real-World Benchmark!",
            "Building a Full {item} Setup Under $500 (Step-by-Step)",
            "The Hidden Flaw in {item} Nobody is Talking About",
            "Stop Buying {item} Like This: 3 Mistakes Killing Performance"
        ],
        "AI & Coding": [
            "Build a Full-Stack {item} in 15 Minutes with Local LLMs",
            "Why 90% of {item} Tutorials Are Now Completely Obsolete",
            "Top 5 Free {item} APIs Every Developer Must Know",
            "How I Automated My Entire {item} Workflow Using Open Models",
            "Stop Learning {item} The Wrong Way in 2026",
            "From Zero to Production {item}: Complete Senior Engineer Blueprint"
        ],
        "Tamil Tech & Creator": [
            "₹15,000-க்கு Best {item} Build பண்ணலாமா? 2026 Reality Test!",
            "இனி {item} பத்தி கவலைப்பட தேவையில்லை! உண்மை ரிசல்ட் இதோ!",
            "YouTube Shorts {item} ரகசியம்: 0 Views பிரச்சனைக்கு ஒரே தீர்வு!",
            "{item} தமிழ் டுடோரியல்: 15 நிமிடத்தில் Professional Workflow",
            "பட்ஜெட் {item} vs விலை உயர்ந்தது: எது சிறந்தது? (நேர்மையான ஒப்பீடு)",
            "Tamil Creators Secrets: How {item} Changed My Entire Channel"
        ],
        "Hindi Tech & Gadgets": [
            "₹10,000 में Best {item} सच में मुमकिन है? Reality Test 2026!",
            "{item} खरीदने से पहले यह वीडियो जरूर देख लेना!",
            "Top 5 {item} जो आपके पैसे और समय दोनों बचाएंगे",
            "{item} vs Expensive Setup: पूरा सच सामने आ गया!"
        ],
        "Personal Finance": [
            "How to Invest in {item} Without Losing Money (Beginner Guide)",
            "Why The Wealthy Avoid {item} (And What They Do Instead)",
            "I Tested {item} Strategy for 6 Months: Here Are The Real Returns",
            "The 2026 Blueprint to Financial Freedom with {item}"
        ],
        "Documentary Essay": [
            "The Rise and Fall of {item}: A Modern Cautionary Tale",
            "How {item} Quietly Took Over The Entire Tech Industry",
            "The Dark Secret Behind {item}'s Massive Success"
        ],
        "Productivity & SaaS": [
            "Why I Stopped Using {item} (And What I Replaced It With)",
            "My Minimalist {item} System for Peak Focus and Output",
            "10 {item} Habits That Saved Me 20 Hours Every Week"
        ],
        "Gaming": [
            "Can a Budget PC Run {item} at 120 FPS? Benchmark Test!",
            "The Evolution of {item} (2015 vs 2026)",
            "Why Gamers Are Leaving {item} in Droves"
        ]
    }

    NOUN_POOLS = {
        "Tech & Hardware": ["GPU", "Mac Mini M4", "Microphone", "Studio Monitor", "Mechanical Keyboard", "NAS Storage", "OLED Display", "Gaming Laptop"],
        "AI & Coding": ["Claude Code CLI", "Local Ollama", "FastAPI Microservice", "Docker Container", "PyTorch Pipeline", "RAG Database", "Next.js App"],
        "Tamil Tech & Creator": ["Editing PC", "AI Tools Demo", "Audio Mic", "Algorithm Hack", "DaVinci Resolve Setup", "Shorts Automation"],
        "Hindi Tech & Gadgets": ["Laptop Setup", "Wireless Earbuds", "Budget Smartphone", "Camera Gear", "Creator Setup"],
        "Personal Finance": ["Passive Index Fund", "Tech Stocks", "Real Estate REITs", "Automated Savings", "Tax Loophole"],
        "Documentary Essay": ["Silicon Valley Monopolies", "Open-Source AI", "The Streaming Wars", "Social Media Algorithms"],
        "Productivity & SaaS": ["Notion Workspaces", "Obsidian Vault", "Linear & Jira", "Time Blocking Apps", "Todoist System"],
        "Gaming": ["Unreal Engine 5", "Ray Tracing Mod", "Cyberpunk Overhaul", "Esports Rig", "Handheld Gaming PC"]
    }

    def generate_dataset(self, n_samples: int = 1000, custom_genre: str = None) -> List[Dict[str, Any]]:
        """Generate N diverse video records across genres and formats, supporting any custom creator genre."""
        dataset = []
        now = datetime.datetime.now(datetime.timezone.utc)

        custom_patterns = []
        if custom_genre:
            custom_patterns = [
                f"Why 90% of {custom_genre} in 2026 is Completely Changing (Real Test)",
                f"Building a Full {custom_genre} Workflow from Scratch Under $200",
                f"I Tested Top 5 {custom_genre} Setups for 30 Days (Don't Buy Yet)",
                f"The Hidden Secret Behind {custom_genre} Nobody is Talking About",
                f"How I Automated My Entire {custom_genre} Pipeline in 2026",
                f"Stop Doing {custom_genre} The Wrong Way: 3 Mistakes Killing Reach"
            ]

        for i in range(n_samples):
            if custom_genre and random.random() < 0.60:
                genre = custom_genre
                item = custom_genre
                patterns = custom_patterns
            else:
                genre = random.choice(self.GENRES)
                item = random.choice(self.NOUN_POOLS.get(genre, ["Tech Tool"]))
                patterns = self.TITLE_PATTERNS.get(genre, self.TITLE_PATTERNS["Tech & Hardware"])

            format_type = random.choice(self.FORMATS)
            language = "ta" if ("tamil" in genre.lower()) else ("hi" if ("hindi" in genre.lower()) else "en")
            title = random.choice(patterns).format(item=item)

            # Channel size: Log-uniform distribution from 1,000 to 2,000,000 subscribers
            log_sub = random.uniform(3.0, 6.3)
            subscribers = int(10 ** log_sub)

            # Performance distribution (Alpha Ratio = views / subs):
            # 70% underperform/average (0.05 - 0.9x)
            # 20% solid performers (1.0 - 2.5x)
            # 10% viral breakout outliers (3.0 - 8.5x)
            rand_roll = random.random()
            if rand_roll < 0.70:
                alpha_ratio = round(random.uniform(0.04, 0.85), 2)
            elif rand_roll < 0.90:
                alpha_ratio = round(random.uniform(1.0, 2.5), 2)
            else:
                alpha_ratio = round(random.uniform(3.0, 8.5), 2)

            view_count = int(subscribers * alpha_ratio)
            likes = int(view_count * random.uniform(0.025, 0.065))
            comments = int(view_count * random.uniform(0.003, 0.015))

            # Duration according to format (supporting short, standard, and ultra long-form up to 2.5 hours)
            if "Shorts" in format_type:
                duration_sec = random.randint(30, 59)
            elif "Masterclass" in format_type:
                duration_sec = random.randint(2700, 7200)  # 45 min to 2 hours!
            elif "Livestream" in format_type:
                duration_sec = random.randint(3600, 9000)  # 1 to 2.5 hours!
            elif "Podcast" in format_type:
                duration_sec = random.randint(1800, 3600)  # 30 to 60 min
            elif "Coding" in format_type:
                duration_sec = random.randint(600, 1800)
            else:
                duration_sec = random.randint(360, 720)

            # Generate synthetic word timestamps with pauses
            words_count = int((duration_sec / 60.0) * random.randint(140, 175))
            words = []
            curr_time = random.uniform(0.1, 0.4)
            for w_idx in range(min(words_count, 35)):  # Generate first 35 sample words for testing
                w_dur = random.uniform(0.2, 0.45)
                words.append({
                    "word": f"word_{w_idx+1}",
                    "start": round(curr_time, 2),
                    "end": round(curr_time + w_dur, 2)
                })
                # Occasional pause
                pause = random.uniform(0.1, 0.6) if random.random() < 0.25 else 0.05
                curr_time += w_dur + pause

            dataset.append({
                "sample_id": f"vid_train_{i+1:04d}",
                "title": title,
                "genre": genre,
                "format": format_type,
                "language": language,
                "subscribers": subscribers,
                "views": view_count,
                "likes": likes,
                "comments": comments,
                "views_per_sub_ratio": alpha_ratio,
                "is_viral_outlier": alpha_ratio >= 2.5,
                "duration_seconds": duration_sec,
                "words_sample": words,
                "published_at": (now - datetime.timedelta(days=random.randint(1, 180))).isoformat()
            })

        return dataset
