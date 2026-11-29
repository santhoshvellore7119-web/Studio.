import re
import json
import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from studio.config import settings
from studio.idea_engine.ingestion.youtube_client import YouTubeDataClient


class MetricAuditItem(BaseModel):
    metric_name: str
    current_value: str
    benchmark_status: str  # "OPTIMAL", "AVERAGE", "CRITICAL_ATTENTION"
    target_recommendation: str


class ChannelAuditReport(BaseModel):
    channel_title: str
    handle: str
    subscriber_count: int
    analyzed_video_count: int
    overall_health_score: int = Field(..., description="Channel health score 0 to 100")
    grade: str  # A+, A, B, C, F
    branding_seo_score: int
    ctr_packaging_score: int
    upload_consistency_score: int
    monetization_readiness_score: int

    metrics_breakdown: List[MetricAuditItem]
    quick_wins: List[str]
    algorithmic_growth_actions: List[str]
    remuneration_monetization_actions: List[str]
    optimized_channel_description: str
    recommended_channel_keywords: List[str]
    is_simulated: bool = False
    data_source: str = "youtube_api"
    warning: Optional[str] = None


class ChannelStudioAnalyzer:
    """Connects to YouTube Data API / YouTube Studio exports to perform in-depth diagnostics

    on channel metrics, algorithmic discovery, packaging CTR, and profile SEO.
    """

    def __init__(self, youtube_client: Optional[YouTubeDataClient] = None):
        self.yt_client = youtube_client or YouTubeDataClient()

    def audit_channel_by_handle(
        self,
        channel_handle_or_id: str,
        max_videos: int = 25
    ) -> ChannelAuditReport:
        """Fetches channel telemetry and performs end-to-end profile and metrics audit."""
        raw_data = self.yt_client.fetch_channel_videos(channel_handle_or_id, max_results=max_videos)
        return self.audit_channel_data(raw_data)

    def audit_studio_export_json(self, export_json_str: str) -> ChannelAuditReport:
        """Audits YouTube Studio Analytics data uploaded via JSON export."""
        data = json.loads(export_json_str)
        return self.audit_channel_data(data)

    def audit_channel_data(self, data: Dict[str, Any]) -> ChannelAuditReport:
        """Computes audit scores and generates strategic improvement directives."""
        ch_title = data.get("title", "Creator Channel")
        subscribers = int(data.get("subscriber_count", 10000))
        videos = data.get("videos", [])

        # 1. Evaluate Upload Consistency
        days_between = []
        parsed_dates = []
        for v in videos:
            pub = v.get("published_at")
            if pub:
                try:
                    # Clean ISO format
                    clean_pub = pub.replace("Z", "+00:00")
                    dt = datetime.datetime.fromisoformat(clean_pub)
                    parsed_dates.append(dt)
                except Exception:
                    pass

        parsed_dates.sort(reverse=True)
        for i in range(len(parsed_dates) - 1):
            delta = abs((parsed_dates[i] - parsed_dates[i+1]).days)
            days_between.append(delta)

        avg_cadence_days = round(sum(days_between) / len(days_between), 1) if days_between else 7.0

        if avg_cadence_days <= 7.0:
            consistency_score = 95
            cadence_status = "OPTIMAL"
            cadence_rec = f"Great schedule ({avg_cadence_days} days avg). Algorithm rewards weekly cadence."
        elif avg_cadence_days <= 14.0:
            consistency_score = 75
            cadence_status = "AVERAGE"
            cadence_rec = f"Bi-weekly cadence ({avg_cadence_days} days). Aim for at least 1 upload every 7 days."
        else:
            consistency_score = 45
            cadence_status = "CRITICAL_ATTENTION"
            cadence_rec = f"Sporadic uploads ({avg_cadence_days} days). High viewer churn; establish a set upload day."

        # 2. Evaluate Packaging & Title CTR Potential
        title_scores = []
        num_count = 0
        bracket_count = 0
        question_count = 0

        for v in videos:
            t = v.get("title", "")
            length_ok = (40 <= len(t) <= 75)
            has_num = bool(re.search(r"\d+", t)) or any(c in t for c in ["₹", "$", "%"])
            has_bracket = bool(re.search(r"[\(\[\{].*?[\)\]\}]", t))
            if has_num:
                num_count += 1
            if has_bracket:
                bracket_count += 1
            if "?" in t:
                question_count += 1

            t_score = 60 + (15 if length_ok else 0) + (15 if has_num else 0) + (10 if has_bracket else 0)
            title_scores.append(t_score)

        avg_packaging = int(sum(title_scores) / len(title_scores)) if title_scores else 65
        ctr_status = "OPTIMAL" if avg_packaging >= 80 else ("AVERAGE" if avg_packaging >= 65 else "CRITICAL_ATTENTION")
        ctr_rec = "Packaging is sharp. High curiosity gap and number anchors detected." if avg_packaging >= 80 else "Add specific numbers, brackets (e.g. '[Real Test!]'), and shorten titles under 70 characters."

        # 3. Views to Subscriber Outlier Velocity
        ratios = [v.get("views_per_sub_ratio", 0.1) for v in videos]
        avg_ratio = sum(ratios) / len(ratios) if ratios else 0.1
        max_ratio = max(ratios) if ratios else 0.1
        outlier_multiplier = round(max_ratio / avg_ratio, 1) if avg_ratio > 0 else 1.0

        if avg_ratio >= 0.20:
            ratio_status = "OPTIMAL"
            ratio_rec = f"Exceptional audience conversion ({round(avg_ratio*100, 1)}% views/subscriber ratio)."
        elif avg_ratio >= 0.08:
            ratio_status = "AVERAGE"
            ratio_rec = f"Healthy baseline ({round(avg_ratio*100, 1)}% views/sub ratio). Browse distribution can be expanded."
        else:
            ratio_status = "CRITICAL_ATTENTION"
            ratio_rec = f"Low baseline ({round(avg_ratio*100, 1)}% views/sub ratio). Existing subscribers are skipping uploads."

        # 4. Profile & Description SEO
        # Check description length, email presence, social links
        sample_desc = " ".join([v.get("description", "") for v in videos[:3]])
        has_email = bool(re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", sample_desc))
        has_affiliate = any(w in sample_desc.lower() for w in ["link", "amazon", "discount", "code", "amzn"])
        has_chapters = any(w in sample_desc for w in ["00:00", "0:00", "Timestamp", "Chapter"])

        branding_score = 50 + (20 if has_email else 0) + (15 if has_affiliate else 0) + (15 if has_chapters else 0)
        branding_status = "OPTIMAL" if branding_score >= 80 else ("AVERAGE" if branding_score >= 65 else "CRITICAL_ATTENTION")

        # 5. Monetization Readiness Score
        monetization_score = int((branding_score * 0.40) + (avg_packaging * 0.30) + (consistency_score * 0.30))

        # Overall Health Score
        overall_score = int(round(
            (consistency_score * 0.25) +
            (avg_packaging * 0.30) +
            (min(100, int(avg_ratio * 400)) * 0.25) +
            (branding_score * 0.20)
        ))

        if overall_score >= 90:
            grade = "A+"
        elif overall_score >= 80:
            grade = "A"
        elif overall_score >= 70:
            grade = "B"
        elif overall_score >= 60:
            grade = "C"
        else:
            grade = "F"

        metrics_items = [
            MetricAuditItem(
                metric_name="Upload Cadence & Schedule",
                current_value=f"Every {avg_cadence_days} days",
                benchmark_status=cadence_status,
                target_recommendation=cadence_rec
            ),
            MetricAuditItem(
                metric_name="Title Packaging & CTR Potential",
                current_value=f"{avg_packaging}/100 Score ({num_count}/{len(videos)} with numbers)",
                benchmark_status=ctr_status,
                target_recommendation=ctr_rec
            ),
            MetricAuditItem(
                metric_name="Views-to-Subscriber Conversion",
                current_value=f"{round(avg_ratio*100, 1)}% Baseline (Peak Outlier: {max_ratio}x)",
                benchmark_status=ratio_status,
                target_recommendation=ratio_rec
            ),
            MetricAuditItem(
                metric_name="Sponsor & Affiliate Readiness",
                current_value="Business Email & Links Detected" if has_email else "Missing Direct Business Contact",
                benchmark_status=branding_status,
                target_recommendation="Add transparent business contact email in the first 3 lines of channel about section."
            )
        ]

        # Strategic Directives
        quick_wins = []
        growth_actions = []
        monetization_actions = []

        # Generate custom actionable recommendations
        if not has_email:
            quick_wins.append("Add a dedicated business email (e.g. `business@yourname.com`) to your Channel About page to capture direct sponsorships.")
        if bracket_count < len(videos) // 2:
            quick_wins.append("Use emotional/contextual brackets in titles (e.g. '[Don\'t Buy Until You Watch This]' or '(2026 Test)') to lift CTR by ~14%.")
        if not has_chapters:
            quick_wins.append("Include clickable timecode chapters (`00:00 - Hook`, `01:15 - Specs`) in video descriptions to earn Google Search key moments.")

        growth_actions.append(f"Double down on topics with >{round(avg_ratio * 1.5, 2)}x subscriber conversion. Your top viral outlier was {max_ratio}x above average.")
        growth_actions.append("Optimize the first 15 seconds: Remove static title cards and long intro music; start directly with the promised payoff to keep retention >50% at 0:30.")
        growth_actions.append(f"Maintain a strict {int(max(4, min(7, avg_cadence_days)))}-day upload cycle. The YouTube recommendation graph penalizes multi-week gaps.")

        monetization_actions.append("Target higher-RPM commercial keywords in titles ('Best', 'Review', 'vs', 'Pricing') to increase advertiser CPM by up to 40%.")
        monetization_actions.append("Organize a pinned affiliate gear stack in every description: Microphone, Camera, Editing Software, and Hosting.")
        monetization_actions.append("Create a dedicated 'Playlists' section on the channel homepage segmented by skill level to compound session watch time.")

        # Generate Optimized Channel Description
        clean_handle = data.get("channel_id", "@creator")
        if not clean_handle.startswith("@"):
            clean_handle = f"@{ch_title.replace(' ', '').lower()}"

        optimized_desc = (
            f"Welcome to {ch_title}! 🚀\n\n"
            f"We create honest, in-depth breakdowns on technology, creator workflows, and actionable tutorials to save you time and money. "
            f"Every video is backed by real benchmarks, zero fluff, and direct practical testing.\n\n"
            f"📌 NEW VIDEOS: Every week on Tuesday & Friday at 6:00 PM.\n\n"
            f"💼 Business & Sponsorship Inquiries: partnerships@{ch_title.replace(' ', '').lower()}.com\n"
            f"🔗 Gear & Resources: linktr.ee/{ch_title.replace(' ', '').lower()}\n\n"
            f"#Technology #CreatorEconomy #Tutorials #AI"
        )

        keywords = [
            ch_title,
            f"{ch_title} tech",
            "tech review 2026",
            "best budget setup",
            "video editing tutorial",
            "youtube algorithm tips",
            "software comparison",
            "gadget review"
        ]

        return ChannelAuditReport(
            channel_title=ch_title,
            handle=clean_handle,
            subscriber_count=subscribers,
            analyzed_video_count=len(videos),
            overall_health_score=overall_score,
            grade=grade,
            branding_seo_score=branding_score,
            ctr_packaging_score=avg_packaging,
            upload_consistency_score=consistency_score,
            monetization_readiness_score=monetization_score,
            metrics_breakdown=metrics_items,
            quick_wins=quick_wins,
            algorithmic_growth_actions=growth_actions,
            remuneration_monetization_actions=monetization_actions,
            optimized_channel_description=optimized_desc,
            recommended_channel_keywords=keywords,
            is_simulated=data.get("is_simulated", False),
            data_source=data.get("source", "youtube_api"),
            warning=data.get("warning")
        )
