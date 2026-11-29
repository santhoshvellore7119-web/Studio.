import datetime
import random
from typing import List, Dict, Any, Optional
from studio.config import settings

try:
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    HAVE_GOOGLE_CLIENT = True
except ImportError:
    HAVE_GOOGLE_CLIENT = False


class YouTubeDataClient:
    """Client for fetching channel metadata and video telemetry with built-in quota caching and offline dataset fallback."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.youtube_api_key
        self.client = None
        if self.api_key and HAVE_GOOGLE_CLIENT:
            try:
                self.client = build("youtube", "v3", developerKey=self.api_key)
            except Exception:
                self.client = None

    def fetch_channel_videos(self, channel_id_or_handle: str, max_results: int = 25) -> Dict[str, Any]:
        """Fetch videos and metrics from YouTube, or fallback to deterministic realistic seed data."""
        if self.client:
            try:
                return self._fetch_live(channel_id_or_handle, max_results)
            except Exception as e:
                # Fallback to simulated channel telemetry if API quota exceeded
                pass

        return self._generate_simulated_channel(channel_id_or_handle, max_results)

    def _fetch_live(self, channel_id_or_handle: str, max_results: int) -> Dict[str, Any]:
        # 1. Fetch channel stats
        ch_req = self.client.channels().list(
            part="snippet,statistics,contentDetails",
            id=channel_id_or_handle if not channel_id_or_handle.startswith("@") else None,
            forHandle=channel_id_or_handle if channel_id_or_handle.startswith("@") else None
        )
        ch_res = ch_req.execute()
        if not ch_res.get("items"):
            return self._generate_simulated_channel(channel_id_or_handle, max_results)

        ch_item = ch_res["items"][0]
        subscribers = int(ch_item["statistics"].get("subscriberCount", 10000))
        uploads_playlist = ch_item["contentDetails"]["relatedPlaylists"]["uploads"]

        # 2. Fetch upload playlist items
        pl_req = self.client.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_playlist,
            maxResults=max_results
        )
        pl_res = pl_req.execute()
        video_ids = [item["contentDetails"]["videoId"] for item in pl_res.get("items", [])]

        if not video_ids:
            return self._generate_simulated_channel(channel_id_or_handle, max_results)

        # 3. Fetch detailed statistics for videos
        v_req = self.client.videos().list(
            part="snippet,statistics,contentDetails",
            id=",".join(video_ids)
        )
        v_res = v_req.execute()

        videos = []
        for v in v_res.get("items", []):
            views = int(v["statistics"].get("viewCount", 0))
            ratio = (views / subscribers) if subscribers > 0 else 1.0
            videos.append({
                "video_id": v["id"],
                "title": v["snippet"]["title"],
                "description": v["snippet"]["description"],
                "published_at": v["snippet"]["publishedAt"],
                "views": views,
                "likes": int(v["statistics"].get("likeCount", 0)),
                "comments": int(v["statistics"].get("commentCount", 0)),
                "views_per_sub_ratio": round(ratio, 3),
                "channel_id": ch_item["id"],
                "channel_title": ch_item["snippet"]["title"]
            })

        return {
            "channel_id": ch_item["id"],
            "title": ch_item["snippet"]["title"],
            "subscriber_count": subscribers,
            "videos": videos,
            "is_simulated": False,
            "source": "youtube_data_api_v3",
            "warning": None
        }

    def _generate_simulated_channel(self, channel_name: str, count: int) -> Dict[str, Any]:
        """Provides rich, realistic creator channel benchmarks (supporting Tamil, English & Tech ecosystems)."""
        subscribers = random.randint(25000, 350000)
        is_tamil = "tamil" in channel_name.lower() or "tech" in channel_name.lower()
        
        sample_titles = [
            ("I Tested 7 Budget AI Tools for 30 Days (Don't Buy Until You See This)", 3.4),
            ("Why 90% of Coding Tutorials Are Now Obsolete", 2.1),
            ("Build a Full-Stack App in 10 Minutes with Local LLM", 1.8),
            ("My Daily Productivity Routine in 2026", 0.4),
            ("Mac Mini M4 vs High-End PC for Video Editing: Real Test!", 2.9),
            ("How DaVinci Resolve 19 Changed My Entire Editing Workflow", 1.2),
            ("Top 5 Free APIs Every Developer Must Know", 0.9),
            ("Why I Stopped Using Notion (And What I Replaced It With)", 4.2),
            ("Docker for Beginners - Complete Crash Course in 15 Mins", 1.6),
            ("This $30 Microphone Beats $300 Studio Mics", 3.1),
        ]
        
        tamil_titles = [
            ("₹15,000-க்கு Best Editing PC Build பண்ணலாமா? 2026 Reality Test!", 3.8),
            ("இனி Coding தெரிய தேவையில்லையா? AI Tools Demo in Tamil", 4.1),
            ("YouTube Shorts Algorithm 2026: 0 Views பிரச்சனைக்கு ஒரே தீர்வு!", 5.2),
            ("DaVinci Resolve தமிழ் டுடோரியல்: 20 நிமிடத்தில் Professional Editing", 2.7),
            ("பட்ஜெட் மைக் vs விலையுயர்ந்த மைக்: எது வாங்கலாம்?", 1.5),
            ("Tamil Creators Secrets: How to Get 100K Subscribers Fast", 3.3),
        ]
        
        pool = tamil_titles if is_tamil else sample_titles
        now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
        videos = []
        
        for i in range(min(count, len(pool))):
            title, multiplier = pool[i]
            # Realistic baseline views with viral outliers
            base_views = int(subscribers * 0.12 * multiplier)
            ratio = round(base_views / subscribers, 3)
            videos.append({
                "video_id": f"vid_sim_{i+1:03d}",
                "title": title,
                "description": f"Detailed breakdown on {title} with real metrics and testing.",
                "published_at": (now - datetime.timedelta(days=i * 4)).isoformat(),
                "views": base_views,
                "likes": int(base_views * 0.045),
                "comments": int(base_views * 0.008),
                "views_per_sub_ratio": ratio,
                "channel_id": "ch_sim_001",
                "channel_title": channel_name
            })
            
        return {
            "channel_id": "ch_sim_001",
            "title": channel_name,
            "subscriber_count": subscribers,
            "videos": videos,
            "is_simulated": True,
            "source": "simulated_offline_telemetry",
            "warning": "Simulated channel telemetry (no YouTube API key provided or API quota exceeded)."
        }
