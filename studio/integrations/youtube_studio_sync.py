import os
import csv
import io
import json
import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from studio.config import settings
from studio.database.models import Channel, VideoSnapshot, YouTubeTelemetry
from studio.training.internet_harvester import InternetVideoHarvester

CLIENT_SECRETS_FILE = Path(os.getenv("GOOGLE_CLIENT_SECRETS_FILE", str(settings.data_dir / "client_secrets.json")))
OAUTH_TOKEN_FILE = settings.data_dir / "yt_oauth_token.json"
STUDIO_SCOPES = [
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]


class YouTubeStudioSyncManager:
    """Bi-directional YouTube Studio Sync Manager supporting:
    1. Official Google OAuth 2.0 API Sync (pull mine=True channel telemetry; push private MP4 drafts & captions)
    2. Zero-Credential Public Channel Sync via yt-dlp (pulls live videos, views, chapters, and heatmaps)
    3. Official YouTube Studio Analytics CSV / JSON Export Sync into SQLite & RL Feedback Loop
    """

    def get_sync_status(self) -> Dict[str, Any]:
        """Inspect real credential availability without faking connectivity."""
        has_secrets = CLIENT_SECRETS_FILE.exists()
        has_token = OAUTH_TOKEN_FILE.exists()
        oauth_lib = False
        try:
            import google_auth_oauthlib  # noqa: F401
            oauth_lib = True
        except ImportError:
            oauth_lib = False

        api_client_lib = False
        try:
            import googleapiclient  # noqa: F401
            api_client_lib = True
        except ImportError:
            api_client_lib = False

        return {
            "oauth_client_secrets_present": has_secrets,
            "oauth_client_secrets_path": str(CLIENT_SECRETS_FILE),
            "oauth_token_present": has_token,
            "oauth_flow_lib_installed": oauth_lib,
            "google_api_client_installed": api_client_lib,
            "oauth_ready_for_live_push": bool(has_secrets and has_token and api_client_lib),
            "public_channel_sync_ready": True,
            "analytics_csv_import_ready": True,
        }

    def save_client_secrets_json(self, json_bytes: bytes) -> Dict[str, Any]:
        """Store user-provided Google Cloud OAuth client_secrets.json safely inside data/."""
        parsed = json.loads(json_bytes.decode("utf-8"))
        if "installed" not in parsed and "web" not in parsed:
            raise ValueError("Invalid Google OAuth client_secrets.json: missing 'installed' or 'web' key.")
        CLIENT_SECRETS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CLIENT_SECRETS_FILE, "wb") as f:
            f.write(json_bytes)
        return {"status": "saved", "path": str(CLIENT_SECRETS_FILE)}

    def start_oauth_local_flow(self) -> Dict[str, Any]:
        """Run Google OAuth 2.0 InstalledAppFlow if client_secrets.json is configured."""
        if not CLIENT_SECRETS_FILE.exists():
            return {
                "status": "oauth_secrets_missing",
                "message": f"Place Google Cloud OAuth client_secrets.json at {CLIENT_SECRETS_FILE} first."
            }
        try:
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRETS_FILE), STUDIO_SCOPES)
            creds = flow.run_local_server(port=0)
            with open(OAUTH_TOKEN_FILE, "w", encoding="utf-8") as tf:
                tf.write(creds.to_json())
            return {"status": "authenticated", "token_path": str(OAUTH_TOKEN_FILE)}
        except ImportError:
            return {
                "status": "missing_dependency",
                "message": "Install google-auth-oauthlib to run interactive OAuth login (`pip install google-auth-oauthlib`)."
            }
        except Exception as e:
            return {"status": "oauth_error", "message": str(e)}

    def _get_authenticated_youtube_service(self):
        """Return authorized YouTube Data API v3 service if valid token exists."""
        if not OAUTH_TOKEN_FILE.exists():
            return None
        try:
            from google.oauth2.credentials import Credentials
            from google.auth.transport.requests import Request
            from googleapiclient.discovery import build

            creds = Credentials.from_authorized_user_file(str(OAUTH_TOKEN_FILE), STUDIO_SCOPES)
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                with open(OAUTH_TOKEN_FILE, "w", encoding="utf-8") as tf:
                    tf.write(creds.to_json())
            return build("youtube", "v3", credentials=creds)
        except Exception:
            return None

    def sync_public_channel(
        self,
        channel_handle_or_url: str,
        db: Session,
        max_videos: int = 12,
        include_heatmaps: bool = True
    ) -> Dict[str, Any]:
        """Zero-credential live YouTube channel sync via yt-dlp.
        Pulls real recent videos, view counts, subscriber scale, chapters, and Most-Replayed heatmaps into Studio DB.
        """
        import yt_dlp

        target = channel_handle_or_url.strip()
        if not target.startswith("http"):
            handle = target if target.startswith("@") else f"@{target}"
            url = f"https://www.youtube.com/{handle}/videos"
        else:
            url = target

        flat_opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "playlistend": max_videos,
            "ignoreerrors": True,
        }
        info = None
        with yt_dlp.YoutubeDL(flat_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        if not info or not info.get("entries"):
            return {
                "status": "no_videos_found",
                "channel_input": channel_handle_or_url,
                "videos_synced": 0,
                "is_real_sync": False,
            }

        harvester = InternetVideoHarvester()
        synced_records = []
        ch_title = info.get("channel") or info.get("uploader") or info.get("title") or channel_handle_or_url
        ch_id = info.get("channel_id") or f"yt_{abs(hash(ch_title)) % 100000}"
        ch_subs = int(info.get("channel_follower_count") or 0)

        for e in (info.get("entries") or [])[:max_videos]:
            if not e or not e.get("id"):
                continue
            vid_id = e["id"]
            if include_heatmaps:
                rec = harvester._inspect_single_video({
                    "video_id": vid_id,
                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                    "genre": "Channel Sync",
                    "lang_hint": "en",
                    "flat_title": e.get("title", ""),
                    "flat_views": e.get("view_count") or 0,
                    "flat_duration": e.get("duration") or 0,
                }, fetch_transcripts=True)
            else:
                rec = None

            if not rec:
                views = int(e.get("view_count") or 0)
                eff_s = max(ch_subs, 500) if ch_subs > 0 else max(1000, int(views * 0.5))
                rec = {
                    "video_id": vid_id,
                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                    "title": e.get("title", vid_id),
                    "description": e.get("description") or "",
                    "channel": ch_title,
                    "channel_id": ch_id,
                    "subscribers": ch_subs,
                    "views": views,
                    "likes": 0,
                    "comments": 0,
                    "duration": float(e.get("duration") or 0),
                    "alpha_score": round(views / float(eff_s), 3) if views > 0 else 1.0,
                    "heatmap": [],
                    "transcript_events": [],
                }

            if rec.get("subscribers", 0) > ch_subs:
                ch_subs = rec["subscribers"]
            synced_records.append(rec)

        # Persist channel & videos in SQLite DB
        ch_row = db.query(Channel).filter(Channel.channel_id == ch_id).first()
        if not ch_row:
            ch_row = Channel(channel_id=ch_id, title=ch_title, custom_url=channel_handle_or_url, subscriber_count=ch_subs, video_count=len(synced_records))
            db.add(ch_row)
        else:
            ch_row.title = ch_title
            ch_row.subscriber_count = ch_subs
            ch_row.video_count = len(synced_records)

        for r in synced_records:
            self._upsert_video_snapshot(
                db=db,
                video_id=r["video_id"],
                channel_id=ch_id,
                title=r["title"][:510],
                description=(r.get("description") or "")[:2000],
                view_count=int(r.get("views", 0)),
                like_count=int(r.get("likes", 0)),
                comment_count=int(r.get("comments", 0)),
                duration_seconds=int(r.get("duration", 0)),
                views_per_sub_ratio=float(r.get("alpha_score", 1.0)),
                outlier_score=float(r.get("alpha_score", 1.0)),
            )
            if r.get("heatmap"):
                tel = YouTubeTelemetry(
                    video_id=r["video_id"],
                    impression_ctr=0.0,
                    avg_view_duration_sec=0.0,
                    avg_view_percentage=round(sum(r["heatmap"]) / len(r["heatmap"]) * 100.0, 2),
                    views_24h=0,
                    views_7d=int(r.get("views", 0)),
                    retention_curve_json=json.dumps([round(x * 100.0, 2) for x in r["heatmap"]]),
                )
                db.add(tel)

        db.commit()

        # Also append to corpus JSONL for Neural/RL training
        existing_ids = {x["video_id"] for x in harvester.load_corpus()}
        new_for_corpus = [r for r in synced_records if r["video_id"] not in existing_ids and r.get("views", 0) > 0]
        if new_for_corpus:
            with open(harvester.corpus_path, "a", encoding="utf-8") as cf:
                for r in new_for_corpus:
                    r["is_real_internet_data"] = True
                    cf.write(json.dumps(r, ensure_ascii=False) + "\n")

        return {
            "status": "public_sync_complete",
            "is_real_sync": True,
            "channel_id": ch_id,
            "channel_title": ch_title,
            "subscriber_count": ch_subs,
            "videos_synced": len(synced_records),
            "heatmaps_captured": sum(1 for r in synced_records if r.get("heatmap")),
            "added_to_neural_corpus": len(new_for_corpus),
            "videos": [
                {
                    "video_id": r["video_id"],
                    "title": r["title"],
                    "views": r["views"],
                    "alpha_score": r["alpha_score"],
                    "has_heatmap": bool(r.get("heatmap")),
                }
                for r in synced_records
            ]
        }

    @staticmethod
    def _upsert_video_snapshot(
        db: Session,
        video_id: str,
        channel_id: str,
        title: str,
        view_count: int,
        views_per_sub_ratio: float,
        outlier_score: float = 1.0,
        description: str = "",
        like_count: int = 0,
        comment_count: int = 0,
        duration_seconds: int = 0,
    ) -> VideoSnapshot:
        """Upsert a VideoSnapshot by unique video_id to avoid SQLite UNIQUE constraint collisions."""
        snap = db.query(VideoSnapshot).filter(VideoSnapshot.video_id == video_id).first()
        if snap is None:
            snap = VideoSnapshot(
                video_id=video_id,
                channel_id=channel_id,
                title=title,
                description=description,
                view_count=view_count,
                like_count=like_count,
                comment_count=comment_count,
                duration_seconds=duration_seconds,
                views_per_sub_ratio=views_per_sub_ratio,
                outlier_score=outlier_score,
            )
            db.add(snap)
        else:
            snap.channel_id = channel_id
            snap.title = title
            snap.view_count = view_count
            snap.views_per_sub_ratio = views_per_sub_ratio
            snap.outlier_score = outlier_score
            if description:
                snap.description = description
            if like_count:
                snap.like_count = like_count
            if comment_count:
                snap.comment_count = comment_count
            if duration_seconds:
                snap.duration_seconds = duration_seconds
        return snap

    def import_studio_analytics_csv(self, csv_text: str, db: Session, channel_id: str = "studio_import") -> Dict[str, Any]:
        """Parse official YouTube Studio Analytics CSV export (Table data.csv) into Studio database."""
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        imported = 0
        for row in reader:
            # Support standard YouTube Studio CSV headers
            vid_id = (row.get("Content") or row.get("Video ID") or row.get("video_id") or "").strip()
            title = (row.get("Video title") or row.get("Title") or row.get("title") or "").strip()
            if not vid_id or vid_id.lower() == "total":
                continue

            def _num(keys, default=0.0):
                for k in keys:
                    if k in row and row[k]:
                        s = str(row[k]).replace(",", "").replace("%", "").strip()
                        try:
                            return float(s)
                        except Exception:
                            pass
                return default

            views = int(_num(["Views", "views"], 0))
            ctr = _num(["Impressions click-through rate (%)", "CTR", "impression_ctr"], 0.0)
            avg_pct = _num(["Average percentage viewed (%)", "Avg View %", "avg_view_percentage"], 0.0)

            tel = YouTubeTelemetry(
                video_id=vid_id,
                impression_ctr=round(ctr, 2),
                avg_view_percentage=round(avg_pct, 2),
                views_7d=views,
                retention_curve_json="[]"
            )
            db.add(tel)

            if title:
                if not db.query(Channel).filter(Channel.channel_id == channel_id).first():
                    db.add(Channel(channel_id=channel_id, title="YouTube Studio Import", subscriber_count=10000))
                    db.flush()
                self._upsert_video_snapshot(
                    db=db,
                    video_id=vid_id,
                    channel_id=channel_id,
                    title=title,
                    view_count=views,
                    views_per_sub_ratio=round(max(0.1, avg_pct / 40.0), 3),
                )
            imported += 1

        db.commit()
        return {
            "status": "studio_csv_imported",
            "records_imported": imported,
            "channel_id": channel_id,
        }

    def push_video_draft_to_studio(
        self,
        video_path: str,
        title: str,
        description: str,
        tags: Optional[List[str]] = None,
        privacy_status: str = "private",
        captions_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Push rendered Master MP4, chapters description, and captions directly to YouTube Studio as a draft.
        Requires authorized Google OAuth 2.0 credentials (client_secrets.json + yt_oauth_token.json).
        """
        if not os.path.exists(video_path):
            return {"status": "error", "message": f"Master MP4 not found: {video_path}"}

        service = self._get_authenticated_youtube_service()
        if service is None:
            return {
                "status": "oauth_required",
                "message": (
                    "Google OAuth 2.0 token not connected. Place client_secrets.json at "
                    f"{CLIENT_SECRETS_FILE} and complete OAuth authorization in the 'YouTube Studio Sync' tab."
                ),
                "ready_package": {
                    "video_path": video_path,
                    "title": title[:100],
                    "description": description[:5000],
                    "tags": (tags or [])[:25],
                    "privacy_status": privacy_status,
                }
            }

        try:
            from googleapiclient.http import MediaFileUpload
            body = {
                "snippet": {
                    "title": title[:100],
                    "description": description[:5000],
                    "tags": (tags or [])[:25],
                    "categoryId": "28",  # Science & Technology default
                },
                "status": {
                    "privacyStatus": privacy_status,
                    "selfDeclaredMadeForKids": False,
                }
            }
            media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
            req = service.videos().insert(part="snippet,status", body=body, media_body=media)
            res = None
            while res is None:
                _, res = req.next_chunk()

            video_id = res.get("id")
            caption_uploaded = False
            if video_id and captions_path and os.path.exists(captions_path):
                try:
                    cap_body = {"snippet": {"videoId": video_id, "language": "en", "name": "Studio Auto Captions"}}
                    cap_media = MediaFileUpload(captions_path, mimetype="application/octet-stream")
                    service.captions().insert(part="snippet", body=cap_body, media_body=cap_media).execute()
                    caption_uploaded = True
                except Exception:
                    caption_uploaded = False

            return {
                "status": "uploaded_to_youtube_studio",
                "video_id": video_id,
                "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
                "privacy_status": privacy_status,
                "captions_uploaded": caption_uploaded,
            }
        except Exception as e:
            return {"status": "upload_error", "message": str(e)}
