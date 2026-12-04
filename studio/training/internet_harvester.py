import json
import time
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Tuple
from studio.config import settings
from studio.edit_engine.media_downloader import MediaDownloader

CORPUS_FILE = settings.corpus_dir / "youtube_internet_corpus.jsonl"

DEFAULT_DISCOVERY_QUERIES = [
    ("Tech Review", "en", "ytsearch12:best smartphone laptop review 2025 2026 benchmark"),
    ("AI & Coding", "en", "ytsearch12:python machine learning coding tutorial project"),
    ("Video Editing", "en", "ytsearch12:video editing talking head davinci resolve premiere tips"),
    ("Personal Finance", "en", "ytsearch12:investing passive income personal finance breakdown"),
    ("Documentary Essay", "en", "ytsearch12:video essay documentary deep dive history science"),
    ("Podcast & Interview", "en", "ytsearch10:tech podcast founder interview full episode"),
    ("Science & Engineering", "en", "ytsearch10:how does it work engineering physics explained"),
    ("Productivity & Business", "en", "ytsearch10:productivity workflow habits creator economy"),
    ("Tamil Tech & Creator", "ta", "ytsearch12:தமிழ் tech review smartphone pc build tutorial"),
    ("Tamil Finance & Education", "ta", "ytsearch10:தமிழ் personal finance stock market business ideas"),
    ("Hindi Tech & AI", "hi", "ytsearch10:hindi tech review laptop smartphone coding tutorial"),
    ("Spanish Creators", "es", "ytsearch10:tutorial edicion video tecnologia inteligencia artificial"),
    ("Japanese Tech & Design", "ja", "ytsearch8:ガジェット レビュー 動画編集 チュートリアル"),
    ("Arabic Creators", "ar", "ytsearch8:مراجعة تقنية ذكاء اصطناعي مونتاج"),
]


def _detect_language_hint(text: str, meta_lang: Optional[str] = None) -> str:
    """Detect script/language hint cleanly from metadata or Unicode character ranges."""
    if meta_lang and len(meta_lang) >= 2:
        code = meta_lang.lower()[:2]
        if code in {"en", "ta", "hi", "te", "es", "fr", "de", "ja", "ko", "ar", "pt", "zh"}:
            return code
    for ch in text or "":
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            return "ta"
        if 0x0900 <= cp <= 0x097F:
            return "hi"
        if 0x0C00 <= cp <= 0x0C7F:
            return "te"
        if 0x0600 <= cp <= 0x06FF:
            return "ar"
        if 0x3040 <= cp <= 0x30FF or 0x4E00 <= cp <= 0x9FFF:
            return "ja"
        if 0xAC00 <= cp <= 0xD7AF:
            return "ko"
    return "en"


def _fetch_json3_transcript(subtitles_dict: Dict[str, Any], auto_dict: Dict[str, Any], lang_hint: str) -> List[Dict[str, Any]]:
    """Download and parse YouTube timed json3 captions into clean timestamped utterances."""
    merged = {}
    if isinstance(auto_dict, dict):
        merged.update(auto_dict)
    if isinstance(subtitles_dict, dict):
        merged.update(subtitles_dict)  # prefer human subtitles when present

    if not merged:
        return []

    sub_list = merged.get(lang_hint) or merged.get("en") or next(iter(merged.values()), [])
    json3_url = next((s.get("url") for s in sub_list if isinstance(s, dict) and s.get("ext") == "json3" and s.get("url")), None)
    if not json3_url:
        return []

    try:
        with urllib.request.urlopen(json3_url, timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        utterances = []
        for ev in raw.get("events", []):
            segs = ev.get("segs")
            if not segs:
                continue
            txt = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
            if not txt:
                continue
            start_sec = round(float(ev.get("tStartMs", 0)) / 1000.0, 3)
            dur_sec = round(max(0.2, float(ev.get("dDurationMs", 1500)) / 1000.0), 3)
            utterances.append({
                "start": start_sec,
                "end": round(start_sec + dur_sec, 3),
                "text": txt
            })
        return utterances
    except Exception:
        return []


class InternetVideoHarvester:
    """Crawls real multi-genre & multilingual YouTube videos via yt-dlp to harvest
    real viewer metrics, Most-Replayed retention heatmaps, chapters, transcripts, and physical video clips.
    """

    def __init__(self, corpus_path: Optional[Path] = None):
        self.corpus_path = corpus_path or CORPUS_FILE
        self.corpus_path.parent.mkdir(parents=True, exist_ok=True)
        self.downloader = MediaDownloader()

    def load_corpus(self) -> List[Dict[str, Any]]:
        """Load persisted real internet YouTube records from disk."""
        if not self.corpus_path.exists():
            return []
        records = []
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
        return records

    def _discover_ids_for_query(self, genre: str, lang_hint: str, query: str) -> List[Dict[str, Any]]:
        import yt_dlp
        opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "ignoreerrors": True, "socket_timeout": 10}
        discovered = []
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                res = ydl.extract_info(query, download=False)
                for e in (res or {}).get("entries", []) or []:
                    if not e or not e.get("id"):
                        continue
                    dur = e.get("duration") or 0
                    # Skip Shorts < 20s or livestreams > 3h
                    if dur and (dur < 20 or dur > 10800):
                        continue
                    discovered.append({
                        "video_id": e["id"],
                        "url": e.get("url") or f"https://www.youtube.com/watch?v={e['id']}",
                        "genre": genre,
                        "lang_hint": lang_hint,
                        "flat_title": e.get("title", ""),
                        "flat_views": e.get("view_count") or 0,
                        "flat_duration": dur,
                    })
        except Exception:
            pass
        return discovered

    def _inspect_single_video(self, stub: Dict[str, Any], fetch_transcripts: bool = True) -> Optional[Dict[str, Any]]:
        import yt_dlp
        opts = {"quiet": True, "no_warnings": True, "skip_download": True, "ignoreerrors": True, "socket_timeout": 10}
        url = stub["url"]
        if not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={stub['video_id']}"
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            if not info:
                return None

            title = info.get("title") or stub.get("flat_title") or ""
            views = int(info.get("view_count") or stub.get("flat_views") or 0)
            subs = int(info.get("channel_follower_count") or 0)
            duration = float(info.get("duration") or stub.get("flat_duration") or 0.0)
            if not title or views <= 0 or duration <= 5:
                return None

            # Empirical Alpha Score = Views / Subscribers (capped at reasonable range for training stability)
            eff_subs = max(subs, 500) if subs > 0 else max(1000, int(views * 0.6))
            alpha_score = round(min(25.0, views / float(eff_subs)), 4)

            lang = _detect_language_hint(title + " " + (info.get("description") or "")[:200], info.get("language") or stub.get("lang_hint"))

            heatmap_raw = info.get("heatmap") or []
            heatmap_vals = [round(float(h.get("value", 0.0)), 4) for h in heatmap_raw if isinstance(h, dict)]

            chapters = []
            for c in (info.get("chapters") or []):
                if isinstance(c, dict):
                    chapters.append({
                        "start_time": float(c.get("start_time", 0.0)),
                        "end_time": float(c.get("end_time", 0.0)),
                        "title": c.get("title", "")
                    })

            transcript_events = []
            if fetch_transcripts and (len(heatmap_vals) >= 20 or len(chapters) >= 2 or views >= 5000):
                transcript_events = _fetch_json3_transcript(
                    info.get("subtitles") or {},
                    info.get("automatic_captions") or {},
                    lang
                )

            return {
                "video_id": info.get("id") or stub["video_id"],
                "url": url,
                "title": title,
                "description": (info.get("description") or "")[:600],
                "channel": info.get("channel") or info.get("uploader") or "",
                "channel_id": info.get("channel_id") or "",
                "subscribers": subs,
                "has_real_subs": subs > 0,
                "views": views,
                "likes": int(info.get("like_count") or 0),
                "comments": int(info.get("comment_count") or 0),
                "duration": duration,
                "alpha_score": alpha_score,
                "genre": stub["genre"],
                "language": lang,
                "tags": (info.get("tags") or [])[:12],
                "chapters": chapters,
                "heatmap": heatmap_vals,
                "transcript_events": transcript_events[:400],  # cap size cleanly
                "harvested_at": int(time.time()),
                "is_real_internet_data": True
            }
        except Exception:
            return None

    def harvest_corpus(
        self,
        queries: Optional[List[Tuple[str, str, str]]] = None,
        max_new_videos: int = 120,
        fetch_transcripts: bool = True,
        workers: int = 6
    ) -> Dict[str, Any]:
        """Crawl real YouTube videos across genres & languages and append unique records to JSONL corpus."""
        t0 = time.time()
        existing = self.load_corpus()
        seen_ids = {r["video_id"] for r in existing}
        target_queries = queries or DEFAULT_DISCOVERY_QUERIES

        per_query_lists: List[List[Dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=min(4, workers)) as ex:
            futs = [ex.submit(self._discover_ids_for_query, genre, lang, query) for genre, lang, query in target_queries]
            for fut in as_completed(futs):
                per_query_lists.append(fut.result())

        # Round-robin interleave across all genres & languages before slicing max_new_videos
        stubs: List[Dict[str, Any]] = []
        max_len = max((len(lst) for lst in per_query_lists), default=0)
        for i in range(max_len):
            for lst in per_query_lists:
                if i < len(lst):
                    s = lst[i]
                    if s["video_id"] not in seen_ids:
                        seen_ids.add(s["video_id"])
                        stubs.append(s)

        stubs = stubs[:max_new_videos]
        new_records: List[Dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self._inspect_single_video, st, fetch_transcripts) for st in stubs]
            with open(self.corpus_path, "a", encoding="utf-8") as f:
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec:
                        new_records.append(rec)
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()

        all_records = existing + new_records
        with_heatmap = sum(1 for r in all_records if len(r.get("heatmap", [])) >= 20)
        with_transcript = sum(1 for r in all_records if len(r.get("transcript_events", [])) >= 5)
        langs = sorted(list({r.get("language", "en") for r in all_records}))
        genres = sorted(list({r.get("genre", "General") for r in all_records}))

        return {
            "status": "harvest_complete",
            "newly_harvested": len(new_records),
            "total_corpus_size": len(all_records),
            "videos_with_real_heatmap": with_heatmap,
            "videos_with_real_transcripts": with_transcript,
            "languages_covered": langs,
            "genres_covered": genres,
            "corpus_path": str(self.corpus_path),
            "elapsed_sec": round(time.time() - t0, 2)
        }

    def enrich_corpus_with_real_whisper_audio(
        self,
        max_videos: int = 10,
        clip_duration_sec: float = 40.0
    ) -> Dict[str, Any]:
        """Download real audio streams from diverse corpus videos via yt-dlp + run real faster-whisper ASR
        and PhysicalMediaAnalyzer acoustic energy profiling, enriching corpus records without hitting timedtext rate limits.
        """
        import yt_dlp
        from studio.edit_engine.transcriber import MultilingualTranscriber
        from studio.edit_engine.media_analyzer import PhysicalMediaAnalyzer

        corpus = self.load_corpus()
        transcriber = MultilingualTranscriber(model_size="tiny")
        analyzer = PhysicalMediaAnalyzer()
        js_runtimes = MediaDownloader._ensure_ytdlp_runtime_env()

        # Select diverse languages preferring videos with real heatmaps & no transcripts yet
        needs = [r for r in corpus if len(r.get("transcript_events", [])) < 5 and r.get("duration", 0) >= clip_duration_sec + 5]
        needs.sort(key=lambda r: (len(r.get("heatmap", [])) >= 20, r.get("views", 0)), reverse=True)

        picked: List[Dict[str, Any]] = []
        seen_langs = set()
        for r in needs:
            if r.get("language") not in seen_langs:
                picked.append(r)
                seen_langs.add(r.get("language"))
            if len(picked) >= max_videos:
                break
        for r in needs:
            if r not in picked and len(picked) < max_videos:
                picked.append(r)

        audio_cache = settings.corpus_dir / "audio_clips"
        audio_cache.mkdir(parents=True, exist_ok=True)
        enriched_map: Dict[str, Dict[str, Any]] = {}

        for rec in picked:
            vid = rec["video_id"]
            out_wav = audio_cache / f"{vid}.wav"
            out_m4a = audio_cache / f"{vid}.m4a"
            try:
                if not out_wav.exists():
                    opts: Dict[str, Any] = {
                        "format": "bestaudio[ext=m4a]/bestaudio/best",
                        "outtmpl": str(audio_cache / f"{vid}.%(ext)s"),
                        "quiet": True,
                        "no_warnings": True,
                        "overwrites": True,
                        "socket_timeout": 12,
                        "download_ranges": yt_dlp.utils.download_range_func(None, [(5.0, 5.0 + clip_duration_sec)]),
                    }
                    if js_runtimes:
                        opts["js_runtimes"] = js_runtimes
                    with yt_dlp.YoutubeDL(opts) as ydl:
                        ydl.download([rec["url"]])

                    # Convert whatever audio container downloaded to WAV
                    src_file = next((p for p in audio_cache.glob(f"{vid}.*") if p.suffix.lower() != ".wav"), out_m4a)
                    if src_file.exists():
                        import subprocess
                        subprocess.run(
                            [settings.ffmpeg_path, "-y", "-v", "error", "-i", str(src_file), "-ac", "1", "-ar", "16000", str(out_wav)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
                        )

                if out_wav.exists():
                    lang_hint = rec.get("language") or "auto"
                    tx = transcriber.transcribe(str(out_wav), language=lang_hint)
                    audio_sig = analyzer.analyze_audio_dynamics(str(out_wav), window_sec=0.5)
                    if not tx.get("is_simulated") and tx.get("words"):
                        # Group Whisper words into ~2-3s utterance events
                        evs = []
                        buf = []
                        for w in tx["words"]:
                            buf.append(w)
                            if len(buf) >= 8 or w["word"].strip().endswith((".", "!", "?", "।")):
                                evs.append({
                                    "start": buf[0]["start"],
                                    "end": buf[-1]["end"],
                                    "text": " ".join(x["word"] for x in buf)
                                })
                                buf = []
                        if buf:
                            evs.append({"start": buf[0]["start"], "end": buf[-1]["end"], "text": " ".join(x["word"] for x in buf)})

                        enriched_map[vid] = {
                            "transcript_events": evs,
                            "whisper_words": tx["words"][:350],
                            "whisper_detected_language": tx.get("language"),
                            "audio_energy_curve": audio_sig.get("energy_curve", []),
                        }
            except Exception:
                continue

        if enriched_map:
            updated_corpus = []
            for r in corpus:
                if r["video_id"] in enriched_map:
                    r.update(enriched_map[r["video_id"]])
                updated_corpus.append(r)
            with open(self.corpus_path, "w", encoding="utf-8") as f:
                for r in updated_corpus:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        return {
            "status": "whisper_enrichment_complete",
            "videos_attempted": len(picked),
            "videos_enriched_with_real_speech": len(enriched_map),
            "enriched_languages": sorted(list({v.get("whisper_detected_language", "?") for v in enriched_map.values()})),
        }

    def download_real_physical_samples(self, max_clips: int = 4, clip_duration_sec: int = 25) -> List[Dict[str, Any]]:
        """Download real physical MP4/WAV video segments from diverse corpus videos for multi-modal evaluation."""
        corpus = self.load_corpus()
        # Prefer diverse languages with speech transcripts
        candidates = [r for r in corpus if len(r.get("transcript_events", [])) >= 5 and r.get("duration", 0) >= clip_duration_sec + 10]
        picked: List[Dict[str, Any]] = []
        picked_langs = set()
        for r in candidates:
            if r["language"] not in picked_langs:
                picked.append(r)
                picked_langs.add(r["language"])
            if len(picked) >= max_clips:
                break
        if len(picked) < max_clips:
            for r in candidates:
                if r not in picked:
                    picked.append(r)
                if len(picked) >= max_clips:
                    break

        results = []
        for idx, rec in enumerate(picked):
            out_name = f"real_corpus_{rec['language']}_{rec['video_id']}"
            dl = self.downloader.download_media(
                rec["url"],
                output_name=out_name,
                clip_range=(5.0, 5.0 + clip_duration_sec),
                max_height=720,
                allow_synthetic_fallback=True
            )
            dl["corpus_meta"] = {
                "title": rec["title"],
                "language": rec["language"],
                "genre": rec["genre"],
                "alpha_score": rec["alpha_score"],
                "has_heatmap": bool(rec.get("heatmap")),
            }
            results.append(dl)
        return results
