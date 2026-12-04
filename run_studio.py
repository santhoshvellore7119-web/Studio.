import sys
import argparse
import subprocess
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from studio.config import settings  # noqa: E402
from studio.database.session import init_db, SessionLocal  # noqa: E402
from studio.idea_engine.ingestion.youtube_client import YouTubeDataClient  # noqa: E402
from studio.idea_engine.clustering import TopicClusteringEngine  # noqa: E402
from studio.idea_engine.outlier_scorer import OutlierScorer  # noqa: E402
from studio.idea_engine.generator import IdeaGenerator  # noqa: E402
from studio.idea_engine.scriptwriter import RetentionScriptwriter  # noqa: E402
from studio.edit_engine.transcriber import MultilingualTranscriber  # noqa: E402
from studio.edit_engine.audio_processor import AudioEditProcessor  # noqa: E402
from studio.edit_engine.fcpxml_exporter import DaVinciExporter  # noqa: E402
from studio.edit_engine.media_downloader import MediaDownloader  # noqa: E402
from studio.edit_engine.video_renderer import PhysicalVideoRenderer  # noqa: E402
from studio.evaluation.benchmark_suite import ProductionEvaluator  # noqa: E402
from studio.database.vector_store import LocalVectorStore  # noqa: E402
from studio.feedback_loop.dpo_curator import DPOCurator  # noqa: E402
from studio.feedback_loop.auto_trainer import AutoTrainer  # noqa: E402


def run_web():
    """Start the Streamlit creator dashboard."""
    print("[*] Launching Autonomous YouTube Studio Web Dashboard...")
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT_DIR / "studio" / "ui" / "dashboard.py")]
    subprocess.run(cmd)


def run_api(host: str = "0.0.0.0", port: int = 8000):
    """Start the FastAPI backend server."""
    import uvicorn
    print(f"[*] Starting FastAPI backend on http://{host}:{port}...")
    uvicorn.run("studio.api.app:app", host=host, port=port, reload=True)


def run_tests():
    """Run pytest test suite."""
    print("[*] Running automated test suite...")
    cmd = [sys.executable, "-m", "pytest", str(ROOT_DIR / "tests"), "-v"]
    subprocess.run(cmd)


def run_autonomous_pipeline(topic: str, language: str = "en", channel: str = "@TamilTechOfficial"):
    """Execute complete end-to-end pipeline: Ingest -> Score -> Script -> Cut -> FCPXML."""
    print("=" * 60)
    print("🎬 AUTONOMOUS YOUTUBE STUDIO - END-TO-END PIPELINE")
    print("=" * 60)
    init_db()
    db = SessionLocal()

    try:
        # 1. Ingestion & Outlier Scoring
        print(f"\n[1/5] Ingesting competitor telemetry for '{channel}'...")
        yt_client = YouTubeDataClient()
        data = yt_client.fetch_channel_videos(channel, max_results=10)
        if data.get("is_simulated"):
            print("      ⚠️ Notice: Offline simulated telemetry benchmark active (No YouTube API key configured).")
        print(f"      Ingested {len(data['videos'])} videos from '{data['title']}' ({data['subscriber_count']:,} subs).")

        # 2. Topic Clustering
        print("\n[2/5] Analyzing semantic clusters & saturation (TSI)...")
        clustering = TopicClusteringEngine()
        clusters = clustering.analyze_clusters(data["videos"])
        for c in clusters[:2]:
            print(f"      • Cluster: {c['cluster']} | TSI: {c['topic_saturation_index']} | Blue Ocean Gap: {c['is_content_gap']}")

        # 3. Idea Generation & Outlier ML Ranking
        print(f"\n[3/5] Generating data-backed ideas for topic: '{topic}'...")
        scorer = OutlierScorer()
        gen = IdeaGenerator(scorer)
        ideas = gen.generate_ideas(topic=topic, language=language, count=3)
        top_idea = ideas[0]
        print(f"      🏆 Top Ranked Idea ({top_idea['alpha_score']}x Alpha):")
        print(f"         Title: {top_idea['title']}")
        print(f"         Hook Premise: {top_idea['hook_premise']}")

        # 4. Retention Scriptwriting
        print(f"\n[4/5] Drafting 3-Act retention script with B-roll tags in '{language}'...")
        vstore = LocalVectorStore()
        writer = RetentionScriptwriter(vstore)
        script_res = writer.generate_script(top_idea["title"], language=language, db_session=db)
        if script_res.get("is_simulated"):
            print("      ⚠️ Notice: Script generated via offline template fallback (Ollama unavailable).")
        print(f"      Hook: \"{script_res['hook_text'][:120]}...\"")
        print(f"      Tagged Visual Cues: {len(script_res['visual_cues'])} B-roll markers")
        print(f"      Tagged Audio Cues: {len(script_res['sfx_cues'])} SFX markers")

        # 5. Smart Editing, Physical MP4 Render & Broadcast Evaluation
        print("\n[5/5] Ingesting media, rendering physical master MP4, and evaluating EBU R128...")
        downloader = MediaDownloader()
        media_pkg = downloader.download_media("tech_review", "pipeline_raw_sample")
        if media_pkg.get("is_simulated"):
            print("      ⚠️ Notice: Download fell back to synthetic test pattern video.")
        raw_video = media_pkg["video_path"]
        raw_audio = media_pkg["audio_path"]
        print(f"      Ingested Raw Media: {raw_video}")

        transcriber = MultilingualTranscriber()
        tx = transcriber.transcribe(raw_audio, language=language)

        processor = AudioEditProcessor(silence_threshold_sec=0.35)
        cuts = processor.analyze_cuts(tx["words"], tx["duration"], language=language)
        print(f"      Original: {cuts['original_duration']}s -> Cut: {cuts['edited_duration']}s (Saved: {cuts['saved_time_sec']}s, -{cuts['cut_percentage']}%)")

        # Physical MP4 Rendering
        renderer = PhysicalVideoRenderer()
        master_mp4 = str(settings.exports_dir / "autonomous_pipeline_master.mp4")
        render_res = renderer.render_final_video(
            input_media_path=raw_video,
            keep_intervals=cuts["keep_intervals"],
            output_mp4_path=master_mp4,
            target_lufs=-14.0
        )
        print(f"      ✅ Physical Master MP4 Rendered: {master_mp4} ({render_res['output_size_mb']} MB in {render_res['render_time_sec']}s)")

        # DaVinci FCPXML Export
        exporter = DaVinciExporter()
        fcpxml_out = settings.exports_dir / "autonomous_pipeline_master.fcpxml"
        fcpxml_markup = exporter.generate_fcpxml(raw_video, cuts["keep_intervals"])
        with open(fcpxml_out, "w", encoding="utf-8") as f:
            f.write(fcpxml_markup)
        print(f"      ✅ DaVinci Resolve Project Exported: {fcpxml_out}")

        # Broadcast Evaluation
        evaluator = ProductionEvaluator()
        eval_report = evaluator.evaluate_full_master(raw_video, master_mp4, cuts["keep_intervals"])
        print("\n[📊 Production Quality Evaluation]")
        print(f"      Score: {eval_report.overall_score}/100 (Grade: {eval_report.grade}) | YouTube Ready: {eval_report.youtube_ready}")
        print(f"      Loudness: {eval_report.loudness.integrated_lufs} LUFS (Target: -14.0) | True Peak: {eval_report.loudness.true_peak_dbfs} dBFS")
        print(f"      Badges: {', '.join(eval_report.badges)}")

        print("\n" + "=" * 60)
        print("🎉 PIPELINE COMPLETE! Production master is broadcast-ready.")
        print("=" * 60)

    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Autonomous YouTube Studio CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    subparsers.add_parser("web", help="Launch Streamlit web dashboard")

    api_parser = subparsers.add_parser("api", help="Launch FastAPI backend")
    api_parser.add_argument("--host", default="0.0.0.0")
    api_parser.add_argument("--port", type=int, default=8000)

    pipe_parser = subparsers.add_parser("pipeline", help="Run autonomous end-to-end pipeline")
    pipe_parser.add_argument("--topic", default="Local AI Video Editing")
    pipe_parser.add_argument("--language", default="en")
    pipe_parser.add_argument("--channel", default="@TamilTechOfficial")

    subparsers.add_parser("train", help="Run feedback self-training cycle")
    subparsers.add_parser("test", help="Run test suite")

    bench_parser = subparsers.add_parser("benchmark", help="Run large-scale multi-format training & persona adaptation")
    bench_parser.add_argument("--samples", type=int, default=500)
    bench_parser.add_argument("--epochs", type=int, default=4)
    bench_parser.add_argument("--user", default="santhosh_creator")

    mg_parser = subparsers.add_parser("multi-genre", help="Run real media ingestion, rendering, evaluation & multi-epoch training")
    mg_parser.add_argument("--user", default="santhosh_creator")
    mg_parser.add_argument("--epochs", type=int, default=2)
    mg_parser.add_argument("--genre", default="all")

    dl_parser = subparsers.add_parser("download", help="Download raw media from online platform or curated sample")
    dl_parser.add_argument("--url", default="tech_review", help="YouTube URL or curated sample key")
    dl_parser.add_argument("--out", default=None, help="Output filename")

    rnd_parser = subparsers.add_parser("render", help="Physically render edited MP4 from cuts")
    rnd_parser.add_argument("--input", required=True, help="Path to input media")
    rnd_parser.add_argument("--intervals", default="0.0-5.0,7.0-12.0", help="Comma-separated keep intervals (e.g. 0.0-5.0,7.0-12.0)")
    rnd_parser.add_argument("--out", default=None, help="Output MP4 path")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate video loudness (EBU R128) and broadcast readiness")
    eval_parser.add_argument("--original", required=True, help="Path to original raw media")
    eval_parser.add_argument("--rendered", required=True, help="Path to rendered master MP4")
    eval_parser.add_argument("--intervals", default=None, help="Comma-separated keep intervals (e.g. 0.0-4.0,5.0-9.0)")

    algo_parser = subparsers.add_parser("suggest-algorithm", help="Suggest topics optimized for algorithmic reach velocity and high remuneration (RPM)")
    algo_parser.add_argument("--genre", default="Tech", help="Genre or niche (e.g. Tech, Coding, Finance, Tamil Tech)")
    algo_parser.add_argument("--interest", default="AI Tools", help="Specific interest or topic area")
    algo_parser.add_argument("--language", default="en", help="Language: en, ta, hi, etc.")
    algo_parser.add_argument("--goal", default="balanced", choices=["faster_reach", "high_remuneration", "balanced"], help="Optimization goal")
    algo_parser.add_argument("--count", type=int, default=5, help="Number of suggestions")

    audit_parser = subparsers.add_parser("audit", help="Audit YouTube channel studio telemetry, CTR packaging, and profile SEO")
    audit_parser.add_argument("--channel", default="@TamilTechOfficial", help="Channel handle or channel ID")
    audit_parser.add_argument("--max-videos", type=int, default=20, help="Number of recent videos to analyze")

    pro_parser = subparsers.add_parser("pro-edit", help="Transform 20-30 min raw footage into concise, professional master")
    pro_parser.add_argument("--input", required=True, help="Path to raw recorded video file")
    pro_parser.add_argument("--preset", default="punchy_retention", choices=["punchy_retention", "balanced_deepdive", "ultra_longform", "viral_short"], help="Condensation preset")
    pro_parser.add_argument("--target-mins", type=float, default=None, help="Explicit target duration in minutes (e.g. 7.5)")
    pro_parser.add_argument("--language", default="en", help="Spoken language: en, ta, hi")
    pro_parser.add_argument("--no-retakes", action="store_true", help="Disable false-start / retake elimination")
    pro_parser.add_argument("--no-multicam", action="store_true", help="Disable 1.12x multi-cam zoom punch-ins")
    pro_parser.add_argument("--out", default=None, help="Output master video filename")

    human_parser = subparsers.add_parser("human-edit", help="Real-time human YouTube editor simulation with intro hook, overlays, SFX, and outro")
    human_parser.add_argument("--input", required=True, help="Path to raw recorded video file")
    human_parser.add_argument("--title", default="YouTube Master Video", help="Video title")
    human_parser.add_argument("--style", default="Vox Dynamic Explainer", help="Editorial style")
    human_parser.add_argument("--target-mins", type=float, default=6.5, help="Target duration in minutes")
    human_parser.add_argument("--intro-title", default="2026 REALITY TEST", help="Intro hook headline")
    human_parser.add_argument("--outro-handle", default="@TamilTechOfficial", help="Channel handle for outro CTA")
    human_parser.add_argument("--language", default="auto", help="Language code or 'auto' for any language")

    harvest_parser = subparsers.add_parser("harvest", help="Harvest real multi-genre YouTube videos (heatmaps + transcripts) from the internet")
    harvest_parser.add_argument("--max-videos", type=int, default=80, help="Max new real videos to crawl")

    tn_parser = subparsers.add_parser("train-neural", help="Train PyTorch Neural Outlier Net, Neural Retention Transformer & RL PPO Editing Policy")
    tn_parser.add_argument("--harvest", action="store_true", help="Also crawl new real videos before training")
    tn_parser.add_argument("--max-videos", type=int, default=60)
    tn_parser.add_argument("--epochs", type=int, default=35)
    tn_parser.add_argument("--rl-updates", type=int, default=35)

    sync_parser = subparsers.add_parser("sync-channel", help="Zero-credential live sync of public YouTube channel metrics & heatmaps into Studio DB")
    sync_parser.add_argument("--channel", required=True, help="YouTube channel handle (e.g. @MKBHD) or URL")
    sync_parser.add_argument("--max-videos", type=int, default=12)

    args = parser.parse_args()

    if args.command == "web":
        run_web()
    elif args.command == "api":
        run_api(args.host, args.port)
    elif args.command == "pipeline":
        run_autonomous_pipeline(args.topic, args.language, args.channel)
    elif args.command == "download":
        downloader = MediaDownloader()
        res = downloader.download_media(args.url, args.out)
        print("Download Result:", res)
    elif args.command == "render":
        renderer = PhysicalVideoRenderer()
        # Parse intervals like "0.0-5.0,7.0-12.0"
        intervals = []
        for part in args.intervals.split(","):
            if "-" in part:
                s, e = part.split("-")
                intervals.append((float(s), float(e)))
        out_mp4 = args.out or str(settings.exports_dir / "cli_rendered_master.mp4")
        res = renderer.render_final_video(args.input, intervals, out_mp4)
        print("Render Result:", res)
    elif args.command == "evaluate":
        evaluator = ProductionEvaluator()
        intervals = []
        if args.intervals:
            for part in args.intervals.split(","):
                if "-" in part:
                    s, e = part.split("-")
                    intervals.append((float(s), float(e)))
        else:
            # Default to full rendered duration if intervals not provided
            st_info = evaluator.inspect_stream(args.rendered)
            intervals = [(0.0, st_info.duration_sec)]

        report = evaluator.evaluate_full_master(args.original, args.rendered, intervals)
        print(report.model_dump_json(indent=2))
    elif args.command == "train":
        init_db()
        db = SessionLocal()
        vstore = LocalVectorStore()
        scorer = OutlierScorer()
        dpo = DPOCurator()
        trainer = AutoTrainer(vstore, scorer, dpo)
        rep = trainer.run_training_cycle(db)
        print("Self-training report:", rep)
        db.close()
    elif args.command == "benchmark":
        init_db()
        db = SessionLocal()
        from studio.training.trainer_harness import IterativeTrainingHarness
        harness = IterativeTrainingHarness()
        print(f"[*] Starting large-scale training on {args.samples} samples across {args.epochs} epochs for user '{args.user}'...")
        res = harness.run_training_simulation(db, n_samples=args.samples, n_epochs=args.epochs, user_id=args.user)
        print(f"[+] Training complete! Final R2: {res['final_accuracy']['r2_score']}, Outlier Precision: {res['final_accuracy']['outlier_precision_pct']}%, Cliche Leakage: {res['final_accuracy']['cliche_leakage_pct']}%")
        db.close()
    elif args.command == "multi-genre":
        from studio.evaluation.real_media_benchmark import MultiGenreProductionBenchmark
        init_db()
        db = SessionLocal()
        bench = MultiGenreProductionBenchmark()
        if args.genre != "all":
            res = bench.process_single_genre(args.genre, args.user, db)
            print(f"[+] Single genre '{args.genre}' complete. Score: {res['evaluation']['overall_score']}/100")
        else:
            res = bench.run_multi_epoch_training_cycle(args.user, epochs=args.epochs, db=db)
            print(f"[+] Multi-genre run complete. Final Epoch Avg Score: {res['final_epoch']['avg_production_score']}/100, Loudness Compliance: {res['final_epoch']['loudness_compliance_pct']}%")
        db.close()
    elif args.command == "suggest-algorithm":
        from studio.idea_engine.algorithm_analyzer import YouTubeAlgorithmAnalyzer
        analyzer = YouTubeAlgorithmAnalyzer()
        suggestions = analyzer.suggest_algorithm_topics(
            genre=args.genre,
            interest=args.interest,
            language=args.language,
            target_goal=args.goal,
            count=args.count
        )
        print("=" * 70)
        print(f"🚀 ALGORITHM & MONETIZATION TOPIC RADAR ({args.genre} - {args.interest})")
        print("=" * 70)
        for idx, s in enumerate(suggestions, 1):
            print(f"\n[{idx}] {s.title}")
            print(f"    • Reach Velocity: {s.reach_velocity_score}/100 | Monetization Score: {s.monetization_score}/100")
            print(f"    • Estimated RPM: ${s.estimated_rpm_usd} (₹{s.estimated_rpm_inr}) [{s.monetization_tier}]")
            print(f"    • Traffic Surface: {s.primary_traffic_source} | Target CTR: {s.target_ctr_benchmark}")
            print(f"    • Hook Framework: {s.hook_framework}")
            print(f"    • Sponsorship Fit: {', '.join(s.sponsorship_angles)}")
    elif args.command == "audit":
        from studio.idea_engine.channel_studio_analyzer import ChannelStudioAnalyzer
        studio_auditor = ChannelStudioAnalyzer()
        report = studio_auditor.audit_channel_by_handle(args.channel, args.max_videos)
        print("=" * 70)
        print(f"📊 YOUTUBE STUDIO CHANNEL AUDIT: {report.channel_title} ({report.handle})")
        print(f"⭐ Overall Health: {report.overall_health_score}/100 (Grade {report.grade}) | Subscribers: {report.subscriber_count:,}")
        if report.is_simulated:
            print("⚠️ [NOTICE] Simulated Channel Telemetry Active (No YouTube API key provided or API quota exceeded).")
        print("=" * 70)
        print("\n[Metrics Diagnostic]")
        for m in report.metrics_breakdown:
            print(f"  • {m.metric_name}: {m.current_value} [{m.benchmark_status}]")
            print(f"    ↳ Recommendation: {m.target_recommendation}")
        print("\n[⚡ Quick Wins]")
        for qw in report.quick_wins:
            print(f"  ✔ {qw}")
        print("\n[📈 Algorithmic Reach Directives]")
        for ga in report.algorithmic_growth_actions:
            print(f"  🎯 {ga}")
        print("\n[💰 Remuneration & Monetization Plan]")
        for ma in report.remuneration_monetization_actions:
            print(f"  💎 {ma}")
    elif args.command == "pro-edit":
        from studio.edit_engine.professional_editor import ProfessionalVideoEditor
        editor = ProfessionalVideoEditor()
        print("=" * 70)
        print("🎬 PROFESSIONAL RAW FOOTAGE TRANSFORMATION ENGINE")
        print(f"📁 Ingesting: {args.input} | Target Preset: {args.preset}")
        print("=" * 70)
        res = editor.process_raw_longform_video(
            raw_video_path=args.input,
            target_preset=args.preset,
            custom_target_mins=args.target_mins,
            enable_retake_purge=not args.no_retakes,
            enable_multicam_zoom=not args.no_multicam,
            output_name=args.out,
            language=args.language
        )
        print("\n🎉 Transformation Complete!")
        print(f"   • Raw Duration: {res.original_duration_formatted} ({res.original_duration_sec}s) → Concise Master: {res.final_duration_formatted} ({res.final_duration_sec}s)")
        print(f"   • Time Trimmed: {res.time_trimmed_sec}s (-{res.condensation_pct}% reduction)")
        print(f"   • Retakes Purged: {res.retakes_purged_count} failed attempts ({res.retakes_time_saved_sec}s saved)")
        print(f"   • Dead Air Sliced: {res.silence_time_saved_sec}s silence eliminated")
        print(f"   • Multi-Cam Cuts: {res.multicam_punchins_count} punch-in zoom angle switches")
        print(f"   • Quality Grade: {res.quality_grade} ({res.overall_quality_score}/100) | Loudness: {res.integrated_lufs} LUFS")
        print(f"   • Rendered Master MP4: {res.rendered_master_mp4}")
        print(f"   • DaVinci Resolve Timeline: {res.davinci_fcpxml_path}")
        print(f"   • Badges: {', '.join(res.broadcast_badges)}")
        if res.is_simulated:
            print(f"   ⚠️ [NOTICE] Simulated/Demo Mode Active (is_simulated=True): {res.simulation_warning}")
    elif args.command == "human-edit":
        from studio.edit_engine.human_editor_engine import HumanVideoEditor, VideoOutlinePlan
        editor = HumanVideoEditor()
        outline = VideoOutlinePlan(
            video_title=args.title,
            editorial_style=args.style,
            target_duration_mins=args.target_mins,
            intro_headline=args.intro_title,
            outro_channel_handle=args.outro_handle
        )
        print("=" * 70)
        print("🎬 REAL-TIME HUMAN YOUTUBE EDITOR ENGINE")
        print(f"📁 Ingesting: {args.input} | Title: {args.title} | Style: {args.style}")
        print("=" * 70)
        res = editor.edit_video_from_outline(args.input, outline, language=args.language)
        print("\n🎉 Edit Complete! Ready for YouTube Upload:")
        print(f"   • Rendered Master MP4: {res.rendered_youtube_ready_mp4}")
        print(f"   • Final Duration: {res.final_duration_formatted} ({res.final_duration_sec}s) | Saved: {res.time_saved_sec}s")
        print(f"   • Overlays Applied: {res.overlays_applied_count} | SFX Cues: {res.sfx_cues_rendered}")
        print(f"   • DaVinci Resolve Timeline: {res.davinci_fcpxml_path}")
        print(f"   • Quality Grade: {res.quality_grade} ({res.quality_score}/100)")
        if res.is_simulated:
            print(f"   ⚠️ [NOTICE] Simulated/Demo Mode Active (is_simulated=True): {res.simulation_warning}")
        print("\n[⏱️ YouTube Chapters & Timestamps]")
        print(res.youtube_upload_pack["chapters_text"])
    elif args.command == "harvest":
        from studio.training.internet_harvester import InternetVideoHarvester
        print("[*] Crawling real multi-genre, multilingual YouTube corpus via yt-dlp...")
        res = InternetVideoHarvester().harvest_corpus(max_new_videos=args.max_videos)
        print("Harvest Summary:", res)
    elif args.command == "train-neural":
        from studio.models.training_orchestrator import NeuralRLTrainingOrchestrator
        print("[*] Training PyTorch Neural Networks + RL PPO Editing Policy on real corpus...")
        rep = NeuralRLTrainingOrchestrator().train_all_models(
            harvest_new=args.harvest,
            max_new_videos=args.max_videos,
            outlier_epochs=args.epochs,
            retention_epochs=args.epochs + 5,
            rl_updates=args.rl_updates,
        )
        print("Neural & RL Training Report:", rep)
    elif args.command == "sync-channel":
        from studio.integrations.youtube_studio_sync import YouTubeStudioSyncManager
        init_db()
        db = SessionLocal()
        try:
            res = YouTubeStudioSyncManager().sync_public_channel(args.channel, db=db, max_videos=args.max_videos)
            print("Public YouTube Studio Sync Result:", res)
        finally:
            db.close()
    elif args.command == "test":
        run_tests()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
