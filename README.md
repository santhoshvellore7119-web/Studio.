# 🎬 Autonomous YouTube Studio
*An enterprise-grade, self-improving operating system for data-backed ideation, algorithm optimization, retention scriptwriting, intelligent rough-cutting, physical broadcast video rendering, and DaVinci Resolve timeline export.*

---

## 🌟 Core Architecture & Capabilities

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 AUTONOMOUS YOUTUBE STUDIO                              │
├───────────────────────────────┬───────────────────────────────┬────────────────────────┤
│     1. IDEA & SCRIPTING       │       2. EDITING & RENDERING  │     3. LEARNING & EVAL │
├───────────────────────────────┼───────────────────────────────┼────────────────────────┤
│ • YouTube Competitor Ingest   │ • Silence & Filler Cutting    │ • EBU R128 Loudness    │
│ • Topic Saturation Gap (TSI)  │ • Template Rough Cuts         │ • Cut Precision Check  │
│ • Outlier Score Prediction    │ • Creator Pacing Feedback     │ • Persona Style DNA    │
│ • Retention 3-Act Scripts     │ • DaVinci FCPXML / EDL Export │ • PyTorch Neural Nets  │
│ • Algorithm Topic Radar       │ • RL PPO Craft & J-Cuts       │ • PPO RL Editing Agent │
│ • YouTube Studio Bi-Sync      │ • Multilingual Burn/Cards     │ • 95/95 Tests Passing  │
└───────────────────────────────┴───────────────────────────────┴────────────────────────┘
```

### 1. Data-Backed Ideation & Algorithm Engine
* **YouTube Algorithm Topic Radar (`algorithm_analyzer.py`)**: Predicts **Browse Velocity** (curiosity triggers, packaging CTR) and **Remuneration (RPM/CPM)** in USD and INR based on high-paying advertiser keywords. Allows tuning for `faster_reach`, `high_remuneration`, or `balanced`.
* **Official YouTube Channel Studio & Profile Growth Auditor (`channel_studio_analyzer.py`)**: Directly audits channel metrics (via API or Studio Analytics JSON exports). Diagnoses upload cadence, packaging CTR, views-to-sub baseline ratio, and generates a 3-pillar action plan (⚡ Quick Wins, 📈 Algorithmic Reach, 💰 Remuneration) plus ready-to-copy SEO channel descriptions and keywords.
* **Topic Saturation Index (TSI)**: Clusters videos into semantic domains and computes $TSI = \frac{\text{Uploads}}{\text{Viewer Velocity}}$ to discover Blue Ocean content gaps.
* **Trainable Outlier Scorer (`outlier_scorer.py`)**: Machine learning regressor predicting **Alpha Performance Scores** (Views ÷ Subscribers ratio) to rank ideas by empirical breakout probability.
* **3-Act Retention Scriptwriter (`scriptwriter.py`)**: Structured scripts featuring high-hook intros (first 5–15 seconds), open narrative loops, retention resets, and embedded `[B-ROLL]` and `[SFX]` cue markers. Supports conversational **Tamil (தமிழ்)**, English, Hindi, Telugu, and Spanish.

### 2. Intelligent Edit Engine & Physical Video Renderer
* **Live Media Ingestion (`media_downloader.py`)**: Ingests video from live YouTube URLs, direct online streams, or curated Creative Commons presets across 7 genres via `yt-dlp`, extracting 16kHz mono WAV streams for Whisper.
* **Word-Level Multilingual Transcription (`transcriber.py`)**: Powered by `faster-whisper` (CTranslate2 int8) with Silero VAD.
* **Template-Driven Rough Cut Assembly (`rough_cutter.py`, `templates.py`)**: Built-in production templates (`tech_review`, `viral_shorts`, `podcast_talking_head`, `cinematic_doc`, `ultra_longform_masterclass`).
* **Interactive Creator Review & Feedback Loop (`rough_edit_feedback.py`)**: Adjust cut pacing tightness, restore accidental cuts, approve B-rolls, and customize subtitle glow aesthetics.
* **Physical FFmpeg Video Rendering (`video_renderer.py`)**: Executes sample-accurate video cuts, 15ms audio crossfading, and renders high-compatibility H.264/AAC `.mp4` masters with `+faststart`.
* **EBU R128 Broadcast Loudness Normalization**: Auto-masters dialogue to YouTube broadcast standard **-14.0 LUFS** with a **-1.5 dBTP** ceiling to eliminate digital clipping.
* **DaVinci Resolve Production Interoperability (`final_assembler.py`)**: Exports native **FCPXML v1.9** and **CMX 3600 EDL** timelines, glowing karaoke `.ass` subtitles, and YouTube timecode chapters.

### 3. Closed-Loop Self-Training & Personalization
* **Creator Style DNA ("To a T") (`persona_engine.py`)**: Reverse-engineers signature catchphrases, slang, hook length, sentence complexity, and enforces strict **forbidden word filters** (never say cringe clichés).
* **Script Diff Engine (`diff_engine.py`)**: Tracks creator revisions against AI drafts to generate Direct Preference Optimization (**DPO**) training pairs (`dpo_training_dataset.jsonl`).
* **Multi-Genre Synthetic Benchmark (`real_media_benchmark.py`, `trainer_harness.py`)**: Stress-tests ingestion, editing, physical rendering, and audio/container evaluation across 7 formats using offline/generated feature benchmarks ($R^2 \ge 0.85$ on synthetic feature distributions — measures internal pipeline fit rather than real-world CTR/view generalization).
* **Real Internet Corpus Training (`internet_harvester.py`, `training_orchestrator.py`)**: Crawls public YouTube videos, Most-Replayed heatmaps, and captions via `yt-dlp` (`160` videos across `9` languages and `21` genres; `105` with real heatmaps). Holdout metrics recorded in `data/models/neural_rl_training_report.json`:
  * `NeuralOutlierNet` (`120 train / 20 val / 20 test`): `80.0%` viral holdout accuracy, `0.3955` Spearman ρ (`test_r2_log = -0.0696` on small holdout).
  * `NeuralRetentionTransformer` (`78 train / 13 val / 14 test`): `0.2118` Pearson `r`, `0.2714` top-20% peak recall, `0.0495` test MSE.
  * `PPOEditorAgent` (`84 train / 21 test` corpus-derived MDP episodes): `+39.758` reward improvement (`19.944 -> 59.702`), `85.59%` retake purge accuracy under heuristic RL environment rewards (not yet A/B tested on live viewer retention).

---

## 🚀 Quickstart

### Prerequisites
* Python 3.11, 3.12, or 3.13
* FFmpeg (auto-resolved via bundled `imageio-ffmpeg` or system PATH)
* [Ollama](https://ollama.com) running locally (`ollama run qwen3.5:4b` or any active model; configure `OLLAMA_BASE_URL` if custom)
* Optional: YouTube Data API v3 key (`export YOUTUBE_API_KEY="your-api-key"`)

### Installation
```bash
# Note: The upstream GitHub repository name currently ends with a dot ('Studio.').
# Specifying 'studio' as the target directory avoids trailing-dot issues on Windows/Linux:
git clone https://github.com/santhoshvellore7119-web/Studio..git studio
cd studio
pip install -r requirements.txt
```

### 🔐 API Security, CORS & Path Safety (`studio/security.py`)
* **Authentication**: Set `STUDIO_API_KEY="your-secret-key"` before exposing FastAPI beyond localhost. All `/api/*` endpoints verify `X-API-Key` or `Authorization: Bearer <token>` (leaving `/health` open). When unset, local-only dev mode runs without blocking CLI/Streamlit workflows.
* **CORS**: Origins default to localhost dev ports (`STUDIO_CORS_ORIGINS` comma-separated) with `allow_credentials=False` (never wildcard `*` with credentials).
* **Path & Interval Validation**: Export names reject path separators and `..` traversal, API file paths are scoped to `data/`, reversed/empty cut intervals (e.g. `[5, 1]`) are rejected (`HTTP 400`), and `ProductionEvaluator` strictly fails broken/empty MP4 streams (`<= 15`, `Grade F`, `youtube_ready: False`).

### 🛡️ Simulation Transparency & Fallbacks
When third-party APIs, speech models, or local LLMs are absent or offline, Studio gracefully maintains pipeline flow by activating calibrated offline simulators:
* **YouTube Ingest**: Returns calibrated benchmark channel telemetry with `is_simulated: True`.
* **Audio Transcription**: When `faster-whisper` is unavailable, falls back to simulated word-level tokens with `is_simulated: True`.
* **Media Ingestion**: When download fails, generates a synthetic 15s test pattern with `is_simulated: True`.
* **Scriptwriting**: When Ollama is offline, falls back to 3-Act structural blueprints with `is_simulated: True`.
* **Evaluation**: Strictly differentiates resolutions (`4K_UHD_RESOLUTION`, `2K_QHD_RESOLUTION`, `FULL_HD_1080P`, `HD_720P`) and detects test patterns / flat sine tones (`SYNTHETIC_TEST_TONE`).
All simulated operations display explicit warning banners in the Streamlit UI and CLI so you never confuse offline test patterns with live production footage.

---

## 💻 CLI & Web Usage

### 1. Launch the Creator Web Dashboard
```bash
python run_studio.py web
```
Opens the interactive Streamlit dashboard at `http://localhost:8501`.

### 2. Generate Algorithm-Engineered Topics (Faster Reach & High RPM)
```bash
python run_studio.py suggest-algorithm --genre "Tech" --interest "AI Video Editing" --goal faster_reach --count 5
```

### 3. Audit YouTube Channel Studio & Profile Growth
```bash
python run_studio.py audit --channel '@TamilTechOfficial' --max-videos 10
```

### 4. Ingest Raw Media & Render Physical Master MP4
```bash
# Ingest source media
python run_studio.py download --url tech_review --out raw_tech_sample

# Physically render master MP4 from keep intervals
python run_studio.py render --input data/raw_videos/raw_tech_sample.mp4 --intervals 0.0-4.0,5.0-9.0 --out data/exports/master.mp4

# Evaluate broadcast loudness (EBU R128) and stream integrity
python run_studio.py evaluate --original data/raw_videos/raw_tech_sample.mp4 --rendered data/exports/master.mp4
```

### 5. Run Multi-Genre Iterative Training Loop
```bash
python run_studio.py multi-genre --epochs 2 --user santhosh_creator
```

### 6. Run the Automated Test Suite (95/95 Tests Passing)
```bash
python run_studio.py test
```

---

## 📁 Repository Structure

```
Studio/
├── run_studio.py                     # Master CLI (web, api, pipeline, download, render, evaluate, audit)
├── requirements.txt                  # Python dependencies
├── Dockerfile & docker-compose.yml   # Container deployment
├── configs/                          # System configurations
├── studio/
│   ├── config.py                     # System settings & binary resolution
│   ├── security.py                   # Path traversal protection, interval validation, API auth
│   ├── database/
│   │   ├── models.py                 # SQLAlchemy schemas (Channels, Scripts, DPO, CreatorProfiles)
│   │   ├── session.py                # Database connection engine
│   │   └── vector_store.py           # Exemplar vector memory
│   ├── idea_engine/
│   │   ├── algorithm_analyzer.py     # YouTube Algorithm & Remuneration (RPM) engine
│   │   ├── channel_studio_analyzer.py# Channel Studio metrics & profile SEO auditor
│   │   ├── clustering.py             # Topic clustering & Saturation Index (TSI)
│   │   ├── outlier_scorer.py         # ML Outlier performance ranker
│   │   ├── generator.py              # LLM candidate generator
│   │   └── scriptwriter.py           # 3-Act retention scriptwriter
│   ├── edit_engine/
│   │   ├── media_downloader.py       # yt-dlp media stream ingestion
│   │   ├── video_renderer.py         # FFmpeg physical MP4 rendering (-14 LUFS)
│   │   ├── templates.py              # 5 Video production templates
│   │   ├── rough_cutter.py           # Template rough assembly
│   │   ├── transcriber.py            # Word-level multilingual transcription
│   │   ├── audio_processor.py        # Silence cut & filler removal
│   │   ├── visual_processor.py       # 9:16 vertical reframing
│   │   ├── subtitle_generator.py     # SRT & ASS glowing karaoke captions
│   │   ├── shorts_clipper.py         # Viral Shorts candidate extractor
│   │   ├── broll_matcher.py          # Stock footage matcher
│   │   ├── fcpxml_exporter.py        # DaVinci Resolve FCPXML & EDL exporter
│   │   └── final_assembler.py        # Master package compiler
│   ├── personalization/
│   │   ├── persona_engine.py         # Creator Style DNA & voice cloning
│   │   └── style_transfer.py         # Custom Ollama Modelfile generator
│   ├── evaluation/
│   │   ├── benchmark_suite.py        # EBU R128 loudness & broadcast integrity
│   │   └── real_media_benchmark.py   # Multi-genre mass production benchmark
│   ├── feedback_loop/
│   │   ├── diff_engine.py            # Creator edit diff analyzer
│   │   ├── dpo_curator.py            # DPO/ORPO dataset builder (JSONL)
│   │   ├── telemetry_sync.py         # Analytics feedback sync
│   │   └── auto_trainer.py           # Continuous self-training orchestrator
│   └── ui/
│       └── dashboard.py              # Streamlit creator studio dashboard
└── tests/                            # Complete test suite (95 tests passing)
```

---

## 📜 License
MIT License. Built for independent creators, video editors, and AI developers.
