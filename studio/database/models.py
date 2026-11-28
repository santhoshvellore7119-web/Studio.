import datetime
import json
from typing import Optional, List, Dict, Any
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Channel(Base):
    __tablename__ = "channels"

    id = Column(Integer, primary_key=True, autoincrement=True)
    channel_id = Column(String(128), unique=True, index=True, nullable=False)
    title = Column(String(256), nullable=False)
    custom_url = Column(String(256), nullable=True)
    subscriber_count = Column(Integer, default=0)
    video_count = Column(Integer, default=0)
    language = Column(String(16), default="en")
    niche = Column(String(128), default="tech")
    last_synced_at = Column(DateTime, default=datetime.datetime.utcnow)

    videos = relationship("VideoSnapshot", back_populates="channel", cascade="all, delete-orphan")


class VideoSnapshot(Base):
    __tablename__ = "video_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String(128), unique=True, index=True, nullable=False)
    channel_id = Column(String(128), ForeignKey("channels.channel_id"), nullable=False)
    title = Column(String(512), nullable=False)
    description = Column(Text, default="")
    published_at = Column(DateTime, nullable=True)
    view_count = Column(Integer, default=0)
    like_count = Column(Integer, default=0)
    comment_count = Column(Integer, default=0)
    duration_seconds = Column(Integer, default=0)
    views_per_sub_ratio = Column(Float, default=0.0)
    outlier_score = Column(Float, default=1.0)  # >1.0 means over-performed baseline
    topic_cluster = Column(String(128), default="general")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    channel = relationship("Channel", back_populates="videos")


class IdeaConcept(Base):
    __tablename__ = "idea_concepts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(512), nullable=False)
    niche = Column(String(128), default="tech")
    topic_cluster = Column(String(128), default="general")
    language = Column(String(16), default="en")
    target_audience = Column(String(256), default="creators")
    estimated_alpha_score = Column(Float, default=1.0)
    status = Column(String(32), default="draft")  # draft, accepted, rejected, filmed
    rationale = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    scripts = relationship("ScriptDocument", back_populates="idea", cascade="all, delete-orphan")


class ScriptDocument(Base):
    __tablename__ = "script_documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    idea_id = Column(Integer, ForeignKey("idea_concepts.id"), nullable=True)
    title = Column(String(512), nullable=False)
    language = Column(String(16), default="en")
    hook_text = Column(Text, nullable=False)
    hook_alternatives = Column(Text, default="[]")  # JSON list
    full_script_content = Column(Text, nullable=False)
    visual_cues = Column(Text, default="[]")  # JSON list of B-roll tags
    sfx_cues = Column(Text, default="[]")     # JSON list of sound tags
    version = Column(Integer, default=1)
    is_user_edited = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    idea = relationship("IdeaConcept", back_populates="scripts")
    revisions = relationship("ScriptRevisionDiff", back_populates="script", cascade="all, delete-orphan")


class ScriptRevisionDiff(Base):
    __tablename__ = "script_revision_diffs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    script_id = Column(Integer, ForeignKey("script_documents.id"), nullable=False)
    original_text = Column(Text, nullable=False)
    edited_text = Column(Text, nullable=False)
    diff_summary = Column(Text, default="{}")  # JSON metadata: added lines, deleted lines
    creator_rating = Column(Integer, default=5)  # 1 to 5
    feedback_notes = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    script = relationship("ScriptDocument", back_populates="revisions")


class DPOPreferencePair(Base):
    __tablename__ = "dpo_preference_pairs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prompt = Column(Text, nullable=False)
    chosen_response = Column(Text, nullable=False)
    rejected_response = Column(Text, nullable=False)
    language = Column(String(16), default="en")
    source = Column(String(64), default="user_diff")  # user_diff, manual_feedback, retention_curve
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "chosen": self.chosen_response,
            "rejected": self.rejected_response,
            "language": self.language,
            "source": self.source,
            "timestamp": self.created_at.isoformat() if self.created_at else ""
        }


class YouTubeTelemetry(Base):
    __tablename__ = "youtube_telemetry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String(128), index=True, nullable=False)
    script_id = Column(Integer, nullable=True)
    impression_ctr = Column(Float, default=0.0)
    avg_view_duration_sec = Column(Float, default=0.0)
    avg_view_percentage = Column(Float, default=0.0)
    views_24h = Column(Integer, default=0)
    views_7d = Column(Integer, default=0)
    retention_curve_json = Column(Text, default="[]")  # List of % retention per second
    synced_at = Column(DateTime, default=datetime.datetime.utcnow)


class VectorExemplar(Base):
    __tablename__ = "vector_exemplars"

    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    embedding_json = Column(Text, nullable=False)  # JSON float list
    category = Column(String(64), default="hook")  # hook, title, outline
    performance_score = Column(Float, default=1.0)
    language = Column(String(16), default="en")
    metadata_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class CreatorProfile(Base):
    __tablename__ = "creator_profiles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(128), unique=True, index=True, nullable=False, default="default_creator")
    display_name = Column(String(256), default="Main Creator")
    channel_handle = Column(String(128), default="@TamilTechOfficial")
    custom_niche = Column(String(256), default="Tech & AI Engineering")
    target_audience = Column(String(256), default="Creators, Developers & Tech Enthusiasts")
    tone_of_voice = Column(String(256), default="Conversational, sharp, punchy with colloquial tech slang")
    primary_language = Column(String(16), default="ta")
    dialect_style = Column(String(256), default="Conversational Spoken Tamil (Tanglish) with Tech Slang")
    target_wpm = Column(Float, default=160.0)
    silence_threshold_sec = Column(Float, default=0.32)
    silence_padding_sec = Column(Float, default=0.04)
    signature_catchphrases = Column(Text, default='["வணக்கம் நண்பர்களே", "உண்மையை நேர்மையா உடைப்போம்", "Real Test Results"]')
    forbidden_words = Column(Text, default='["இன்றைய காணொளியில்", "Welcome back guys", "In this video we will discuss"]')
    avg_hook_words = Column(Integer, default=14)
    preferred_broll_pace = Column(String(64), default="fast_cuts")
    subtitle_color_primary = Column(String(32), default="#00F5FF")
    subtitle_font = Column(String(64), default="Montserrat")
    total_revisions_learned = Column(Integer, default=0)
    style_dna_summary = Column(Text, default="High-retention, direct curiosity hooks, minimal fluff, conversational cadence.")
    updated_at = Column(DateTime, default=datetime.datetime.utcnow)

    voice_samples = relationship("CreatorVoiceSample", back_populates="creator", cascade="all, delete-orphan")


class CreatorVoiceSample(Base):
    __tablename__ = "creator_voice_samples"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(128), ForeignKey("creator_profiles.user_id"), nullable=False)
    sample_text = Column(Text, nullable=False)
    source_type = Column(String(64), default="past_transcript")  # past_transcript, user_edit, manual_speech
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    creator = relationship("CreatorProfile", back_populates="voice_samples")

