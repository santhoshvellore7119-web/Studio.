from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from studio.config import settings
from studio.database.models import Base

# Ensure SQLite handles multi-threading or connect args safely
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}

engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
    echo=settings.debug
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables in the configured database and auto-migrate SQLite schema."""
    Base.metadata.create_all(bind=engine)
    
    # Auto-migrate newly added columns for SQLite
    with engine.connect() as conn:
        try:
            result = conn.execute(text("PRAGMA table_info(creator_profiles)"))
            cols = [row[1] for row in result.fetchall()]
            if "custom_niche" not in cols:
                conn.execute(text("ALTER TABLE creator_profiles ADD COLUMN custom_niche VARCHAR(256) DEFAULT 'Tech & AI Engineering'"))
            if "target_audience" not in cols:
                conn.execute(text("ALTER TABLE creator_profiles ADD COLUMN target_audience VARCHAR(256) DEFAULT 'Creators, Developers & Tech Enthusiasts'"))
            if "tone_of_voice" not in cols:
                conn.execute(text("ALTER TABLE creator_profiles ADD COLUMN tone_of_voice VARCHAR(256) DEFAULT 'Conversational, sharp, punchy with colloquial tech slang'"))
            conn.commit()
        except Exception:
            pass


def get_db():
    """FastAPI dependency for DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
