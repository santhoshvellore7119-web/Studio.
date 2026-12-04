from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from studio.config import settings
from studio.database.session import init_db
from studio.api.routes import ideas, scripts, editing, feedback, personalization, sync


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="Autonomous YouTube Studio - Data-backed ideation, algorithmic scriptwriting, and intelligent video editing.",
    lifespan=lifespan
)

# Also ensure DB is initialized on module load
init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

# Mount feature routers
app.include_router(ideas.router)
app.include_router(scripts.router)
app.include_router(editing.router)
app.include_router(feedback.router)
app.include_router(personalization.router)
app.include_router(sync.router)


@app.get("/")
def read_root():
    return {
        "app": settings.app_name,
        "version": settings.version,
        "docs": "/docs",
        "status": "online"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}
