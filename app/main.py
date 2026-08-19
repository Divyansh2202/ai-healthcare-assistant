"""FastAPI application."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import appointments, chat, metrics
from app.config import settings
from app.db.session import init_db
from app.observability import tracing

logging.basicConfig(
    level=settings.log_level,
    format='{"level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    tracing.setup()
    logger.info("startup complete: model=%s tracing=%s", settings.llm_model, settings.tracing_enabled)
    yield
    # Langfuse batches spans; without this the last turns never leave the process.
    tracing.flush()


app = FastAPI(
    title="AI Healthcare Assistant",
    version="1.0.0",
    description="Conversational symptom triage and appointment booking.",
    lifespan=lifespan,
)

app.include_router(appointments.router)
app.include_router(chat.router)
app.include_router(metrics.router)


@app.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    return {"status": "ok"}


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard() -> FileResponse:
        """Human-readable view of /metrics. The JSON endpoint stays the
        machine contract; this just renders it."""
        return FileResponse(STATIC_DIR / "dashboard.html")
