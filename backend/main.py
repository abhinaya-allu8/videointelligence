"""
VELA — FastAPI Backend

Endpoints:
  POST /process        — Upload + process a video (extract, describe, transcribe, index)
  POST /query          — Ask a question over indexed videos
  GET  /videos         — List all indexed videos
  GET  /health         — Health check
  GET  /collection/info — Qdrant stats
  DELETE /collection   — Wipe all indexed data
"""

import os
import shutil
import tempfile
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import sys
sys.path.append(os.path.dirname(__file__))

from graph.orchestrator import process_video as _process_video, query_video

def process_video_path(path: str):
    return _process_video(path)
from config import FRAMES_DIR

app = FastAPI(
    title="VELA — Video Engine for Language & Analysis",
    description="Multi-agent video understanding: frame extraction, vision LLM, Whisper transcription, RAG.",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve frames as static files for the UI
os.makedirs(FRAMES_DIR, exist_ok=True)
app.mount("/frames", StaticFiles(directory=FRAMES_DIR), name="frames")


# ── Models ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    video_id: Optional[str] = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list
    model_used: str
    duration_seconds: float
    status: str


class ProcessResponse(BaseModel):
    video_id: str
    total_frames: int
    total_chunks: int
    duration_seconds: float
    status: str
    error: Optional[str] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "VELA"}


@app.post("/process", response_model=ProcessResponse)
async def process(file: UploadFile = File(...)):
    """Upload and process a video file end-to-end."""
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
    ext = Path(file.filename or "").suffix.lower()

    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {ext}. Allowed: {', '.join(allowed)}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        state = _process_video(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    frame_result = state.get("frame_result") or {}
    index_result = state.get("index_result") or {}

    return ProcessResponse(
        video_id=frame_result.get("video_id", ""),
        total_frames=frame_result.get("total_frames", 0),
        total_chunks=index_result.get("total_chunks", 0),
        duration_seconds=frame_result.get("duration_seconds", 0),
        status=index_result.get("status", "unknown"),
        error=state.get("error"),
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question over indexed video content."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    state = query_video(request.query, video_id=request.video_id)
    synthesis = state.get("synthesis_result") or {}

    return QueryResponse(
        query=request.query,
        answer=state.get("final_answer", "No answer generated."),
        citations=state.get("citations", []),
        model_used=synthesis.get("model_used", ""),
        duration_seconds=synthesis.get("duration_seconds", 0),
        status=synthesis.get("status", "unknown"),
    )


@app.get("/collection/info")
def collection_info():
    try:
        from qdrant_client import QdrantClient
        from config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        existing = [c.name for c in client.get_collections().collections]
        if QDRANT_COLLECTION not in existing:
            return {"collection": QDRANT_COLLECTION, "total_vectors": 0, "status": "empty"}
        info = client.get_collection(QDRANT_COLLECTION)
        return {"collection": QDRANT_COLLECTION, "total_vectors": info.points_count, "status": str(info.status)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection")
def wipe():
    try:
        from qdrant_client import QdrantClient
        from config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        client.delete_collection(QDRANT_COLLECTION)
        return {"status": "wiped"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── URL Processing ─────────────────────────────────────────────────────────────

class URLProcessRequest(BaseModel):
    url: str
    max_duration_minutes: int = 60
    resolution: str = "720"


class URLInfoResponse(BaseModel):
    title: str
    duration_seconds: float
    uploader: str
    platform: str
    thumbnail: str
    status: str
    error: Optional[str] = None


@app.post("/info/url", response_model=URLInfoResponse)
def get_url_info(request: URLProcessRequest):
    """Fetch video metadata from URL without downloading."""
    from agents.url_agent import get_video_info
    info = get_video_info(request.url)
    return URLInfoResponse(
        title=info.get("title", ""),
        duration_seconds=info.get("duration_seconds", 0),
        uploader=info.get("uploader", ""),
        platform=info.get("platform", ""),
        thumbnail=info.get("thumbnail", ""),
        status=info.get("status", "failed"),
        error=info.get("error"),
    )


@app.post("/process/url", response_model=ProcessResponse)
def process_url(request: URLProcessRequest):
    """Download and process a video from a URL."""
    from agents.url_agent import download_video
    import tempfile

    download_dir = tempfile.mkdtemp(prefix="vela_url_")
    result = download_video(
        url=request.url,
        output_dir=download_dir,
        max_duration_minutes=request.max_duration_minutes,
        resolution=request.resolution,
    )

    if result.status != "success":
        raise HTTPException(status_code=400, detail=result.error)

    try:
        state = process_video_path(result.local_path)
    finally:
        # Clean up download after processing
        try:
            import os
            os.unlink(result.local_path)
        except Exception:
            pass

    frame_result = state.get("frame_result") or {}
    index_result = state.get("index_result") or {}

    return ProcessResponse(
        video_id=frame_result.get("video_id", ""),
        total_frames=frame_result.get("total_frames", 0),
        total_chunks=index_result.get("total_chunks", 0),
        duration_seconds=result.duration_seconds,
        status=index_result.get("status", "unknown"),
        error=state.get("error"),
    )
