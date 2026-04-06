"""
VELA — LangGraph Orchestrator
Wires all agents into a state graph.

Graph flow:
  START
    ↓
  [extract_frames]   ← OpenCV scene detection
    ↓
  [describe_frames]  ← Vision LLM per frame
    ↓
  [transcribe]       ← Whisper audio transcription
    ↓
  [fuse]             ← Merge visual + audio into chunks
    ↓
  [index]            ← Embed + upsert to Qdrant
    ↓
  END (processing)

Query flow (skip_processing=True):
  START → [retrieve] → [synthesize] → END
"""

from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from agents.frame_agent import run_frame_extraction, FrameExtractionResult
from agents.vision_agent import run_vision_description, VisionResult
from agents.transcript_agent import run_transcription, TranscriptResult
from agents.fusion_agent import run_fusion, FusionResult
from agents.synthesis_agent import run_synthesis, SynthesisResult
from rag.indexer import index_chunks
from rag.retriever import retrieve
from config import TOP_K, RERANK_TOP_N


class VELAState(TypedDict, total=False):
    # Input
    video_path: str
    query: str
    video_id: Optional[str]
    skip_processing: bool

    # Agent outputs
    frame_result: Optional[dict]
    vision_result: Optional[dict]
    transcript_result: Optional[dict]
    fusion_result: Optional[dict]
    index_result: Optional[dict]

    # Query outputs
    retrieved_chunks: List[dict]
    synthesis_result: Optional[dict]
    final_answer: str
    citations: List[dict]
    error: Optional[str]


# ── Processing nodes ──────────────────────────────────────────────────────────

def extract_frames_node(state: VELAState) -> VELAState:
    result = run_frame_extraction(state["video_path"])
    return {**state, "frame_result": {
        "video_id": result.video_id,
        "total_frames": result.total_frames,
        "duration_seconds": result.duration_seconds,
        "status": result.status,
        "error": result.error,
        "_frames": [{"frame_path": f.frame_path, "timestamp_sec": f.timestamp_sec, "timestamp_str": f.timestamp_str, "frame_index": f.frame_index, "video_id": f.video_id, "video_path": f.video_path, "extraction_method": f.extraction_method} for f in result.frames],
    }}


def describe_frames_node(state: VELAState) -> VELAState:
    from agents.frame_agent import FrameResult
    frame_data = state.get("frame_result", {})
    raw_frames = frame_data.get("_frames", [])
    frames = [FrameResult(**f) for f in raw_frames]
    video_id = frame_data.get("video_id", "")
    result = run_vision_description(frames, video_id)
    return {**state, "vision_result": {
        "video_id": result.video_id,
        "total_frames": result.total_frames,
        "successful": result.successful,
        "failed": result.failed,
        "model_used": result.model_used,
        "status": result.status,
        "_descriptions": [{"frame_path": d.frame_path, "timestamp_sec": d.timestamp_sec, "timestamp_str": d.timestamp_str, "frame_index": d.frame_index, "video_id": d.video_id, "description": d.description, "model_used": d.model_used, "status": d.status, "error": d.error} for d in result.descriptions],
    }}


def transcribe_node(state: VELAState) -> VELAState:
    video_id = state.get("frame_result", {}).get("video_id", "")
    result = run_transcription(state["video_path"], video_id)
    return {**state, "transcript_result": {
        "video_id": result.video_id,
        "full_text": result.full_text,
        "language": result.language,
        "model_used": result.model_used,
        "status": result.status,
        "error": result.error,
        "_segments": [{"start": s.start, "end": s.end, "text": s.text, "start_str": s.start_str, "end_str": s.end_str} for s in result.segments],
    }}


def fuse_node(state: VELAState) -> VELAState:
    from agents.vision_agent import FrameDescription
    from agents.transcript_agent import TranscriptSegment

    vision_data = state.get("vision_result", {})
    transcript_data = state.get("transcript_result", {})

    # Reconstruct objects
    desc_list = [FrameDescription(**d) for d in vision_data.get("_descriptions", [])]
    vision_obj = VisionResult(
        video_id=vision_data.get("video_id", ""),
        descriptions=desc_list,
        total_frames=vision_data.get("total_frames", 0),
        successful=vision_data.get("successful", 0),
        failed=vision_data.get("failed", 0),
        model_used=vision_data.get("model_used", ""),
        status=vision_data.get("status", "success"),
    )

    transcript_obj = None
    if transcript_data.get("status") == "success":
        seg_list = [TranscriptSegment(**s) for s in transcript_data.get("_segments", [])]
        transcript_obj = TranscriptResult(
            video_id=transcript_data.get("video_id", ""),
            video_path=state.get("video_path", ""),
            segments=seg_list,
            full_text=transcript_data.get("full_text", ""),
            language=transcript_data.get("language", ""),
            model_used=transcript_data.get("model_used", ""),
            status="success",
        )

    result = run_fusion(vision_obj, transcript_obj)
    return {**state, "fusion_result": {
        "video_id": result.video_id,
        "total_chunks": result.total_chunks,
        "status": result.status,
        "error": result.error,
        "_chunks": [{"video_id": c.video_id, "chunk_index": c.chunk_index, "timestamp_sec": c.timestamp_sec, "timestamp_str": c.timestamp_str, "frame_path": c.frame_path, "visual_description": c.visual_description, "transcript_text": c.transcript_text, "fused_text": c.fused_text, "has_visual": c.has_visual, "has_transcript": c.has_transcript} for c in result.chunks],
    }}


def index_node(state: VELAState) -> VELAState:
    from agents.fusion_agent import FusedChunk
    fusion_data = state.get("fusion_result", {})
    chunks = [FusedChunk(**c) for c in fusion_data.get("_chunks", [])]
    result = index_chunks(chunks)
    return {**state, "index_result": result, "video_id": fusion_data.get("video_id", "")}


# ── Query nodes ───────────────────────────────────────────────────────────────

def retrieve_node(state: VELAState) -> VELAState:
    query = state.get("query", "")
    video_id = state.get("video_id")
    chunks = retrieve(query, video_id=video_id, top_k=TOP_K, top_n=RERANK_TOP_N)
    return {**state, "retrieved_chunks": [
        {"fused_text": c.fused_text, "visual_description": c.visual_description, "transcript_text": c.transcript_text, "timestamp_sec": c.timestamp_sec, "timestamp_str": c.timestamp_str, "frame_path": c.frame_path, "video_id": c.video_id, "chunk_index": c.chunk_index, "score": c.score}
        for c in chunks
    ]}


def synthesize_node(state: VELAState) -> VELAState:
    from rag.retriever import RetrievedChunk
    raw_chunks = state.get("retrieved_chunks", [])
    chunks = [RetrievedChunk(**c) for c in raw_chunks]
    result = run_synthesis(state.get("query", ""), chunks)
    return {
        **state,
        "synthesis_result": {"answer": result.answer, "model_used": result.model_used, "status": result.status, "error": result.error, "duration_seconds": result.duration_seconds},
        "final_answer": result.answer,
        "citations": result.citations,
    }


# ── Routing ───────────────────────────────────────────────────────────────────

def route_entry(state: VELAState) -> str:
    return "retrieve" if state.get("skip_processing") else "extract_frames"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(VELAState)
    graph.add_node("extract_frames", extract_frames_node)
    graph.add_node("describe_frames", describe_frames_node)
    graph.add_node("transcribe", transcribe_node)
    graph.add_node("fuse", fuse_node)
    graph.add_node("index", index_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_conditional_entry_point(route_entry, {"extract_frames": "extract_frames", "retrieve": "retrieve"})
    graph.add_edge("extract_frames", "describe_frames")
    graph.add_edge("describe_frames", "transcribe")
    graph.add_edge("transcribe", "fuse")
    graph.add_edge("fuse", "index")
    graph.add_edge("index", END)
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()


_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def process_video(video_path: str) -> VELAState:
    return get_graph().invoke({"video_path": video_path, "skip_processing": False})


def query_video(query: str, video_id: Optional[str] = None) -> VELAState:
    return get_graph().invoke({"query": query, "video_id": video_id, "skip_processing": True})
