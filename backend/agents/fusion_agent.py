"""
VELA — Fusion Agent
Merges frame visual descriptions with transcript text into unified,
timestamped chunks ready for embedding and indexing.

Each chunk combines:
- Visual description of the frame at timestamp T
- Transcript text spoken within a window around T
- Rich metadata (timestamp, frame path, video_id)
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

from agents.vision_agent import VisionResult, FrameDescription
from agents.transcript_agent import TranscriptResult


@dataclass
class FusedChunk:
    video_id: str
    chunk_index: int
    timestamp_sec: float
    timestamp_str: str
    frame_path: str
    visual_description: str
    transcript_text: str
    fused_text: str          # combined text for embedding
    has_visual: bool
    has_transcript: bool


@dataclass
class FusionResult:
    video_id: str
    chunks: List[FusedChunk] = field(default_factory=list)
    total_chunks: int = 0
    processing_time: float = 0.0
    status: str = "success"
    error: Optional[str] = None


def _get_transcript_window(
    transcript: TranscriptResult,
    timestamp_sec: float,
    window: float = 15.0,
) -> str:
    """
    Returns transcript text within ±window seconds of a given timestamp.
    """
    if not transcript or transcript.status != "success":
        return ""

    matching = []
    for seg in transcript.segments:
        seg_mid = (seg.start + seg.end) / 2
        if abs(seg_mid - timestamp_sec) <= window:
            matching.append(seg.text)

    return " ".join(matching).strip()


def _build_fused_text(
    visual_desc: str,
    transcript_text: str,
    timestamp_str: str,
) -> str:
    """
    Builds a unified text chunk combining visual + transcript information.
    The format is designed for high retrieval quality.
    """
    parts = [f"[Timestamp: {timestamp_str}]"]

    if visual_desc:
        parts.append(f"Visual: {visual_desc}")

    if transcript_text:
        parts.append(f"Audio/Speech: {transcript_text}")

    if not visual_desc and not transcript_text:
        parts.append("No content extracted for this segment.")

    return "\n\n".join(parts)


def run_fusion(
    vision_result: VisionResult,
    transcript_result: Optional[TranscriptResult],
    transcript_window: float = 15.0,
) -> FusionResult:
    """
    Fuses frame descriptions and transcript segments into unified chunks.

    Args:
        vision_result: Output from VisionAgent.
        transcript_result: Output from TranscriptAgent (optional).
        transcript_window: Seconds around each frame to include transcript.

    Returns:
        FusionResult with all fused chunks ready for indexing.
    """
    start = time.time()

    if not vision_result or vision_result.status == "failed":
        return FusionResult(
            video_id=vision_result.video_id if vision_result else "unknown",
            status="failed",
            error="Vision result is missing or failed.",
        )

    chunks = []

    for i, desc in enumerate(vision_result.descriptions):
        if desc.status != "success":
            continue

        # Get transcript text around this frame's timestamp
        transcript_text = ""
        if transcript_result and transcript_result.status == "success":
            transcript_text = _get_transcript_window(
                transcript_result,
                desc.timestamp_sec,
                window=transcript_window,
            )

        fused_text = _build_fused_text(
            visual_desc=desc.description,
            transcript_text=transcript_text,
            timestamp_str=desc.timestamp_str,
        )

        chunks.append(FusedChunk(
            video_id=desc.video_id,
            chunk_index=i,
            timestamp_sec=desc.timestamp_sec,
            timestamp_str=desc.timestamp_str,
            frame_path=desc.frame_path,
            visual_description=desc.description,
            transcript_text=transcript_text,
            fused_text=fused_text,
            has_visual=bool(desc.description),
            has_transcript=bool(transcript_text),
        ))

    print(f"[FusionAgent] Created {len(chunks)} fused chunks.")

    return FusionResult(
        video_id=vision_result.video_id,
        chunks=chunks,
        total_chunks=len(chunks),
        processing_time=round(time.time() - start, 2),
        status="success" if chunks else "empty",
        error=None if chunks else "No chunks produced.",
    )
