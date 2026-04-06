"""
VELA — Vision Description Agent
Describes each extracted keyframe using a vision-capable LLM.
Supports GPT-4o vision (OpenAI) and LLaVA (Ollama) via litellm BYOK.

Each frame gets a rich natural-language description including:
- Scene content (what is visible)
- People and actions
- Text/slides/diagrams if present
- Mood and setting
"""

import base64
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import litellm

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import get_vision_model_string, get_vision_kwargs, VISION_PROVIDER
from agents.frame_agent import FrameResult

litellm.set_verbose = False


VISION_PROMPT = """Analyze this video frame and provide a detailed, structured description.

Include:
1. **Scene**: What environment or setting is shown?
2. **Content**: What is the main subject or action happening?
3. **Text/Slides**: If any text, slides, diagrams, charts, or code is visible, transcribe or describe them precisely.
4. **People**: How many people are present and what are they doing?
5. **Objects**: Key objects, tools, or items visible.
6. **Mood/Context**: Overall tone and context of the scene.

Be specific and descriptive. If this appears to be a presentation, lecture, or tutorial, focus on the information content being conveyed. Do not mention that this is a video frame.
"""


@dataclass
class FrameDescription:
    frame_path: str
    timestamp_sec: float
    timestamp_str: str
    frame_index: int
    video_id: str
    description: str
    model_used: str
    status: str          # success | failed
    error: Optional[str] = None


@dataclass
class VisionResult:
    video_id: str
    descriptions: List[FrameDescription] = field(default_factory=list)
    total_frames: int = 0
    successful: int = 0
    failed: int = 0
    model_used: str = ""
    processing_time: float = 0.0
    status: str = "success"
    error: Optional[str] = None


def _encode_image_base64(image_path: str) -> str:
    """Encodes image file to base64 string for API submission."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _describe_frame_openai(
    frame_path: str,
    model: str,
    api_key: str,
) -> str:
    """Calls OpenAI vision API (GPT-4o) to describe a frame."""
    image_data = _encode_image_base64(frame_path)

    response = litellm.completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}",
                            "detail": "high",
                        },
                    },
                    {"type": "text", "text": VISION_PROMPT},
                ],
            }
        ],
        max_tokens=500,
        temperature=0.1,
        api_key=api_key,
    )
    return response.choices[0].message.content.strip()


def _describe_frame_ollama(
    frame_path: str,
    model: str,
    api_base: str,
) -> str:
    """Calls Ollama vision model (LLaVA) to describe a frame."""
    image_data = _encode_image_base64(frame_path)

    response = litellm.completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}",
                        },
                    },
                    {"type": "text", "text": VISION_PROMPT},
                ],
            }
        ],
        max_tokens=500,
        temperature=0.1,
        api_base=api_base,
    )
    return response.choices[0].message.content.strip()


def describe_frame(frame: FrameResult) -> FrameDescription:
    """
    Describes a single frame using the configured vision LLM.

    Args:
        frame: FrameResult with path and timestamp metadata.

    Returns:
        FrameDescription with natural language description.
    """
    model = get_vision_model_string()
    kwargs = get_vision_kwargs()

    try:
        if VISION_PROVIDER == "openai":
            description = _describe_frame_openai(
                frame.frame_path,
                model=model,
                api_key=kwargs.get("api_key", ""),
            )
        elif VISION_PROVIDER == "ollama":
            description = _describe_frame_ollama(
                frame.frame_path,
                model=model,
                api_base=kwargs.get("api_base", "http://localhost:11434"),
            )
        else:
            raise ValueError(f"Unsupported VISION_PROVIDER: {VISION_PROVIDER}")

        return FrameDescription(
            frame_path=frame.frame_path,
            timestamp_sec=frame.timestamp_sec,
            timestamp_str=frame.timestamp_str,
            frame_index=frame.frame_index,
            video_id=frame.video_id,
            description=description,
            model_used=model,
            status="success",
        )

    except Exception as e:
        return FrameDescription(
            frame_path=frame.frame_path,
            timestamp_sec=frame.timestamp_sec,
            timestamp_str=frame.timestamp_str,
            frame_index=frame.frame_index,
            video_id=frame.video_id,
            description="",
            model_used=model,
            status="failed",
            error=str(e),
        )


def run_vision_description(
    frames: List[FrameResult],
    video_id: str,
    max_frames: Optional[int] = None,
) -> VisionResult:
    """
    Describes all extracted frames sequentially.
    Skips failed frames and continues processing.

    Args:
        frames: List of FrameResult from FrameExtractionAgent.
        video_id: Unique video identifier.
        max_frames: Optional cap on number of frames to describe.

    Returns:
        VisionResult with all descriptions.
    """
    start = time.time()
    model = get_vision_model_string()

    if max_frames:
        frames = frames[:max_frames]

    print(f"[VisionAgent] Describing {len(frames)} frames using {model}...")

    descriptions = []
    successful = 0
    failed = 0

    for i, frame in enumerate(frames):
        print(f"[VisionAgent] Frame {i+1}/{len(frames)} @ {frame.timestamp_str}...")
        desc = describe_frame(frame)
        descriptions.append(desc)

        if desc.status == "success":
            successful += 1
        else:
            failed += 1
            print(f"[VisionAgent] Failed frame {i}: {desc.error}")

    print(f"[VisionAgent] Done: {successful} success, {failed} failed.")

    return VisionResult(
        video_id=video_id,
        descriptions=descriptions,
        total_frames=len(frames),
        successful=successful,
        failed=failed,
        model_used=model,
        processing_time=round(time.time() - start, 2),
        status="success" if successful > 0 else "failed",
        error=None if successful > 0 else "All frame descriptions failed.",
    )
