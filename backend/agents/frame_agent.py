"""
VELA — Frame Extraction Agent
Extracts keyframes from video using two strategies:
  1. Scene-change detection (scenedetect) — captures meaningful transitions
  2. Fixed-rate sampling fallback — 1 frame/sec if scene detection yields too few frames

Each extracted frame is saved as a JPEG with its timestamp encoded in the filename.
Returns a list of FrameResult objects with path + timestamp metadata.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import FRAMES_DIR, FRAME_SAMPLE_RATE, SCENE_THRESHOLD, MAX_FRAMES_PER_VIDEO
from utils.video_utils import (
    get_video_frames_dir,
    format_timestamp,
    validate_video,
    get_video_id,
)


@dataclass
class FrameResult:
    frame_path: str          # absolute path to saved JPEG
    timestamp_sec: float     # timestamp in seconds
    timestamp_str: str       # HH:MM:SS formatted
    frame_index: int         # sequential index
    video_id: str            # unique video identifier
    video_path: str          # source video path
    extraction_method: str   # 'scene' or 'sampled'


@dataclass
class FrameExtractionResult:
    video_path: str
    video_id: str
    frames: List[FrameResult] = field(default_factory=list)
    total_frames: int = 0
    duration_seconds: float = 0.0
    extraction_method: str = "scene"
    status: str = "success"
    error: Optional[str] = None
    processing_time: float = 0.0


def _extract_with_scene_detection(
    video_path: str,
    frames_dir: str,
    video_id: str,
    threshold: float = SCENE_THRESHOLD,
    max_frames: int = MAX_FRAMES_PER_VIDEO,
) -> List[FrameResult]:
    """
    Uses PySceneDetect's ContentDetector to find scene boundaries.
    Saves one frame per detected scene at the scene start timestamp.
    """
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector

        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        scene_manager.detect_scenes(video, show_progress=False)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            return []

        print(f"[FrameAgent] Scene detection found {len(scene_list)} scenes.")

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = []

        for i, (start_time, _) in enumerate(scene_list[:max_frames]):
            timestamp_sec = start_time.get_seconds()
            frame_num = int(timestamp_sec * fps)

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue

            ts_str = format_timestamp(timestamp_sec)
            safe_ts = ts_str.replace(":", "-")
            frame_filename = f"frame_{i:04d}_{safe_ts}.jpg"
            frame_path = os.path.join(frames_dir, frame_filename)

            cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

            frames.append(FrameResult(
                frame_path=frame_path,
                timestamp_sec=timestamp_sec,
                timestamp_str=ts_str,
                frame_index=i,
                video_id=video_id,
                video_path=video_path,
                extraction_method="scene",
            ))

        cap.release()
        return frames

    except Exception as e:
        print(f"[FrameAgent] Scene detection failed: {e}. Falling back to sampling.")
        return []


def _extract_with_sampling(
    video_path: str,
    frames_dir: str,
    video_id: str,
    sample_rate: int = FRAME_SAMPLE_RATE,
    max_frames: int = MAX_FRAMES_PER_VIDEO,
) -> List[FrameResult]:
    """
    Fixed-rate fallback: extracts 1 frame every `sample_rate` seconds.
    More predictable but less semantically meaningful than scene detection.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frame_count / fps

    frames = []
    frame_index = 0
    timestamp_sec = 0.0
    step = sample_rate  # seconds between frames

    print(f"[FrameAgent] Sampling 1 frame every {step}s over {duration:.1f}s video.")

    while timestamp_sec < duration and frame_index < max_frames:
        frame_num = int(timestamp_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            break

        ts_str = format_timestamp(timestamp_sec)
        safe_ts = ts_str.replace(":", "-")
        frame_filename = f"frame_{frame_index:04d}_{safe_ts}.jpg"
        frame_path = os.path.join(frames_dir, frame_filename)

        cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

        frames.append(FrameResult(
            frame_path=frame_path,
            timestamp_sec=timestamp_sec,
            timestamp_str=ts_str,
            frame_index=frame_index,
            video_id=video_id,
            video_path=video_path,
            extraction_method="sampled",
        ))

        frame_index += 1
        timestamp_sec += step

    cap.release()
    return frames


def get_video_duration(video_path: str) -> float:
    """Returns video duration in seconds."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return total_frames / fps


def run_frame_extraction(video_path: str) -> FrameExtractionResult:
    """
    Main entry point for frame extraction.
    Tries scene detection first, falls back to sampling.

    Args:
        video_path: Path to the video file.

    Returns:
        FrameExtractionResult with all extracted frames and metadata.
    """
    start = time.time()

    try:
        validate_video(video_path)
    except Exception as e:
        return FrameExtractionResult(
            video_path=video_path,
            video_id="unknown",
            status="failed",
            error=str(e),
        )

    video_id = get_video_id(video_path)
    frames_dir = get_video_frames_dir(video_path, FRAMES_DIR)
    duration = get_video_duration(video_path)

    print(f"[FrameAgent] Processing: {Path(video_path).name}")
    print(f"[FrameAgent] Duration: {format_timestamp(duration)} | Video ID: {video_id}")

    # Check if already extracted (cache)
    existing = list(Path(frames_dir).glob("*.jpg"))
    if existing:
        print(f"[FrameAgent] Found {len(existing)} cached frames. Skipping extraction.")
        frames = []
        for i, fp in enumerate(sorted(existing)):
            # Parse timestamp from filename e.g. frame_0001_00-01-23.jpg
            parts = fp.stem.split("_")
            try:
                ts_safe = "_".join(parts[2:])  # 00-01-23
                ts_str = ts_safe.replace("-", ":")
                from utils.video_utils import parse_timestamp
                ts_sec = parse_timestamp(ts_str)
            except Exception:
                ts_sec = float(i)
                ts_str = format_timestamp(ts_sec)

            frames.append(FrameResult(
                frame_path=str(fp),
                timestamp_sec=ts_sec,
                timestamp_str=ts_str,
                frame_index=i,
                video_id=video_id,
                video_path=video_path,
                extraction_method="cached",
            ))

        return FrameExtractionResult(
            video_path=video_path,
            video_id=video_id,
            frames=sorted(frames, key=lambda f: f.timestamp_sec),
            total_frames=len(frames),
            duration_seconds=duration,
            extraction_method="cached",
            status="success",
            processing_time=round(time.time() - start, 2),
        )

    # Try scene detection first
    frames = _extract_with_scene_detection(
        video_path, frames_dir, video_id,
        threshold=SCENE_THRESHOLD,
        max_frames=MAX_FRAMES_PER_VIDEO,
    )
    method = "scene"

    # Fall back to sampling if scene detection yields fewer than 3 frames
    if len(frames) < 3:
        print(f"[FrameAgent] Scene detection insufficient ({len(frames)} frames). Using sampling.")
        frames = _extract_with_sampling(
            video_path, frames_dir, video_id,
            sample_rate=FRAME_SAMPLE_RATE,
            max_frames=MAX_FRAMES_PER_VIDEO,
        )
        method = "sampled"

    print(f"[FrameAgent] Extracted {len(frames)} frames using {method} strategy.")

    return FrameExtractionResult(
        video_path=video_path,
        video_id=video_id,
        frames=frames,
        total_frames=len(frames),
        duration_seconds=duration,
        extraction_method=method,
        status="success" if frames else "empty",
        error=None if frames else "No frames could be extracted.",
        processing_time=round(time.time() - start, 2),
    )
