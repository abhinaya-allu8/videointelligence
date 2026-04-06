"""
VELA — Video Utilities
Shared helpers for video processing.
"""

import os
import hashlib
from pathlib import Path


def get_video_id(video_path: str) -> str:
    """Generate a stable short ID for a video file based on its path + size."""
    stat = os.stat(video_path)
    raw = f"{video_path}:{stat.st_size}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def get_video_frames_dir(video_path: str, base_dir: str) -> str:
    """Returns the directory where frames for a given video are stored."""
    video_id = get_video_id(video_path)
    frames_dir = Path(base_dir) / video_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    return str(frames_dir)


def format_timestamp(seconds: float) -> str:
    """Converts seconds to HH:MM:SS format."""
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_timestamp(ts: str) -> float:
    """Converts HH:MM:SS or MM:SS string to seconds."""
    parts = ts.strip().split(":")
    parts = [int(p) for p in parts]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    elif len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return float(parts[0])


def get_supported_formats() -> set:
    return {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}


def validate_video(video_path: str) -> None:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if path.suffix.lower() not in get_supported_formats():
        raise ValueError(f"Unsupported format: {path.suffix}. Supported: {get_supported_formats()}")
