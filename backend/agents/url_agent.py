"""
VELA — URL Agent
Downloads videos from YouTube, Vimeo, Twitter/X, Instagram, TikTok,
and 1000+ other sites using yt-dlp.

Returns a local file path ready for the frame extraction pipeline.
"""

import os
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


@dataclass
class URLDownloadResult:
    url: str
    local_path: str          # path to downloaded video file
    title: str               # video title from metadata
    duration_seconds: float  # video duration
    uploader: str            # channel/uploader name
    platform: str            # youtube, vimeo, etc.
    resolution: str          # e.g. 720p
    status: str              # success | failed
    error: Optional[str] = None
    processing_time: float = 0.0


def download_video(
    url: str,
    output_dir: Optional[str] = None,
    max_duration_minutes: int = 60,
    resolution: str = "720",
) -> URLDownloadResult:
    """
    Downloads a video from any yt-dlp supported URL.

    Args:
        url: Video URL (YouTube, Vimeo, Twitter, etc.)
        output_dir: Directory to save the video. Uses tempdir if None.
        max_duration_minutes: Reject videos longer than this.
        resolution: Target resolution height (e.g. '720', '480', '1080').

    Returns:
        URLDownloadResult with local path and metadata.
    """
    start = time.time()

    try:
        import yt_dlp
    except ImportError:
        return URLDownloadResult(
            url=url, local_path="", title="", duration_seconds=0,
            uploader="", platform="", resolution="",
            status="failed", error="yt-dlp not installed. Run: pip install yt-dlp",
        )

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="vela_download_")
    else:
        os.makedirs(output_dir, exist_ok=True)

    output_template = os.path.join(output_dir, "%(id)s.%(ext)s")

    ydl_opts = {
        "format": f"bestvideo[height<={resolution}][ext=mp4]+bestaudio[ext=m4a]/best[height<={resolution}][ext=mp4]/best[ext=mp4]/best",
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
        "noplaylist": True,              # single video only, no playlists
        "extractor_retries": 3,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # First extract info to check duration
            print(f"[URLAgent] Fetching metadata: {url}")
            info = ydl.extract_info(url, download=False)

            if not info:
                return URLDownloadResult(
                    url=url, local_path="", title="", duration_seconds=0,
                    uploader="", platform="", resolution="",
                    status="failed", error="Could not extract video info.",
                )

            duration_sec = info.get("duration", 0) or 0
            title = info.get("title", "Unknown")
            uploader = info.get("uploader", "Unknown")
            platform = info.get("extractor_key", "unknown").lower()

            # Duration gate
            if duration_sec > max_duration_minutes * 60:
                return URLDownloadResult(
                    url=url, local_path="", title=title, duration_seconds=duration_sec,
                    uploader=uploader, platform=platform, resolution="",
                    status="failed",
                    error=f"Video too long: {duration_sec/60:.1f} min (max {max_duration_minutes} min). "
                          f"Download and trim manually, or increase max_duration_minutes.",
                )

            print(f"[URLAgent] Downloading: '{title}' ({duration_sec/60:.1f} min) from {platform}")

            # Download
            info = ydl.extract_info(url, download=True)
            video_id = info.get("id", "unknown")
            ext = info.get("ext", "mp4")

            # Find the downloaded file
            expected_path = os.path.join(output_dir, f"{video_id}.{ext}")
            if not os.path.exists(expected_path):
                # Try to find any mp4 in the output dir
                mp4_files = list(Path(output_dir).glob("*.mp4"))
                if mp4_files:
                    expected_path = str(mp4_files[0])
                else:
                    return URLDownloadResult(
                        url=url, local_path="", title=title, duration_seconds=duration_sec,
                        uploader=uploader, platform=platform, resolution=resolution,
                        status="failed", error="Downloaded file not found.",
                    )

            actual_resolution = f"{info.get('height', resolution)}p"
            print(f"[URLAgent] Downloaded: {expected_path} ({actual_resolution})")

            return URLDownloadResult(
                url=url,
                local_path=expected_path,
                title=title,
                duration_seconds=duration_sec,
                uploader=uploader,
                platform=platform,
                resolution=actual_resolution,
                status="success",
                processing_time=round(time.time() - start, 2),
            )

    except Exception as e:
        error_msg = str(e)
        # Make common errors more readable
        if "Video unavailable" in error_msg:
            error_msg = "Video is unavailable or private."
        elif "Sign in" in error_msg:
            error_msg = "Video requires authentication (age-restricted or private)."
        elif "copyright" in error_msg.lower():
            error_msg = "Video is blocked due to copyright restrictions."

        return URLDownloadResult(
            url=url, local_path="", title="", duration_seconds=0,
            uploader="", platform="", resolution="",
            status="failed", error=error_msg,
            processing_time=round(time.time() - start, 2),
        )


def get_video_info(url: str) -> dict:
    """
    Fetches video metadata without downloading.
    Useful for previewing title, duration before committing to download.
    """
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "title": info.get("title", "Unknown"),
                "duration_seconds": info.get("duration", 0),
                "uploader": info.get("uploader", "Unknown"),
                "platform": info.get("extractor_key", "unknown").lower(),
                "thumbnail": info.get("thumbnail", ""),
                "view_count": info.get("view_count", 0),
                "description": (info.get("description", "") or "")[:500],
                "status": "success",
            }
    except Exception as e:
        return {"status": "failed", "error": str(e)}
