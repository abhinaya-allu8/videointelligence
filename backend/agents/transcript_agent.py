"""
VELA — Transcript Agent
Transcribes video audio using OpenAI Whisper.
Returns word-level and segment-level timestamps for alignment with frames.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import WHISPER_MODEL
from utils.video_utils import format_timestamp


@dataclass
class TranscriptSegment:
    start: float       # start time in seconds
    end: float         # end time in seconds
    text: str          # transcribed text
    start_str: str     # formatted start timestamp
    end_str: str       # formatted end timestamp


@dataclass
class TranscriptResult:
    video_id: str
    video_path: str
    segments: List[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""
    language: str = ""
    model_used: str = ""
    processing_time: float = 0.0
    status: str = "success"
    error: Optional[str] = None

    def get_text_at(self, timestamp_sec: float, window: float = 10.0) -> str:
        """
        Returns transcript text within a time window around a given timestamp.
        Useful for aligning transcript with frame descriptions.
        """
        matching = [
            seg.text
            for seg in self.segments
            if abs(seg.start - timestamp_sec) <= window or
               (seg.start <= timestamp_sec <= seg.end)
        ]
        return " ".join(matching).strip()


def _extract_audio(video_path: str) -> str:
    """
    Extracts audio from video to a temp WAV file using ffmpeg.
    Returns path to the extracted audio file.
    """
    import subprocess
    import tempfile

    audio_path = tempfile.mktemp(suffix=".wav")

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # WAV format
        "-ar", "16000",           # 16kHz for Whisper
        "-ac", "1",               # mono
        audio_path,
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr.decode()}")

    return audio_path


def run_transcription(video_path: str, video_id: str) -> TranscriptResult:
    """
    Transcribes the audio track of a video using Whisper.

    Steps:
        1. Extract audio via ffmpeg
        2. Run Whisper transcription with segment timestamps
        3. Return structured TranscriptResult

    Args:
        video_path: Path to the video file.
        video_id: Unique identifier for the video.

    Returns:
        TranscriptResult with segments, full text, and metadata.
    """
    start = time.time()

    try:
        import whisper

        print(f"[TranscriptAgent] Loading Whisper model: {WHISPER_MODEL}")
        model = whisper.load_model(WHISPER_MODEL)

        print(f"[TranscriptAgent] Extracting audio from: {Path(video_path).name}")
        audio_path = _extract_audio(video_path)

        print(f"[TranscriptAgent] Transcribing...")
        result = model.transcribe(
            audio_path,
            verbose=False,
            word_timestamps=False,  # segment-level is enough
            task="transcribe",
        )

        # Clean up temp audio
        try:
            os.unlink(audio_path)
        except Exception:
            pass

        segments = []
        for seg in result.get("segments", []):
            segments.append(TranscriptSegment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
                start_str=format_timestamp(seg["start"]),
                end_str=format_timestamp(seg["end"]),
            ))

        full_text = result.get("text", "").strip()
        language = result.get("language", "unknown")

        print(f"[TranscriptAgent] Transcribed {len(segments)} segments | Language: {language}")

        return TranscriptResult(
            video_id=video_id,
            video_path=video_path,
            segments=segments,
            full_text=full_text,
            language=language,
            model_used=f"whisper-{WHISPER_MODEL}",
            processing_time=round(time.time() - start, 2),
            status="success",
        )

    except Exception as e:
        return TranscriptResult(
            video_id=video_id,
            video_path=video_path,
            status="failed",
            error=str(e),
            model_used=f"whisper-{WHISPER_MODEL}",
            processing_time=round(time.time() - start, 2),
        )
