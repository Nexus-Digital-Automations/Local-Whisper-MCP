"""Audio file utilities using ffprobe and ffmpeg."""

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

FFPROBE_TIMEOUT = 30
FFMPEG_TIMEOUT = 300


def is_ffmpeg_available() -> bool:
    """Check if ffmpeg and ffprobe are available on PATH."""
    return (
        shutil.which("ffmpeg") is not None
        and shutil.which("ffprobe") is not None
    )


def probe_audio(file_path: str) -> dict:
    """Get audio file metadata via ffprobe.

    Returns dict with: format, duration_seconds, sample_rate, channels,
    codec, size_mb.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffprobe timed out after {FFPROBE_TIMEOUT}s")
    except FileNotFoundError:
        raise RuntimeError("ffprobe not found — install ffmpeg")

    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")

    data = json.loads(result.stdout)

    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0))
    size_bytes = int(fmt.get("size", 0))

    # Find the first audio stream
    audio_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "audio":
            audio_stream = stream
            break

    if audio_stream is None:
        raise RuntimeError(f"No audio stream found in {file_path}")

    return {
        "file_path": str(path.resolve()),
        "format": fmt.get("format_name", "unknown"),
        "duration_seconds": round(duration, 2),
        "sample_rate": int(audio_stream.get("sample_rate", 0)),
        "channels": int(audio_stream.get("channels", 0)),
        "codec": audio_stream.get("codec_name", "unknown"),
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }


def convert_to_wav(input_path: str, output_path: str | None = None) -> str:
    """Convert audio to 16kHz mono PCM WAV for whisper.

    If output_path is None, creates a temp file. Returns the output path.
    """
    inp = Path(input_path)
    if not inp.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".whisper.wav")
        # Close the fd; ffmpeg will write to the path
        import os
        os.close(fd)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(inp),
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        "-f", "wav",
        output_path,
    ]

    logger.info("Converting %s → 16kHz WAV", inp.name)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg conversion timed out after {FFMPEG_TIMEOUT}s")
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found — install ffmpeg")

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr.strip()}")

    logger.info("Conversion complete: %s", output_path)
    return output_path
