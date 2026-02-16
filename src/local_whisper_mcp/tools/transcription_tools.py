"""Transcription tools for the Local Whisper MCP server."""

import logging
import os
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from ..config import (
    SUPPORTED_AUDIO_FORMATS,
    get_default_model,
    resolve_model_path,
)
from ..utils.audio import convert_to_wav, is_ffmpeg_available
from ..utils.whisper import transcribe

logger = logging.getLogger(__name__)


def _format_timestamp(ms: int) -> str:
    """Format milliseconds as HH:MM:SS.mmm."""
    total_seconds = ms // 1000
    millis = ms % 1000
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def register_tools(mcp: FastMCP) -> None:
    """Register transcription tools with the MCP server."""

    @mcp.tool()
    def transcribe_audio(
        file_path: str,
        model: str | None = None,
        language: str | None = None,
        translate: bool = False,
        include_timestamps: bool = True,
    ) -> dict:
        """Transcribe an audio file to text using local Whisper.

        Supports MP3, WAV, M4A, OGG, FLAC, AAC, and other common formats.
        Audio is automatically converted to the required format.

        Args:
            file_path: Absolute path to the audio file.
            model: Model name (e.g. "base.en", "small"). Default if omitted.
            language: Language code (e.g. "en", "es"). Auto-detects if omitted.
            translate: If True, translate non-English audio to English.
            include_timestamps: Include start/end timestamps per segment.

        Returns:
            Dict with text, segments, duration, model used, and language.
        """
        # Validate file exists
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise ToolError(f"File not found: {file_path}")

        # Validate format
        if path.suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
            raise ToolError(
                f"Unsupported format: {path.suffix}. "
                f"Supported: {', '.join(sorted(SUPPORTED_AUDIO_FORMATS))}"
            )

        # Resolve model
        model_name = model or get_default_model()
        model_path = resolve_model_path(model_name)
        if model_path is None:
            raise ToolError(
                f"Model not found: {model_name}. "
                "Use list_models to see available models."
            )

        # Convert to WAV if needed
        wav_path = None
        audio_file = str(path)
        needs_conversion = path.suffix.lower() != ".wav"

        if needs_conversion:
            if not is_ffmpeg_available():
                raise ToolError(
                    "ffmpeg is required to convert non-WAV files. "
                    "Install with: brew install ffmpeg"
                )
            try:
                wav_path = convert_to_wav(str(path))
                audio_file = wav_path
            except RuntimeError as e:
                raise ToolError(f"Audio conversion failed: {e}")

        try:
            # Transcribe
            segments = transcribe(
                audio_path=audio_file,
                model_path=str(model_path),
                language=language,
                translate=translate,
            )

            # Build full text
            full_text = " ".join(seg["text"] for seg in segments if seg["text"])

            # Build response segments
            result_segments = []
            for seg in segments:
                entry: dict = {}
                if include_timestamps:
                    entry["start"] = _format_timestamp(seg["t0"])
                    entry["end"] = _format_timestamp(seg["t1"])
                entry["text"] = seg["text"]
                result_segments.append(entry)

            # Estimate duration from last segment
            duration = 0.0
            if segments:
                duration = round(segments[-1]["t1"] / 1000, 2)

            return {
                "text": full_text,
                "segments": result_segments,
                "duration_seconds": duration,
                "model_used": model_name,
                "language": language or "auto",
            }

        except Exception as e:
            logger.exception("Transcription failed")
            raise ToolError(f"Transcription failed: {e}")

        finally:
            # Clean up temp WAV
            if wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                    logger.debug("Cleaned up temp file: %s", wav_path)
                except OSError:
                    logger.warning("Failed to clean up: %s", wav_path)

    @mcp.tool()
    def transcribe_audio_summary(
        file_path: str,
        model: str | None = None,
        language: str | None = None,
    ) -> str:
        """Quick plain-text transcription of an audio file.

        Returns just the transcribed text without timestamps or metadata.
        Useful for getting a quick summary of audio content.

        Args:
            file_path: Absolute path to the audio file.
            model: Whisper model name. Uses default if omitted.
            language: Language code. Auto-detects if omitted.

        Returns:
            Plain text transcription.
        """
        result = transcribe_audio(
            file_path=file_path,
            model=model,
            language=language,
            translate=False,
            include_timestamps=False,
        )
        return result["text"]
