"""Audio utility tools for the Local Whisper MCP server."""

import logging
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from ..config import SUPPORTED_AUDIO_FORMATS, get_default_model, get_models_dir
from ..utils.audio import is_ffmpeg_available, probe_audio

logger = logging.getLogger(__name__)


def register_tools(mcp: FastMCP) -> None:
    """Register audio utility tools with the MCP server."""

    @mcp.tool()
    def get_audio_info(file_path: str) -> dict:
        """Get metadata about an audio file.

        Uses ffprobe to extract duration, format, sample rate, channels,
        codec, and file size.

        Args:
            file_path: Absolute path to the audio file.

        Returns:
            Dict with file metadata.
        """
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise ToolError(f"File not found: {file_path}")

        if not is_ffmpeg_available():
            raise ToolError(
                "ffprobe is required for audio info. "
                "Install with: brew install ffmpeg"
            )

        try:
            return probe_audio(str(path))
        except (FileNotFoundError, RuntimeError) as e:
            raise ToolError(str(e))

    @mcp.tool()
    def get_server_config() -> dict:
        """Show the current Local Whisper server configuration.

        Returns the models directory, default model, supported audio formats,
        and whether ffmpeg is available.

        Returns:
            Dict with server configuration.
        """
        return {
            "models_directory": str(get_models_dir()),
            "default_model": get_default_model(),
            "supported_formats": sorted(SUPPORTED_AUDIO_FORMATS),
            "ffmpeg_available": is_ffmpeg_available(),
        }
