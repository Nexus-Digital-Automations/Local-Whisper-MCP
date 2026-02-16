"""Local Whisper MCP server — speech-to-text via whisper.cpp."""

import logging
import sys

from fastmcp import FastMCP

from .config import get_log_level
from .tools import audio_tools, model_tools, transcription_tools

# Configure logging to stderr only — stdout is reserved for MCP stdio transport
logging.basicConfig(
    stream=sys.stderr,
    level=getattr(logging, get_log_level(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


def create_server() -> FastMCP:
    """Create and configure the Local Whisper MCP server."""
    mcp = FastMCP(
        name="Local Whisper",
        instructions=(
            "Local speech-to-text transcription using whisper.cpp. "
            "Transcribe audio files without sending data to external APIs. "
            "Supports MP3, WAV, M4A, FLAC, OGG, and other common formats. "
            "Use transcribe_audio for full transcription with timestamps, "
            "or transcribe_audio_summary for quick plain text. "
            "Use list_models to see available models."
        ),
    )

    transcription_tools.register_tools(mcp)
    model_tools.register_tools(mcp)
    audio_tools.register_tools(mcp)

    tool_count = len(mcp._tool_manager._tools)
    logger.info("Local Whisper MCP server created with %d tools", tool_count)
    return mcp


def main() -> None:
    """Entry point for the Local Whisper MCP server."""
    logger.info("Starting Local Whisper MCP server")
    mcp = create_server()
    mcp.run()


if __name__ == "__main__":
    main()
