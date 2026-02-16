"""Model management tools for the Local Whisper MCP server."""

import logging

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from ..config import (
    discover_models,
    get_default_model,
    get_models_dir,
    is_english_only,
    resolve_model_path,
)

logger = logging.getLogger(__name__)

# Session-level default model override (mutable container for closure access)
_session_state: dict[str, str | None] = {"default": None}


def _get_effective_default() -> str:
    """Return the session override or configured default."""
    override = _session_state["default"]
    return override if override is not None else get_default_model()


def register_tools(mcp: FastMCP) -> None:
    """Register model management tools with the MCP server."""

    @mcp.tool()
    def list_models() -> dict:
        """List all available Whisper models.

        Scans the models directory for GGML whisper model files and
        returns their names, sizes, and which is the current default.

        Returns:
            Dict with models list, default model name, and models directory.
        """
        models_dir = get_models_dir()
        discovered = discover_models()
        default = _get_effective_default()

        models = []
        for name, path in discovered.items():
            size_mb = round(path.stat().st_size / (1024 * 1024), 1)
            models.append({
                "name": name,
                "path": str(path),
                "size_mb": size_mb,
                "is_english_only": is_english_only(name),
                "is_default": name == default,
            })

        return {
            "models": models,
            "default_model": default,
            "models_directory": str(models_dir),
        }

    @mcp.tool()
    def set_default_model(model: str) -> dict:
        """Change the default Whisper model for this session.

        The change persists for the lifetime of the server process.

        Args:
            model: Model name (e.g. "base.en", "small") or absolute path.

        Returns:
            Dict with success status, previous and new default.
        """
        # Verify the model exists
        model_path = resolve_model_path(model)
        if model_path is None:
            raise ToolError(
                f"Model not found: {model}. "
                "Use list_models to see available models."
            )

        previous = _get_effective_default()
        _session_state["default"] = model
        logger.info("Default model changed: %s → %s", previous, model)

        return {
            "success": True,
            "previous_default": previous,
            "new_default": model,
        }

    @mcp.tool()
    def get_model_info(model: str) -> dict:
        """Get detailed information about a specific Whisper model.

        Args:
            model: Model name (e.g. "base.en", "small") or absolute path.

        Returns:
            Dict with model name, path, size, and language capability.
        """
        model_path = resolve_model_path(model)
        if model_path is None:
            raise ToolError(
                f"Model not found: {model}. "
                "Use list_models to see available models."
            )

        size_mb = round(model_path.stat().st_size / (1024 * 1024), 1)

        return {
            "name": model,
            "path": str(model_path),
            "size_mb": size_mb,
            "is_english_only": is_english_only(model),
        }
