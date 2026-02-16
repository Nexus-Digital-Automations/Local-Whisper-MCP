"""Configuration management via environment variables."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = os.path.expanduser(
    "~/Library/Application Support/MacWhisper/models"
)
DEFAULT_MODEL = "base.en"
DEFAULT_N_THREADS = 4
DEFAULT_LOG_LEVEL = "INFO"

KNOWN_MODELS: dict[str, str] = {
    "tiny": "ggml-model-whisper-tiny.bin",
    "tiny.en": "ggml-model-whisper-tiny.en.bin",
    "base": "ggml-model-whisper-base.bin",
    "base.en": "ggml-model-whisper-base.en.bin",
    "small": "ggml-model-whisper-small.bin",
    "small.en": "ggml-model-whisper-small.en.bin",
    "medium": "ggml-model-whisper-medium.bin",
    "medium.en": "ggml-model-whisper-medium.en.bin",
    "large": "ggml-model-whisper-large.bin",
    "large-v2": "ggml-model-whisper-large-v2.bin",
    "large-v3": "ggml-model-whisper-large-v3.bin",
    "large-v3-turbo": "ggml-model-whisper-large-v3-turbo.bin",
}

SUPPORTED_AUDIO_FORMATS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".flac",
    ".aac",
    ".wma",
    ".opus",
    ".webm",
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
}

ENGLISH_ONLY_SUFFIXES = {".en"}


def get_models_dir() -> Path:
    """Return the configured models directory."""
    raw = os.environ.get("WHISPER_MODELS_DIR", DEFAULT_MODELS_DIR)
    return Path(raw).expanduser()


def get_default_model() -> str:
    """Return the configured default model name."""
    return os.environ.get("WHISPER_DEFAULT_MODEL", DEFAULT_MODEL)


def get_n_threads() -> int:
    """Return the configured thread count."""
    raw = os.environ.get("WHISPER_N_THREADS", str(DEFAULT_N_THREADS))
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Invalid WHISPER_N_THREADS=%r, using default %d",
            raw, DEFAULT_N_THREADS,
        )
        return DEFAULT_N_THREADS


def get_log_level() -> str:
    """Return the configured log level."""
    return os.environ.get("WHISPER_LOG_LEVEL", DEFAULT_LOG_LEVEL).upper()


def resolve_model_path(model: str) -> Path | None:
    """Resolve a model name or path to its file path.

    Accepts:
      - An absolute path to a .bin file
      - A known model name (e.g. "base.en")
      - A filename in the models directory
    """
    # Absolute path
    if os.path.isabs(model):
        p = Path(model)
        return p if p.is_file() else None

    models_dir = get_models_dir()

    # Known model name
    if model in KNOWN_MODELS:
        p = models_dir / KNOWN_MODELS[model]
        if p.is_file():
            return p

    # Try as direct filename
    p = models_dir / model
    if p.is_file():
        return p

    # Try with ggml prefix
    p = models_dir / f"ggml-model-whisper-{model}.bin"
    if p.is_file():
        return p

    return None


def is_english_only(model_name: str) -> bool:
    """Check if a model is English-only based on its name."""
    return any(model_name.endswith(suffix) for suffix in ENGLISH_ONLY_SUFFIXES)


def discover_models() -> dict[str, Path]:
    """Discover all GGML whisper models in the models directory."""
    models_dir = get_models_dir()
    if not models_dir.is_dir():
        logger.warning("Models directory not found: %s", models_dir)
        return {}

    found: dict[str, Path] = {}

    for path in sorted(models_dir.glob("ggml-*.bin")):
        # Derive a friendly name from the filename
        name = path.stem
        # Strip common prefixes
        for prefix in ("ggml-model-whisper-", "ggml-"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        found[name] = path

    return found
