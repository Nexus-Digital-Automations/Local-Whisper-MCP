"""Whisper.cpp wrapper using pywhispercpp with model caching."""

import logging
from pathlib import Path

from pywhispercpp.model import Model

from ..config import get_n_threads

logger = logging.getLogger(__name__)

# Module-level model cache to avoid reloading large models
_model_cache: dict[str, Model] = {}


def get_model(model_path: str) -> Model:
    """Load a whisper model, using cache if already loaded.

    Args:
        model_path: Absolute path to the GGML model file.

    Returns:
        A pywhispercpp Model instance.
    """
    if model_path in _model_cache:
        logger.debug("Using cached model: %s", model_path)
        return _model_cache[model_path]

    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Loading whisper model: %s", model_path)
    model = Model(
        model_path,
        n_threads=get_n_threads(),
        print_realtime=False,
        print_progress=False,
    )
    _model_cache[model_path] = model
    logger.info("Model loaded successfully")
    return model


def transcribe(
    audio_path: str,
    model_path: str,
    language: str | None = None,
    translate: bool = False,
) -> list[dict]:
    """Transcribe an audio file using whisper.cpp.

    The audio file must be 16kHz mono WAV. Use utils.audio.convert_to_wav()
    to convert other formats first.

    Args:
        audio_path: Path to the WAV audio file.
        model_path: Absolute path to the GGML model file.
        language: Language code (e.g. "en"). None for auto-detect.
        translate: If True, translate to English.

    Returns:
        List of segment dicts with keys: t0, t1, text, probability.
        Times are in milliseconds.
    """
    model = get_model(model_path)

    kwargs: dict = {}
    if language is not None:
        kwargs["language"] = language
    if translate:
        kwargs["translate"] = True

    logger.info("Transcribing: %s", audio_path)
    segments = model.transcribe(audio_path, **kwargs)

    results = []
    for seg in segments:
        results.append({
            "t0": seg.t0,
            "t1": seg.t1,
            "text": seg.text.strip(),
        })

    logger.info("Transcription complete: %d segments", len(results))
    return results


def clear_cache() -> None:
    """Clear the model cache to free memory."""
    _model_cache.clear()
    logger.info("Model cache cleared")
