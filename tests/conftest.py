"""Shared test fixtures."""

from unittest.mock import patch

import pytest


@pytest.fixture
def mock_models_dir(tmp_path):
    """Create a temporary models directory with fake model files."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Create fake model files
    base_en = models_dir / "ggml-model-whisper-base.en.bin"
    base_en.write_bytes(b"\x00" * 1024)

    small = models_dir / "ggml-model-whisper-small.bin"
    small.write_bytes(b"\x00" * 2048)

    return models_dir


@pytest.fixture
def mock_env(mock_models_dir):
    """Patch environment to use the temporary models directory."""
    with patch.dict(
        "os.environ",
        {
            "WHISPER_MODELS_DIR": str(mock_models_dir),
            "WHISPER_DEFAULT_MODEL": "base.en",
            "WHISPER_N_THREADS": "2",
        },
    ):
        yield
