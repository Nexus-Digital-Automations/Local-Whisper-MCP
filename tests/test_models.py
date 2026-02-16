"""Tests for model management and configuration."""

from unittest.mock import patch

from local_whisper_mcp.config import (
    discover_models,
    get_default_model,
    get_models_dir,
    get_n_threads,
    is_english_only,
    resolve_model_path,
)


class TestConfig:
    def test_get_models_dir_default(self):
        with patch.dict("os.environ", {}, clear=True):
            result = get_models_dir()
            assert "MacWhisper" in str(result)

    def test_get_models_dir_env(self, tmp_path):
        with patch.dict("os.environ", {"WHISPER_MODELS_DIR": str(tmp_path)}):
            assert get_models_dir() == tmp_path

    def test_get_default_model_default(self):
        with patch.dict("os.environ", {}, clear=True):
            assert get_default_model() == "base.en"

    def test_get_default_model_env(self):
        with patch.dict("os.environ", {"WHISPER_DEFAULT_MODEL": "small"}):
            assert get_default_model() == "small"

    def test_get_n_threads_default(self):
        with patch.dict("os.environ", {}, clear=True):
            assert get_n_threads() == 4

    def test_get_n_threads_env(self):
        with patch.dict("os.environ", {"WHISPER_N_THREADS": "8"}):
            assert get_n_threads() == 8

    def test_get_n_threads_invalid(self):
        with patch.dict("os.environ", {"WHISPER_N_THREADS": "abc"}):
            assert get_n_threads() == 4

    def test_is_english_only(self):
        assert is_english_only("base.en") is True
        assert is_english_only("small.en") is True
        assert is_english_only("small") is False
        assert is_english_only("large-v3") is False


class TestResolveModelPath:
    def test_known_model(self, mock_env, mock_models_dir):
        result = resolve_model_path("base.en")
        assert result is not None
        assert result.name == "ggml-model-whisper-base.en.bin"

    def test_unknown_model(self, mock_env):
        result = resolve_model_path("nonexistent")
        assert result is None

    def test_absolute_path(self, tmp_path):
        model_file = tmp_path / "my-model.bin"
        model_file.write_bytes(b"\x00")
        result = resolve_model_path(str(model_file))
        assert result == model_file

    def test_absolute_path_missing(self):
        result = resolve_model_path("/nonexistent/model.bin")
        assert result is None


class TestDiscoverModels:
    def test_discovers_models(self, mock_env, mock_models_dir):
        models = discover_models()
        assert "base.en" in models
        assert "small" in models

    def test_empty_directory(self, tmp_path):
        with patch.dict("os.environ", {"WHISPER_MODELS_DIR": str(tmp_path)}):
            models = discover_models()
            assert models == {}

    def test_missing_directory(self):
        with patch.dict(
            "os.environ", {"WHISPER_MODELS_DIR": "/nonexistent/path"}
        ):
            models = discover_models()
            assert models == {}
