"""Tests for audio utility functions."""

import json
from unittest.mock import MagicMock, patch

import pytest

from local_whisper_mcp.utils.audio import (
    convert_to_wav,
    is_ffmpeg_available,
    probe_audio,
)


class TestIsFFmpegAvailable:
    def test_available(self):
        with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
            assert is_ffmpeg_available() is True

    def test_not_available(self):
        with patch("shutil.which", return_value=None):
            assert is_ffmpeg_available() is False


class TestProbeAudio:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            probe_audio("/nonexistent/file.mp3")

    def test_successful_probe(self, tmp_path):
        audio_file = tmp_path / "test.mp3"
        audio_file.write_bytes(b"\x00" * 100)

        mock_output = json.dumps({
            "format": {
                "format_name": "mp3",
                "duration": "10.5",
                "size": "168000",
            },
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "mp3",
                    "sample_rate": "44100",
                    "channels": 2,
                }
            ],
        })

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = mock_output

        with patch("subprocess.run", return_value=mock_result):
            info = probe_audio(str(audio_file))

        assert info["format"] == "mp3"
        assert info["duration_seconds"] == 10.5
        assert info["sample_rate"] == 44100
        assert info["channels"] == 2
        assert info["codec"] == "mp3"

    def test_no_audio_stream(self, tmp_path):
        audio_file = tmp_path / "test.mp4"
        audio_file.write_bytes(b"\x00" * 100)

        mock_output = json.dumps({
            "format": {"format_name": "mp4", "duration": "5", "size": "100"},
            "streams": [{"codec_type": "video"}],
        })

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = mock_output

        with patch("subprocess.run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="No audio stream"):
                probe_audio(str(audio_file))


class TestConvertToWav:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            convert_to_wav("/nonexistent/file.mp3")

    def test_successful_conversion(self, tmp_path):
        input_file = tmp_path / "test.mp3"
        input_file.write_bytes(b"\x00" * 100)
        output_file = str(tmp_path / "output.wav")

        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch("subprocess.run", return_value=mock_result):
            result = convert_to_wav(str(input_file), output_file)

        assert result == output_file

    def test_ffmpeg_failure(self, tmp_path):
        input_file = tmp_path / "test.mp3"
        input_file.write_bytes(b"\x00" * 100)

        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "Error: invalid input"

        with patch("subprocess.run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="conversion failed"):
                convert_to_wav(str(input_file))
