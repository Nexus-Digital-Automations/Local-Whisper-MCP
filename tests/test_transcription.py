"""Tests for transcription tools."""



from local_whisper_mcp.tools.transcription_tools import _format_timestamp


class TestFormatTimestamp:
    def test_zero(self):
        assert _format_timestamp(0) == "00:00:00.000"

    def test_seconds(self):
        assert _format_timestamp(5000) == "00:00:05.000"

    def test_minutes(self):
        assert _format_timestamp(65000) == "00:01:05.000"

    def test_hours(self):
        assert _format_timestamp(3661500) == "01:01:01.500"

    def test_milliseconds(self):
        assert _format_timestamp(1234) == "00:00:01.234"
