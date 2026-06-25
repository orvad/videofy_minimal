from pathlib import Path

import pytest

import api.tts_service as tts_module
from api.tts_service import TtsError, _map_elevenlabs_error


class FakeTextToSpeechAPI:
    def __init__(self):
        self.calls: list[dict] = []

    def convert(self, **kwargs):
        self.calls.append(kwargs)
        return [b"abc"]


class FakeElevenLabsClient:
    last_instance = None

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.text_to_speech = FakeTextToSpeechAPI()
        FakeElevenLabsClient.last_instance = self


def test_tts_service_calls_elevenlabs_convert_with_voice_id(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(tts_module, "ElevenLabs", FakeElevenLabsClient)

    service = tts_module.ElevenLabsService(
        api_key="test-api-key",
        voice_id="fallback-voice",
        ffprobe_bin="ffprobe",
        ffmpeg_bin="ffmpeg",
    )

    out = tmp_path / "line.mp3"
    service.synthesize_line(
        text="Hei verden",
        output_mp3=out,
        voice_id="brand-voice-id",
        model_id="eleven_multilingual_v2",
        voice_settings={"stability": 1.0, "similarity_boost": 1.0},
    )

    client = FakeElevenLabsClient.last_instance
    assert client is not None
    assert len(client.text_to_speech.calls) == 1

    payload = client.text_to_speech.calls[0]
    assert payload["voice_id"] == "brand-voice-id"
    assert payload["model_id"] == "eleven_multilingual_v2"
    assert payload["text"] == "Hei verden"
    assert payload["output_format"] == "mp3_44100_128"
    assert "voice_settings" in payload
    assert out.read_bytes() == b"abc"


def test_missing_api_key_raises_actionable_tts_error(tmp_path: Path):
    service = tts_module.ElevenLabsService(
        api_key="",
        voice_id="some-voice",
        ffprobe_bin="ffprobe",
        ffmpeg_bin="ffmpeg",
    )

    with pytest.raises(TtsError) as excinfo:
        service.synthesize_line(text="hej", output_mp3=tmp_path / "x.mp3")

    assert excinfo.value.status_code == 400
    assert "ELEVENLABS_API_KEY" in str(excinfo.value)


def _make_api_error(status_code: int, body):
    api_error_cls = tts_module.ElevenLabsApiError
    if api_error_cls is None:
        pytest.skip("elevenlabs ApiError not importable in this environment")
    return api_error_cls(status_code=status_code, headers={}, body=body)


def test_voice_not_found_maps_to_readable_400():
    exc = _make_api_error(
        404,
        {"detail": {"code": "voice_not_found", "message": "not found"}},
    )

    mapped = _map_elevenlabs_error(exc, "missing-voice")

    assert isinstance(mapped, TtsError)
    assert mapped.status_code == 400
    assert "missing-voice" in str(mapped)
    assert "people.default.voice" in str(mapped)


def test_invalid_key_maps_to_400():
    exc = _make_api_error(401, {"detail": "unauthorized"})

    mapped = _map_elevenlabs_error(exc, "any-voice")

    assert isinstance(mapped, TtsError)
    assert mapped.status_code == 400
    assert "ELEVENLABS_API_KEY" in str(mapped)


def test_unknown_error_is_not_mapped():
    assert _map_elevenlabs_error(ValueError("boom"), "any-voice") is None
