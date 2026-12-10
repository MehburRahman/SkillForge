"""Spoken problem statements: the API transcribes browser audio on this machine."""
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.transcribe import Transcriber, TranscriberUnavailable
from tests.test_api import setup  # noqa: F401  (shared API fixture)


class FakeWhisper:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **options):
        self.calls.append((audio, options))
        return iter([SimpleNamespace(text=" Read two integers"), SimpleNamespace(text=" and print their sum. ")]), \
            SimpleNamespace(duration=3.04)


def tone():
    """Half a second of WebM/Opus audio, the format browsers record."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                           "-c:a", "libopus", "-f", "webm", "pipe:1"], capture_output=True, check=True).stdout


def test_recorded_audio_becomes_editable_problem_text(setup):  # noqa: F811
    settings, factory, _ = setup
    whisper = FakeWhisper()
    with TestClient(create_app(settings, client_factory=factory, transcriber=Transcriber("test", whisper))) as client:
        response = client.post("/transcriptions", content=tone(), headers={"Content-Type": "audio/webm"})
        assert response.status_code == 200, response.text
        assert response.json() == {"text": "Read two integers and print their sum.", "duration_seconds": 3.0,
                                   "model": "test"}
        audio, options = whisper.calls[0]
        assert audio.dtype.name == "float32" and len(audio) > 0          # decoded to 16 kHz samples
        assert options["language"] == "en" and "stdin" in options["initial_prompt"]
        assert client.get("/health").json()["jobs"] == {}                # not a queued job


@pytest.mark.parametrize("audio, message", [(b"", "empty"), (b"not audio at all", "could not be read")])
def test_empty_or_broken_recordings_are_clear_errors(setup, audio, message):  # noqa: F811
    settings, factory, _ = setup
    with TestClient(create_app(settings, client_factory=factory, transcriber=Transcriber("test", FakeWhisper()))) as client:
        response = client.post("/transcriptions", content=audio, headers={"Content-Type": "audio/webm"})
        assert response.status_code == 422 and message in response.json()["detail"]


def test_missing_speech_model_is_a_service_error_not_a_crash(setup, monkeypatch):  # noqa: F811
    settings, factory, _ = setup
    speech = Transcriber("test")

    def unavailable():
        raise TranscriberUnavailable("Voice input needs faster-whisper.")
    monkeypatch.setattr(speech, "_load", unavailable)
    with TestClient(create_app(settings, client_factory=factory, transcriber=speech)) as client:
        response = client.post("/transcriptions", content=b"x", headers={"Content-Type": "audio/webm"})
        assert response.status_code == 503 and "faster-whisper" in response.json()["detail"]
