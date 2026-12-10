"""Local speech-to-text for spoken problem statements.

The browser records the user's voice and posts the audio here; faster-whisper (an
open Whisper model running on this machine's CPU) turns it into text. The audio is
never stored and never leaves the machine. The model is downloaded once, on the
first transcription, into the Hugging Face cache.
"""

import io
import os
import shutil
import subprocess
import threading

MODEL_NAME = os.environ.get("SKILLFORGE_WHISPER_MODEL", "small.en")
MAX_AUDIO_BYTES = 25 * 1024 * 1024          # about 25 minutes of browser (Opus) audio
# Biases recognition towards programming vocabulary ("stdin", "JSON", "array").
VOCABULARY = ("A programming problem. Read integers from standard input (stdin) and print to stdout. "
              "Return an array, a list, a string or a dictionary from a function. JSON, HTTP, GET, POST.")


class TranscriberUnavailable(RuntimeError):
    """Speech-to-text is not installed or its model cannot be loaded."""


class Transcriber:
    def __init__(self, model_name=MODEL_NAME, model=None):
        self.model_name = model_name
        self._model = model
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:
                    raise TranscriberUnavailable(
                        "Voice input needs faster-whisper. Install it with: python -m pip install faster-whisper"
                    ) from exc
                try:
                    self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
                except Exception as exc:                       # download or model file problems
                    raise TranscriberUnavailable(f"The speech model {self.model_name} could not be loaded: {exc}") from exc
            return self._model

    def transcribe(self, audio: bytes) -> dict:
        if not audio:
            raise ValueError("The recording is empty. Allow microphone access and record again.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise ValueError("The recording is too long. Keep a spoken problem under about 20 minutes.")
        model = self._load()
        try:
            segments, info = model.transcribe(_decode(audio), language="en", initial_prompt=VOCABULARY,
                                              vad_filter=True, beam_size=5)
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:                               # undecodable or truncated audio
            raise ValueError(f"The recording could not be read: {exc}") from exc
        if not text:
            raise ValueError("No speech was recognised. Speak closer to the microphone and record again.")
        return {"text": text, "duration_seconds": round(float(info.duration), 1), "model": self.model_name}


def _decode(audio: bytes):
    """16 kHz mono samples for Whisper. ffmpeg decodes any browser format; without it,
    faster-whisper's own decoder (PyAV) reads the bytes."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return io.BytesIO(audio)
    import numpy
    result = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1",
                             "-ar", "16000", "pipe:1"], input=audio, capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip()[-300:] or "ffmpeg could not decode the audio")
    return numpy.frombuffer(result.stdout, dtype=numpy.float32)
