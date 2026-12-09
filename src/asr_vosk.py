"""Transcription streaming dengan Vosk (pretrained, offline).

    stream = VoskStream()            # memuat model dari models/vosk-model-small-en-us-0.15
    partial = stream.feed(audio)     # float32 16 kHz -> teks sementara (str) atau None kalau tidak berubah
    final = stream.finish()          # teks final ucapan ini, recognizer siap untuk ucapan berikutnya
"""
import json

import numpy as np

from . import config

DEFAULT_MODEL = config.MODELS_DIR / "vosk-model-small-en-us-0.15"

_MODELS = {}


def load_model(path=DEFAULT_MODEL):
    path = str(path)
    if path not in _MODELS:
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        _MODELS[path] = Model(path)
    return _MODELS[path]


def available(path=DEFAULT_MODEL):
    try:
        import vosk  # noqa: F401
    except ImportError:
        return False
    return (path / "am").exists() or (path / "conf").exists()


class VoskStream:
    def __init__(self, model_path=DEFAULT_MODEL):
        from vosk import KaldiRecognizer
        self.rec = KaldiRecognizer(load_model(model_path), config.SAMPLE_RATE)
        self.done_text = []
        self.last_partial = ""

    def warmup(self):
        rng = np.random.default_rng(0)
        self.feed((0.01 * rng.standard_normal(config.SAMPLE_RATE)).astype(np.float32))
        self.finish()
        return self

    def _text(self, partial=""):
        return " ".join([t for t in self.done_text + [partial] if t]).strip()

    def feed(self, audio):
        pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype(np.int16).tobytes()
        if self.rec.AcceptWaveform(pcm):
            seg = json.loads(self.rec.Result()).get("text", "")
            if seg:
                self.done_text.append(seg)
            current = self._text()
        else:
            current = self._text(json.loads(self.rec.PartialResult()).get("partial", ""))
        if current != self.last_partial:
            self.last_partial = current
            return current
        return None

    def finish(self):
        seg = json.loads(self.rec.FinalResult()).get("text", "")
        if seg:
            self.done_text.append(seg)
        text = self._text()
        self.done_text = []
        self.last_partial = ""
        return text
