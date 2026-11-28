import time

import numpy as np

from . import config

SIZES = ("tiny", "base")


class ASR:
    def __init__(self, size="tiny", device="cpu", compute_type="int8", language="en", beam_size=1):
        if size not in SIZES and not size.startswith(("tiny", "base", "small")):
            raise ValueError("ukuran whisper tidak dikenal: %s" % size)
        self.size = size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.size, device=self.device, compute_type=self.compute_type)
        return self._model

    def warmup(self):
        self.transcribe(np.zeros(config.SAMPLE_RATE, dtype=np.float32))
        return self

    def transcribe(self, audio, prompt=None):
        audio = np.asarray(audio, dtype=np.float32).ravel()
        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=prompt,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, (time.perf_counter() - t0) * 1000.0
