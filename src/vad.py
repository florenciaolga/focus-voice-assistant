from collections import deque

import numpy as np

from . import config
from .features import frame_signal

FRAME_LEN = 400
HOP_LEN = 160
ENERGY_MARGIN_DB = 8.0
ZCR_MARGIN_DB = 4.0
ZCR_THRESHOLD = 0.25
MIN_ENERGY_DB = -60.0
DIGITAL_ZERO_DB = -80.0
MIN_SPEECH_MS = 150
HANGOVER_MS = 300
PRE_ROLL_MS = 100
POST_ROLL_MS = 50
MAX_SPEECH_MS = 8000
FLOOR_WINDOW_MS = 5000
FLOOR_SMOOTH_FRAMES = 5


def _ms_to_frames(ms):
    return max(1, int(round(ms * config.SAMPLE_RATE / 1000.0 / HOP_LEN)))


def _ms_to_samples(ms):
    return int(ms * config.SAMPLE_RATE / 1000.0)


def _energy_db(frames):
    return 10 * np.log10(np.mean(frames ** 2, axis=-1) + 1e-12)


def _zcr(frames):
    centered = frames - frames.mean(axis=-1, keepdims=True)
    signs = np.signbit(centered)
    return np.mean(signs[..., 1:] != signs[..., :-1], axis=-1)


def frame_energy_db(x, frame_len=FRAME_LEN, hop_len=HOP_LEN):
    return _energy_db(frame_signal(x, frame_len, hop_len))


def frame_zcr(x, frame_len=FRAME_LEN, hop_len=HOP_LEN):
    return _zcr(frame_signal(x, frame_len, hop_len))


def estimate_floor(energy_db):
    valid = energy_db[energy_db > DIGITAL_ZERO_DB]
    if valid.size == 0:
        return None
    return float(np.percentile(valid, 10))


def is_speech(energy_db, zcr, floor_db):
    loud = energy_db > max(floor_db + ENERGY_MARGIN_DB, MIN_ENERGY_DB)
    fricative = (zcr > ZCR_THRESHOLD) & (energy_db > max(floor_db + ZCR_MARGIN_DB, MIN_ENERGY_DB))
    return loud | fricative


class Segmenter:
    def __init__(self):
        self.min_frames = _ms_to_frames(MIN_SPEECH_MS)
        self.hangover = _ms_to_frames(HANGOVER_MS)
        self.max_frames = _ms_to_frames(MAX_SPEECH_MS)
        self.reset()

    def reset(self):
        self.active = False
        self.start = self.last = 0
        self.count = 0
        self.confirmed = False

    def step(self, i, speech):
        events = []
        if speech:
            if not self.active:
                self.active, self.start, self.count, self.confirmed = True, i, 0, False
            self.count += 1
            self.last = i
            if not self.confirmed and self.count >= self.min_frames:
                self.confirmed = True
                events.append(("start", self.start))
        if self.active and not speech and i - self.last >= self.hangover:
            events += self._close()
        elif self.active and i - self.start + 1 >= self.max_frames:
            events += self._close(forced_end=i)
        return events

    def flush(self):
        return self._close() if self.active else []

    def _close(self, forced_end=None):
        events = []
        if self.confirmed:
            end = forced_end if forced_end is not None else self.last
            events.append(("end", self.start, end))
        self.reset()
        return events


def _frames_to_samples(start_frame, end_frame, n_samples):
    s = max(0, start_frame * HOP_LEN - _ms_to_samples(PRE_ROLL_MS))
    e = min(n_samples, end_frame * HOP_LEN + FRAME_LEN + _ms_to_samples(POST_ROLL_MS))
    return s, e


def detect(x, sr=config.SAMPLE_RATE, floor_db=None):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < FRAME_LEN:
        return []
    frames = frame_signal(x, FRAME_LEN, HOP_LEN)
    energy, zcr = _energy_db(frames), _zcr(frames)
    floor = estimate_floor(energy) if floor_db is None else floor_db
    if floor is None:
        return []
    flags = is_speech(energy, zcr, floor)
    seg = Segmenter()
    events = []
    for i, f in enumerate(flags):
        events += seg.step(i, bool(f))
    events += seg.flush()
    return [_frames_to_samples(ev[1], ev[2], len(x)) for ev in events if ev[0] == "end"]


class StreamingVAD:
    def __init__(self, sr=config.SAMPLE_RATE, floor_db=None):
        self.sr = sr
        self.init_floor = floor_db
        self.audio = np.zeros(0, dtype=np.float32)
        self.offset = 0
        self.frame_idx = 0
        self.recent = deque(maxlen=FLOOR_SMOOTH_FRAMES)
        self.floor_hist = deque(maxlen=_ms_to_frames(FLOOR_WINDOW_MS))
        self.seg = Segmenter()
        self.last = {"energy_db": None, "zcr": None, "floor_db": None, "speech": False}

    @property
    def floor_db(self):
        if len(self.floor_hist) >= FLOOR_SMOOTH_FRAMES * 4:
            return min(self.floor_hist)
        return self.init_floor

    def _seconds(self, frame):
        return frame * HOP_LEN / float(self.sr)

    def _segment_audio(self, start_frame, end_frame):
        total = self.offset + len(self.audio)
        s, e = _frames_to_samples(start_frame, end_frame, total)
        s = max(s, self.offset)
        return self.audio[s - self.offset:e - self.offset].copy()

    def _update_floor(self, energy):
        if energy <= DIGITAL_ZERO_DB:
            return
        self.recent.append(energy)
        if len(self.recent) == FLOOR_SMOOTH_FRAMES:
            self.floor_hist.append(float(np.mean(self.recent)))

    def _trim(self):
        if self.seg.active:
            keep = self.seg.start * HOP_LEN - _ms_to_samples(PRE_ROLL_MS)
        else:
            keep = self.frame_idx * HOP_LEN - _ms_to_samples(PRE_ROLL_MS) - FRAME_LEN
        keep = max(keep, self.offset)
        self.audio = self.audio[keep - self.offset:]
        self.offset = keep

    def process(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32).ravel()
        self.audio = np.concatenate([self.audio, chunk])
        events = []
        while True:
            pos = self.frame_idx * HOP_LEN - self.offset
            if pos + FRAME_LEN > len(self.audio):
                break
            frame = self.audio[pos:pos + FRAME_LEN].astype(np.float64)
            energy = float(_energy_db(frame))
            zcr = float(_zcr(frame))
            self._update_floor(energy)
            floor = self.floor_db
            speech = floor is not None and bool(is_speech(energy, zcr, floor))
            self.last = {"energy_db": energy, "zcr": zcr, "floor_db": floor, "speech": speech}
            for ev in self.seg.step(self.frame_idx, speech):
                if ev[0] == "start":
                    events.append(("speech_start", self._seconds(ev[1])))
                else:
                    events.append(("speech_end", self._seconds(ev[2] + 1), self._segment_audio(ev[1], ev[2])))
            self.frame_idx += 1
        self._trim()
        return events

    def flush(self):
        events = []
        for ev in self.seg.flush():
            events.append(("speech_end", self._seconds(ev[2] + 1), self._segment_audio(ev[1], ev[2])))
        self._trim()
        return events
