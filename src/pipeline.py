"""Pipeline streaming: potongan audio mic -> daftar Event.

Dependensi disuntikkan lewat konstruktor:
    classifier(window)  -> array probabilitas urut config.CLASSES.
                           window = float32, panjang config.MODEL_INPUT_SAMPLES.
    transcriber(audio)  -> str. Dipanggil hanya dari satu thread worker.
    intent_parse(text)  -> label command atau None.
    streamer            -> transcription streaming (mis. VoskStream): feed(audio) -> teks
                           sementara atau None, finish() -> teks final. Dipakai di thread
                           pemanggil. Kalau transcriber juga diisi (mode hybrid), streamer
                           hanya untuk teks sementara dan transcriber untuk teks final.
    wake_detect(text)   -> None kalau tidak ada wake word, atau sisa teks setelah wake
                           word (str, boleh kosong). True juga diterima. Opsional.
                           Command di sisa teks ("focus, continue") langsung dijalankan.

Pakai build_default() untuk versi siap pakai (Model 1 + Whisper + intent).

Status:
    IDLE      : p(focus) >= WAKE_THRESHOLD di WAKE_CONSECUTIVE_WINDOWS window
                berturut-turut -> "wake", pindah ke LISTENING.
    LISTENING : command terbaik >= COMMAND_THRESHOLD di COMMAND_CONSECUTIVE_WINDOWS
                window berturut-turut (kelas sama) -> "command", kembali ke IDLE.
                Lewat LISTEN_TIMEOUT_SECONDS -> "listen_timeout".

Keputusan Model 1 hanya diambil setelah kata selesai: frame VAD terakhir sudah
hening tapi segmen masih dalam hangover, dan window berisi minimal
MIN_WINDOW_SECONDS audio. Window yang berisi potongan kata membuat model
menebak acak (paling sering "stop").

Window untuk Model 1 diambil dari ucapan yang sedang berlangsung (mulai dari
awal ucapan atau perpindahan status terakhir), lalu dipusatkan di ucapan seperti
saat training. Audio sebelum perpindahan status tidak ikut, jadi "focus" tidak
terbaca lagi sebagai command.

Mode transcript:
    "always" : teks sementara + final untuk semua ucapan.
    "wake"   : teks hanya untuk ucapan yang terjadi saat LISTENING.

Semua perubahan status terjadi di thread pemanggil process()/poll(); thread
Whisper hanya mengirim hasil mentah.
"""
import queue
import threading
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from . import config, data
from . import vad as vad_mod
from .vad import StreamingVAD

IDLE = "idle"
LISTENING = "listening"
PARTIAL_INTERVAL_SECONDS = 0.5
CONTEXT_SECONDS = 2.0
MIN_WINDOW_SECONDS = 0.25
MODES = ("always", "wake")


@dataclass
class Event:
    type: str
    t: float
    latency_ms: float
    label: Optional[str] = None
    prob: Optional[float] = None
    text: Optional[str] = None
    source: Optional[str] = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


def center_window(audio, n=config.MODEL_INPUT_SAMPLES):
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) >= n:
        return data.fix_length(audio, n)
    left = (n - len(audio)) // 2
    return np.pad(audio, (left, n - len(audio) - left))


class Pipeline:
    def __init__(self, classifier, transcriber=None, intent_parse=None, wake_detect=None,
                 mode="always", partial_interval_s=PARTIAL_INTERVAL_SECONDS,
                 clock=time.perf_counter, vad=None, streamer=None):
        if mode not in MODES:
            raise ValueError("mode harus salah satu dari %s" % (MODES,))
        self.classifier = classifier
        self.streamer = streamer
        self.transcriber = transcriber
        self.intent_parse = intent_parse
        self.wake_detect = wake_detect
        self.mode = mode
        self.partial_interval_s = partial_interval_s
        self.clock = clock
        self.sr = config.SAMPLE_RATE
        self.vad = vad if vad is not None else StreamingVAD(sr=self.sr)

        self._i_wake = config.CLASSES.index(config.WAKE_WORD)
        self._cmd_idx = [config.CLASSES.index(c) for c in config.COMMANDS]

        self._pending = np.zeros(0, dtype=np.float32)
        self.n_samples = 0
        self.t = 0.0
        self.last_probs = None

        self.state = IDLE
        self._deadline = 0.0
        self._reset_at = 0
        self._wake_streak = 0
        self._cmd_streak = 0
        self._cmd_label = None
        self._session = 0
        self._session_used = False

        self._in_utt = False
        self._utt_id = 0
        self._utt_session = None
        self._last_partial_t = 0.0
        self._partial_inflight = False

        self._out = queue.Queue()
        self._jobs = queue.Queue()
        self._worker = None
        if self.transcriber is not None:
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError("mode harus salah satu dari %s" % (MODES,))
        self.mode = mode

    def process(self, chunk):
        t_in = self.clock()
        chunk = np.asarray(chunk, dtype=np.float32).ravel()
        self._pending = np.concatenate([self._pending, chunk])
        events = []
        hop = config.HOP_SAMPLES
        while len(self._pending) >= hop:
            block, self._pending = self._pending[:hop], self._pending[hop:]
            events += self._step(block, t_in)
        events += self._drain()
        return events

    def poll(self):
        return self._drain()

    def close(self):
        for ev in self.vad.flush():
            if ev[0] == "speech_end":
                self._on_speech_end(ev)
        if self._worker is not None:
            self._jobs.put(None)
            self._worker.join()
            self._worker = None
        return self._drain()

    def _step(self, block, t_in):
        out = []
        vad_events = self.vad.process(block)
        self.n_samples += len(block)
        self.t = self.n_samples / float(self.sr)

        for ev in vad_events:
            if ev[0] == "speech_end":
                self._on_speech_end(ev)
                self._in_utt = False

        active = self.vad.seg.active
        started = False
        if active and not self._in_utt:
            self._in_utt = True
            started = True
            self._utt_id += 1
            self._utt_session = self._session if self.state == LISTENING else None
            self._last_partial_t = self.t
        if active and self.state == LISTENING:
            self._utt_session = self._session
        if active and self.streamer is not None:
            self._stream_feed(self._utterance()[0] if started else block)

        if self.state == LISTENING and self.t >= self._deadline:
            out.append(Event("listen_timeout", self.t, self._ms_since(t_in)))
            self._to_idle()

        if active:
            out += self._run_model(t_in)
            self._maybe_partial()
        else:
            self._reset_streaks()
        return out

    def _utterance(self):
        v = self.vad
        audio = v._segment_audio(v.seg.start, v.frame_idx - 1)
        start_abs = max(v.seg.start * vad_mod.HOP_LEN - vad_mod._ms_to_samples(vad_mod.PRE_ROLL_MS), v.offset)
        return audio, start_abs

    def _model_window(self):
        audio, start_abs = self._utterance()
        audio = audio[max(0, self._reset_at - start_abs):]
        audio = audio[-int(CONTEXT_SECONDS * self.sr):]
        return audio

    def _run_model(self, t_in):
        if self.vad.last["speech"]:
            self._reset_streaks()
            return []
        audio = self._model_window()
        if len(audio) < MIN_WINDOW_SECONDS * self.sr:
            self._reset_streaks()
            return []
        probs = np.asarray(self.classifier(center_window(audio)), dtype=np.float64)
        self.last_probs = probs
        if self.state == IDLE:
            p = float(probs[self._i_wake])
            self._wake_streak = self._wake_streak + 1 if p >= config.WAKE_THRESHOLD else 0
            if self._wake_streak >= config.WAKE_CONSECUTIVE_WINDOWS:
                self._to_listening()
                return [Event("wake", self.t, self._ms_since(t_in), label=config.WAKE_WORD,
                              prob=p, source="model")]
            return []

        p_wake = float(probs[self._i_wake])
        if int(np.argmax(probs)) == self._i_wake and p_wake >= config.WAKE_THRESHOLD:
            self._deadline = self.t + config.LISTEN_TIMEOUT_SECONDS
            self._reset_at = self.n_samples
            self._reset_streaks()
            return []

        cmd_probs = probs[self._cmd_idx]
        j = int(np.argmax(cmd_probs))
        p = float(cmd_probs[j])
        if p >= config.COMMAND_THRESHOLD:
            label = config.COMMANDS[j]
            self._cmd_streak = self._cmd_streak + 1 if label == self._cmd_label else 1
            self._cmd_label = label
        else:
            self._cmd_streak, self._cmd_label = 0, None
        if self._cmd_streak >= config.COMMAND_CONSECUTIVE_WINDOWS:
            label = self._cmd_label
            self._session_used = True
            self._to_idle()
            return [Event("command", self.t, self._ms_since(t_in), label=label, prob=p, source="model")]
        return []

    def _to_listening(self):
        self.state = LISTENING
        self._session += 1
        self._session_used = False
        self._deadline = self.t + config.LISTEN_TIMEOUT_SECONDS
        self._utt_session = self._session
        self._reset_at = self.n_samples
        self._reset_streaks()

    def _to_idle(self):
        self.state = IDLE
        self._reset_at = self.n_samples
        self._reset_streaks()

    def _reset_streaks(self):
        self._wake_streak = 0
        self._cmd_streak = 0
        self._cmd_label = None

    def _ms_since(self, t0):
        return (self.clock() - t0) * 1000.0

    def _wants_transcript(self):
        return self.mode == "always" or self._utt_session is not None

    def _maybe_partial(self):
        if self.streamer is not None:
            return
        if self._worker is None or self._partial_inflight or not self.vad.seg.confirmed:
            return
        if not self._wants_transcript():
            return
        if self.t - self._last_partial_t < self.partial_interval_s:
            return
        audio, _ = self._utterance()
        if len(audio) == 0:
            return
        self._last_partial_t = self.t
        self._partial_inflight = True
        self._jobs.put({"kind": "partial", "audio": audio, "t_submit": self.clock(), "t": self.t,
                        "utt": self._utt_id, "session": self._utt_session})

    def _stream_feed(self, audio):
        t0 = self.clock()
        text = self.streamer.feed(audio)
        if text and self._wants_transcript():
            self._out.put({"kind": "partial", "text": text, "t": self.t, "latency_ms": self._ms_since(t0),
                           "utt": self._utt_id, "session": self._utt_session})

    def _on_speech_end(self, ev):
        if self.streamer is not None:
            t0 = self.clock()
            text = self.streamer.finish()
            if self._worker is not None:
                self._submit_final(ev)
                return
            self._out.put({"kind": "final", "text": text, "t": self.t, "latency_ms": self._ms_since(t0),
                           "utt": self._utt_id, "session": self._utt_session, "show": self._wants_transcript()})
            return
        if self._worker is None:
            return
        self._submit_final(ev)

    def _submit_final(self, ev):
        needs_wake = self.wake_detect is not None and self.state == IDLE and self._utt_session is None
        if not (self._wants_transcript() or needs_wake):
            return
        self._jobs.put({"kind": "final", "audio": ev[2], "t_submit": self.clock(), "t": self.t,
                        "utt": self._utt_id, "session": self._utt_session, "show": self._wants_transcript()})

    def _worker_loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                break
            try:
                job["text"] = self.transcriber(job["audio"])
            except Exception as e:
                job["error"] = repr(e)
            job["latency_ms"] = (self.clock() - job["t_submit"]) * 1000.0
            job.pop("audio", None)
            self._out.put(job)

    def _drain(self):
        out = []
        while True:
            try:
                job = self._out.get_nowait()
            except queue.Empty:
                break
            out += self._handle_result(job)
        return out

    def _handle_result(self, job):
        if job["kind"] == "partial":
            self._partial_inflight = False
        if "error" in job:
            return [Event("error", job["t"], job["latency_ms"], text=job["error"])]
        text = job["text"]
        if job["kind"] == "partial":
            return [Event("transcript_partial", job["t"], job["latency_ms"], text=text, source="transcript")]

        out = []
        if job.get("show", True):
            out.append(Event("transcript_final", job["t"], job["latency_ms"], text=text, source="transcript"))
        session = job["session"]
        if session is not None:
            if (self.intent_parse is not None and session == self._session and not self._session_used):
                label = self.intent_parse(text)
                if label is not None:
                    self._session_used = True
                    self._to_idle()
                    out.append(Event("command", job["t"], job["latency_ms"], label=label, text=text,
                                     source="transcript"))
        elif self.wake_detect is not None and self.state == IDLE:
            rest = self.wake_detect(text)
            if rest is None or rest is False:
                return out
            self._to_listening()
            out.append(Event("wake", job["t"], job["latency_ms"], label=config.WAKE_WORD, text=text,
                             source="transcript"))
            label = self.intent_parse(rest) if (self.intent_parse is not None and isinstance(rest, str)) else None
            if label is not None:
                self._session_used = True
                self._to_idle()
                out.append(Event("command", job["t"], job["latency_ms"], label=label, text=text,
                                 source="transcript"))
        return out


def build_default(model_path=None, whisper_size="tiny", mode="always", use_whisper=True, asr="whisper"):
    from . import intent
    from .model import Model1

    model = Model1.load(model_path or (config.MODELS_DIR / "model1_mfcc.pt"))

    def classifier(window):
        return model.predict_proba([window])[0]

    transcriber = None
    streamer = None
    if asr == "vosk":
        from .asr_vosk import VoskStream
        streamer = VoskStream()
    elif use_whisper and asr == "whisper":
        from .asr import ASR
        asr = ASR(whisper_size).warmup()

        def transcriber(audio):
            return asr.transcribe(audio)[0]

    return Pipeline(classifier, transcriber, intent_parse=intent.parse,
                    wake_detect=intent.after_wake_word, mode=mode, streamer=streamer)
