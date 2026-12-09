"""Server web Focus Voice Assistant (FastAPI + WebSocket).

Jalankan dari folder project:
    .venv\\Scripts\\python -m web.server
lalu buka http://127.0.0.1:8000 di Chrome/Edge, login / daftar, dan izinkan mikrofon.

Akun dan catatan belajar disimpan di SQLite (data/focus.db), lihat web/db.py dan web/auth.py.

Browser mengirim audio PCM int16 mono 16 kHz (potongan ~100 ms) lewat /ws.
Server membalas JSON:
    {"type": "state", ...}                 status + timer, tiap ~250 ms
    {"type": "wake" | "command" | ...}     event dari pipeline (+ "result" untuk command)
"""
import argparse
import asyncio
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src import config, intent
from src.model import Model1
from src.pipeline import LISTENING, MODES, Pipeline
from web import auth, db
from web.timer import FocusTimer

STATIC = Path(__file__).resolve().parent / "static"
STATE_INTERVAL = 0.25
TOP_K = 5

app = FastAPI(title="Focus Voice Assistant")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
app.include_router(auth.router)


@app.middleware("http")
async def no_cache(request, call_next):
    # Supaya perubahan HTML/JS langsung terlihat setelah refresh, tanpa cache browser.
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response

_shared = {}


def shared(key, factory):
    if key not in _shared:
        _shared[key] = factory()
    return _shared[key]


def load_model():
    return shared("model", lambda: Model1.load(config.MODELS_DIR / "model1_mfcc.pt"))


def asr_choice():
    return os.environ.get("FOCUS_ASR", "hybrid")


def load_asr():
    choice = asr_choice()
    if choice in ("vosk", "hybrid"):
        from src.asr_vosk import VoskStream
        shared("vosk", lambda: VoskStream().warmup())
    if choice in ("vosk", "none"):
        return None
    size = choice.split("-", 1)[1] if choice.startswith("whisper-") else "tiny"

    def make():
        from src.asr import ASR
        return ASR(size).warmup()

    return shared("asr", make)


def make_pipeline(mode):
    model = load_model()
    asr = load_asr()
    streamer = None
    if asr_choice() in ("vosk", "hybrid"):
        from src.asr_vosk import VoskStream
        streamer = shared("vosk", lambda: VoskStream().warmup())
        streamer.finish()
    transcriber = (lambda audio: asr.transcribe(audio)[0]) if asr is not None else None
    return Pipeline(lambda w: model.predict_proba([w])[0], transcriber,
                    intent_parse=intent.parse, wake_detect=intent.after_wake_word, mode=mode,
                    streamer=streamer)


@app.on_event("startup")
def warm_up():
    load_model()
    load_asr()


@app.get("/")
def index(request: Request):
    if db.user_for_token(request.cookies.get(auth.COOKIE)) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(STATIC / "index.html")


@app.get("/login")
def login_page(request: Request):
    if db.user_for_token(request.cookies.get(auth.COOKIE)) is not None:
        return RedirectResponse("/", status_code=303)
    return FileResponse(STATIC / "login.html")


def state_message(pipe, timer, last_latency):
    probs = {}
    if pipe.last_probs is not None:
        order = np.argsort(pipe.last_probs)[::-1][:TOP_K]
        probs = {config.CLASSES[i]: round(float(pipe.last_probs[i]), 3) for i in order}
    v = pipe.vad.last
    remaining_listen = max(0.0, pipe._deadline - pipe.t) if pipe.state == LISTENING else 0.0
    return {
        "type": "state",
        "listening": pipe.state == LISTENING,
        "listen_left": round(remaining_listen, 1),
        "speech": bool(pipe.vad.seg.active),
        "mode": pipe.mode,
        "timer": timer.snapshot(),
        "probs": probs,
        "energy_db": None if v["energy_db"] is None else round(v["energy_db"], 1),
        "floor_db": None if v["floor_db"] is None else round(v["floor_db"], 1),
        "latency_ms": last_latency,
        "asr": asr_choice() if (pipe.transcriber is not None or pipe.streamer is not None) else "none",
    }


@app.websocket("/ws")
async def ws_audio(ws: WebSocket):
    user = db.user_for_token(ws.cookies.get(auth.COOKIE))
    await ws.accept()
    if user is None:
        await ws.send_json({"type": "auth_required"})
        await ws.close(code=4401)
        return
    pipe = make_pipeline("always")
    timer = FocusTimer()
    last_latency = [None]
    closed = asyncio.Event()

    async def send_events(events):
        for ev in events:
            msg = ev.to_dict()
            if ev.type == "command":
                msg["result"] = timer.apply(ev.label)
            if ev.type in ("wake", "command"):
                last_latency[0] = round(ev.latency_ms, 1)
            if ev.type == "transcript_final" and ev.text:
                study = intent.parse_study_log(ev.text)
                if study:
                    msg["study_log"] = study
                    msg["study_entry"] = db.add_study(user["id"], study["subject"], study["minutes"], ev.text)
            await ws.send_json(msg)

    async def ticker():
        while not closed.is_set():
            await send_events(pipe.poll())
            msg = timer.tick()
            if msg:
                await ws.send_json({"type": "timer_done", "text": msg})
            await ws.send_json(state_message(pipe, timer, last_latency[0]))
            await asyncio.sleep(STATE_INTERVAL)

    task = asyncio.create_task(ticker())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                events = pipe.process(pcm)
                await send_events(events)
            elif msg.get("text"):
                text = msg["text"]
                if text.startswith("mode:") and text[5:] in MODES:
                    pipe.set_mode(text[5:])
    except WebSocketDisconnect:
        pass
    finally:
        closed.set()
        task.cancel()
        pipe.close()


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--asr", default="hybrid", choices=["hybrid", "vosk", "whisper-tiny", "whisper-base", "none"],
                    help="hybrid = Vosk untuk teks sementara + Whisper tiny untuk teks final")
    args = ap.parse_args()
    os.environ["FOCUS_ASR"] = args.asr
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
