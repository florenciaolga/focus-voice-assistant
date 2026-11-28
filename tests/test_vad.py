import numpy as np

from src import vad

SR = 16000


def noise(seconds, level=0.001, seed=0):
    return (level * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


def tone(seconds, freq=300.0, level=0.2):
    t = np.arange(int(seconds * SR)) / SR
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def with_burst(signal, start_s, burst):
    out = signal.copy()
    i = int(start_s * SR)
    out[i:i + len(burst)] += burst
    return out


def test_frame_shapes():
    x = noise(1.0)
    assert vad.frame_energy_db(x).shape == (98,)
    assert vad.frame_zcr(x).shape == (98,)


def test_zcr_values():
    assert vad.frame_zcr(tone(0.1, freq=100))[0] < 0.05
    assert vad.frame_zcr(noise(0.1, level=0.1))[0] > 0.4


def test_noise_only_has_no_speech():
    assert vad.detect(noise(2.0)) == []


def test_digital_silence_has_no_speech():
    assert vad.detect(np.zeros(2 * SR, dtype=np.float32)) == []


def test_single_word_detected_with_margins():
    x = with_burst(noise(2.0), 0.6, tone(0.5))
    segs = vad.detect(x)
    assert len(segs) == 1
    s, e = segs[0]
    assert 0.45 * SR <= s <= 0.6 * SR
    assert 1.1 * SR <= e <= 1.25 * SR


def test_short_click_ignored():
    x = with_burst(noise(2.0), 1.0, tone(0.05))
    assert vad.detect(x) == []


def test_short_pause_merges_long_pause_splits():
    word = tone(0.3)
    merged = with_burst(with_burst(noise(3.0), 0.5, word), 0.95, word)
    split = with_burst(with_burst(noise(3.0), 0.5, word), 1.4, word)
    assert len(vad.detect(merged)) == 1
    assert len(vad.detect(split)) == 2


def test_fricative_caught_by_zcr():
    rng = np.random.default_rng(1)
    hiss = rng.standard_normal(int(0.3 * SR))
    hiss = np.diff(hiss, prepend=0.0)
    floor_db = vad.estimate_floor(vad.frame_energy_db(noise(2.0)))
    level = 10 ** ((floor_db + 7) / 20) / np.sqrt(np.mean(hiss ** 2))
    x = with_burst(noise(2.0), 0.8, (level * hiss).astype(np.float32))
    assert len(vad.detect(x)) == 1


def test_streaming_matches_offline():
    x = with_burst(with_burst(noise(4.0), 1.5, tone(0.4)), 2.6, tone(0.6))
    offline = vad.detect(x)
    v = vad.StreamingVAD()
    events = []
    for i in range(0, len(x), 1600):
        events += v.process(x[i:i + 1600])
    events += v.flush()
    starts = [e for e in events if e[0] == "speech_start"]
    ends = [e for e in events if e[0] == "speech_end"]
    assert len(starts) == len(ends) == len(offline) == 2
    for (s, e), ev in zip(offline, ends):
        assert abs(len(ev[2]) - (e - s)) <= 0.03 * SR


def test_streaming_segment_contains_word():
    word = tone(0.5)
    x = with_burst(noise(3.0), 1.5, word)
    v = vad.StreamingVAD()
    events = []
    for i in range(0, len(x), 1600):
        events += v.process(x[i:i + 1600])
    ends = [e for e in events if e[0] == "speech_end"]
    assert len(ends) == 1
    seg = ends[0][2]
    assert len(seg) >= len(word)
    assert np.max(np.abs(seg)) > 0.15


def test_streaming_memory_bounded():
    v = vad.StreamingVAD()
    x = noise(30.0)
    for i in range(0, len(x), 1600):
        v.process(x[i:i + 1600])
    assert len(v.audio) < SR
