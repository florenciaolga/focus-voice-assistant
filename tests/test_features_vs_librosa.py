import numpy as np
import pytest

librosa = pytest.importorskip("librosa")

from src import config
from src import features as F
from src.data import fix_length, list_clips, load_clip

SR = config.SAMPLE_RATE
WIN_OFFSET = (F.N_FFT - F.FRAME_LEN) // 2
N = F.DELTA_N


def synthetic():
    rng = np.random.default_rng(0)
    t = np.arange(config.MODEL_INPUT_SAMPLES) / SR
    chirp = 0.3 * np.sin(2 * np.pi * (200 + 1500 * t) * t)
    return (chirp + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


def signals():
    out = [("synthetic", synthetic())]
    items = [it for it in list_clips() if it["label"] != "silence"]
    by_speaker = {}
    for it in items:
        by_speaker.setdefault(it["speaker"], []).append(it)
    for spk in sorted(by_speaker):
        picks = by_speaker[spk][:: max(1, len(by_speaker[spk]) // 4)][:4]
        out += [(p["path"].name, fix_length(load_clip(p["path"]))) for p in picks]
    return out


SIGNALS = signals()
IDS = [name for name, _ in SIGNALS]


def librosa_logmel(x):
    y = np.pad(F.pre_emphasis(x), (WIN_OFFSET, 0))
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=F.N_FFT, hop_length=F.HOP_LEN, win_length=F.FRAME_LEN,
        window="hamming", center=False, power=2.0, n_mels=F.N_MELS, htk=True, norm=None,
    )
    return librosa.power_to_db(S, ref=1.0, amin=F.LOG_FLOOR, top_db=None)


def per_coef_corr(a, b):
    return np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(a.shape[1])])


def test_shapes():
    x = synthetic()
    assert F.pre_emphasis(x).shape == (24000,)
    assert F.frame_signal(F.pre_emphasis(x)).shape == (148, 400)
    assert F.power_spectrum(F.frame_signal(x)).shape == (148, 257)
    assert F.mel_filterbank().shape == (40, 257)
    assert F.logmel(x).shape == (148, 40)
    assert F.mfcc(x).shape == (148, 39)


def test_hamming_matches_librosa_window():
    ref = librosa.filters.get_window("hamming", F.FRAME_LEN, fftbins=True)
    np.testing.assert_allclose(F.hamming(F.FRAME_LEN), ref, atol=1e-12)


def test_mel_filterbank_matches_librosa():
    ref = librosa.filters.mel(sr=SR, n_fft=F.N_FFT, n_mels=F.N_MELS, htk=True, norm=None)
    np.testing.assert_allclose(F.mel_filterbank(), ref, atol=1e-5)


@pytest.mark.parametrize("name,x", SIGNALS, ids=IDS)
def test_logmel_matches_librosa(name, x):
    ours = F.logmel(x)
    ref = librosa_logmel(x).T
    assert ours.shape == ref.shape
    assert np.max(np.abs(ours - ref)) < 0.05


@pytest.mark.parametrize("name,x", SIGNALS, ids=IDS)
def test_mfcc_matches_librosa(name, x):
    ours = F.dct2(F.logmel(x))
    ref = librosa.feature.mfcc(S=librosa_logmel(x), n_mfcc=F.N_MFCC, dct_type=2, norm="ortho").T
    assert ours.shape == ref.shape
    assert per_coef_corr(ours, ref).min() > 0.999


@pytest.mark.parametrize("name,x", SIGNALS, ids=IDS)
def test_delta_matches_librosa(name, x):
    c = F.dct2(F.logmel(x))
    d1, d2 = F.delta(c), F.delta(F.delta(c))
    ref1 = librosa.feature.delta(c.T, width=2 * N + 1, order=1).T
    ref2 = librosa.feature.delta(ref1.T, width=2 * N + 1, order=1).T
    np.testing.assert_allclose(d1[N:-N], ref1[N:-N], atol=1e-3)
    np.testing.assert_allclose(d2[2 * N:-2 * N], ref2[2 * N:-2 * N], atol=1e-3)


def test_cmvn_normalizes():
    feat = F.mfcc(synthetic())
    np.testing.assert_allclose(feat.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(feat.std(axis=0), 1, atol=1e-3)


def test_report_correlation(capsys):
    rows = []
    for name, x in SIGNALS:
        ours = F.dct2(F.logmel(x))
        ref = librosa.feature.mfcc(S=librosa_logmel(x), n_mfcc=F.N_MFCC, dct_type=2, norm="ortho").T
        rows.append(per_coef_corr(ours, ref))
    corr = np.array(rows)
    with capsys.disabled():
        print("\nKorelasi MFCC manual vs librosa (%d sinyal)" % len(SIGNALS))
        print("  per koefisien (min): " + " ".join("%.4f" % v for v in corr.min(axis=0)))
        print("  rata-rata: %.6f | minimum: %.6f" % (corr.mean(), corr.min()))
