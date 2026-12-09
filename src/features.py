import numpy as np

from . import config

PRE_EMPHASIS = 0.97
FRAME_LEN = 400
HOP_LEN = 160
N_FFT = 512
N_MELS = 40
N_MFCC = 13
DELTA_N = 2
LOG_FLOOR = 1e-10


def pre_emphasis(x, coef=PRE_EMPHASIS):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    return np.concatenate(([x[0]], x[1:] - coef * x[:-1]))


def frame_signal(x, frame_len=FRAME_LEN, hop_len=HOP_LEN):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n_frames = 1 + (len(x) - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return x[idx]


def hamming(n):
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / n)


def power_spectrum(frames, n_fft=N_FFT):
    windowed = frames * hamming(frames.shape[1])
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    return spec.real ** 2 + spec.imag ** 2


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr=config.SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=None):
    fmax = sr / 2.0 if fmax is None else fmax
    fft_freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    hz_points = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(fft_freqs)))
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (fft_freqs - left) / (center - left)
        falling = (right - fft_freqs) / (right - center)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


_FB_CACHE = {}


def _cached_filterbank(sr):
    if sr not in _FB_CACHE:
        _FB_CACHE[sr] = mel_filterbank(sr=sr)
    return _FB_CACHE[sr]


def logmel(x, sr=config.SAMPLE_RATE):
    power = power_spectrum(frame_signal(pre_emphasis(x)))
    mel = power @ _cached_filterbank(sr).T
    return (10.0 * np.log10(np.maximum(mel, LOG_FLOOR))).astype(np.float32)


def dct_matrix(n_in, n_out):
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    basis = np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_in)) * np.sqrt(2.0 / n_in)
    basis[0] /= np.sqrt(2.0)
    return basis


def dct2(x, n_out=N_MFCC):
    x = np.asarray(x, dtype=np.float64)
    return x @ dct_matrix(x.shape[-1], n_out).T


def delta(feat, n=DELTA_N):
    feat = np.asarray(feat, dtype=np.float64)
    padded = np.pad(feat, ((n, n), (0, 0)), mode="edge")
    t = len(feat)
    num = sum(i * (padded[n + i:n + i + t] - padded[n - i:n - i + t]) for i in range(1, n + 1))
    return num / (2.0 * sum(i * i for i in range(1, n + 1)))


def cmvn(feat, eps=1e-8):
    feat = np.asarray(feat, dtype=np.float64)
    return (feat - feat.mean(axis=0)) / (feat.std(axis=0) + eps)


def mfcc(x, sr=config.SAMPLE_RATE, normalize=True):
    c = dct2(logmel(x, sr))
    d1 = delta(c)
    d2 = delta(d1)
    feat = np.hstack([c, d1, d2])
    return (cmvn(feat) if normalize else feat).astype(np.float32)
