import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import config
from src.model import Model1, SmallCNN, count_params
from src.train import augment

N = config.MODEL_INPUT_SAMPLES


def test_cnn_output_shape():
    net = SmallCNN().eval()
    out = net(torch.zeros(4, 1, 148, 39))
    assert out.shape == (4, len(config.CLASSES))
    out = net(torch.zeros(2, 1, 148, 40))
    assert out.shape == (2, len(config.CLASSES))


def test_cnn_is_small():
    assert count_params(SmallCNN()) < 100_000


def test_save_load_predict(tmp_path):
    torch.manual_seed(0)
    m = Model1(SmallCNN(), "mfcc")
    path = tmp_path / "m.pt"
    m.save(path)
    loaded = Model1.load(path)
    x = (0.1 * np.random.default_rng(0).standard_normal(N)).astype(np.float32)
    p1, p2 = m.predict(x), loaded.predict(x)
    assert list(p1) == config.CLASSES
    assert abs(sum(p1.values()) - 1) < 1e-5
    np.testing.assert_allclose(list(p1.values()), list(p2.values()), atol=1e-6)


def test_predict_accepts_any_length():
    m = Model1(SmallCNN(), "logmel")
    for n in (8000, N, 40000):
        probs = m.predict(np.zeros(n, dtype=np.float32))
        assert len(probs) == len(config.CLASSES)


def test_augment_keeps_length_and_range():
    rng = np.random.default_rng(0)
    x = (0.5 * np.sin(np.arange(N) / 10.0)).astype(np.float32)
    pool = [(0.01 * rng.standard_normal(20000)).astype(np.float32)]
    for _ in range(20):
        a = augment(x, rng, pool)
        assert a.shape == x.shape and a.dtype == np.float32
        assert np.max(np.abs(a)) <= 1.0
