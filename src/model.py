import numpy as np
import torch
from torch import nn

from . import config, data
from .dataset import extract


def conv_block(c_in, c_out, pool=True):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class SmallCNN(nn.Module):
    def __init__(self, n_classes=len(config.CLASSES), channels=(16, 32, 64), dropout=0.3):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            *conv_block(1, c1), *conv_block(c1, c2), *conv_block(c2, c3, pool=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c3, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(net):
    return sum(p.numel() for p in net.parameters())


class Model1:
    def __init__(self, net, feature="mfcc", classes=None):
        self.net = net.eval()
        self.feature = feature
        self.classes = list(classes or config.CLASSES)

    def save(self, path):
        torch.save({"state_dict": self.net.state_dict(), "feature": self.feature, "classes": self.classes,
                    "input_samples": config.MODEL_INPUT_SAMPLES, "sample_rate": config.SAMPLE_RATE}, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu")
        if ckpt["input_samples"] != config.MODEL_INPUT_SAMPLES or ckpt["sample_rate"] != config.SAMPLE_RATE:
            raise ValueError("model dilatih dengan input berbeda dari config.py")
        net = SmallCNN(n_classes=len(ckpt["classes"]))
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, ckpt["feature"], ckpt["classes"])

    def features_of(self, audio):
        return extract(data.fix_length(np.asarray(audio, dtype=np.float32)), self.feature)

    @torch.no_grad()
    def predict_proba(self, audios):
        feats = np.stack([self.features_of(a) for a in audios])
        logits = self.net(torch.from_numpy(feats).unsqueeze(1))
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, audio):
        probs = self.predict_proba([audio])[0]
        return {c: float(p) for c, p in zip(self.classes, probs)}
