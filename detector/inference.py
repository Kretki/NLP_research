"""Offline detector inference. The routing decision depends exclusively on the text."""

import re

import numpy as np

from .torch_model import ROOT, TorchDetector

MODEL_CONFIG = ROOT / "models/detector/selected.json"


def script_group(text):
    # Bound CPU cost for extreme documents in the same way as the encoder.
    text = text[:2400] + text[-2400:] if len(text) > 4800 else text
    letters = sum(ch.isalpha() for ch in text)
    return "ru" if letters and len(re.findall(r"[а-яёА-ЯЁ]", text)) > 0.6 * letters else "default"


def adjust(texts, raw, calibration):
    scores = []
    for text, score in zip(texts, raw, strict=True):
        if not text.strip():
            scores.append(0.0)
            continue
        spec = calibration[script_group(text)]
        scores.append(1.0 + (float(score) - spec["cut"]) / spec["scale"])
    return np.array(scores, dtype=float)


class WebDetector(TorchDetector):
    def __init__(self, device="cuda", config=MODEL_CONFIG):
        super().__init__(device, config)
        if self.threshold != 1.0 or self.cfg["format"] != 2:
            raise ValueError("Invalid detector calibration")

    def predict(self, texts):
        return adjust(texts, super().predict(texts), self.cfg["calibration"])
