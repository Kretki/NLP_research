import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from detector.classic import bounded, fixed_windows

ROOT = Path(__file__).resolve().parents[1]


class Detector:
    def __init__(self):
        cfg = json.loads((ROOT / "models/selected.json").read_text())
        self.name = cfg["model"]
        self.threshold = cfg["threshold"]
        p = ROOT / "models" / (self.name + ".joblib")
        if hashlib.sha256(p.read_bytes()).hexdigest() != cfg["sha256"]:
            raise ValueError("Detector weights checksum mismatch")
        self.model = joblib.load(p)

    def predict(self, texts):
        if not texts:
            return np.array([])
        if self.name in ("matched", "fixed", "fixed_hybrid"):
            blocks = [fixed_windows(s) for s in texts]
            score = self.model.decision_function([s for b in blocks for s in b])
            return np.array([s.mean() for s in np.split(score, np.cumsum(list(map(len, blocks)))[:-1])])
        return self.model.decision_function(bounded(texts))
