import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from detector.classic import bounded, fixed_windows

project_root = Path(__file__).resolve().parents[1]


class Detector:
    def __init__(detector_instance):
        model_config = json.loads((project_root / "models/selected.json").read_text())
        detector_instance.model_name = model_config["model"]
        detector_instance.threshold = model_config["threshold"]
        weights_path = project_root / "models" / (detector_instance.model_name + ".joblib")
        if hashlib.sha256(weights_path.read_bytes()).hexdigest() != model_config["sha256"]:
            raise ValueError("Контрольная сумма весов детектора не совпадает.")
        detector_instance.prediction_model = joblib.load(weights_path)

    def predict(detector_instance, document_texts):
        if not document_texts:
            return np.array([])
        if detector_instance.model_name in ("matched", "fixed", "fixed_hybrid"):
            text_blocks = [fixed_windows(input_text) for input_text in document_texts]
            prediction_score = detector_instance.prediction_model.decision_function(
                [window_text for document_windows in text_blocks for window_text in document_windows]
            )
            return np.array(
                [
                    window_scores.mean()
                    for window_scores in np.split(
                        prediction_score, np.cumsum(list(map(len, text_blocks)))[:-1]
                    )
                ]
            )
        return detector_instance.prediction_model.decision_function(bounded(document_texts))
