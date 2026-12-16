import re

import numpy as np

from .torch_model import TorchDetector, project_root

config_path = project_root / "models/detector/selected.json"


def script_group(document_text):
    document_text = (
        document_text[:2400] + document_text[-2400:] if len(document_text) > 4800 else document_text
    )
    letter_count = sum(character.isalpha() for character in document_text)
    return (
        "ru"
        if letter_count and len(re.findall(r"[а-яёА-ЯЁ]", document_text)) > 0.6 * letter_count
        else "default"
    )


def adjust(document_texts, raw_scores, calibration):
    prediction_scores = []
    for document_text, prediction_score in zip(document_texts, raw_scores, strict=True):
        if not document_text.strip():
            prediction_scores.append(0.0)
            continue
        branch_spec = calibration[script_group(document_text)]
        prediction_scores.append(
            1.0 + (float(prediction_score) - branch_spec["cut"]) / branch_spec["scale"]
        )
    return np.array(prediction_scores, dtype=float)


class WebDetector(TorchDetector):
    def __init__(web_detector, compute_device="cuda", configuration=config_path):
        super().__init__(compute_device, configuration)
        if web_detector.threshold != 1.0 or web_detector.model_config["format"] != 2:
            raise ValueError("Некорректная калибровка детектора.")

    def predict(web_detector, document_texts):
        return adjust(
            document_texts, super().predict(document_texts), web_detector.model_config["calibration"]
        )
