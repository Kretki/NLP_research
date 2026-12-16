"""Локальная разметка JSONL с атомарной записью CSV."""

import argparse
import csv
import json
import math
import os
import tempfile
import time
from pathlib import Path

for thread_setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[thread_setting] = "1" if thread_setting.startswith("OPENBLAS") else "6"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_detector(compute_device="auto", prediction_model="ensemble", run_mode="strict"):
    import torch

    from detector.inference import WebDetector

    if compute_device == "auto":
        compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    if compute_device not in ("cpu", "cuda"):
        raise ValueError("Допустимые устройства — cpu, cuda и auto.")
    if prediction_model == "control":
        if run_mode != "strict":
            raise ValueError("Контрольная модель поддерживает только фиксированный порог.")
        return WebDetector(compute_device)
    if prediction_model != "ensemble":
        raise ValueError("Неизвестный детектор")
    from detector.ensemble import Stack

    return Stack(compute_device, run_mode)


def predict(input_path, output_path, detector=None):
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError("Для входных и выходных данных требуются разные файлы.")
    active_detector = detector or load_detector()
    seen_ids = set()
    document_ids = []
    document_texts = []
    temporary_path = None

    def flush():
        if not document_ids:
            return
        prediction_scores = active_detector.predict(document_texts)
        started_at = time.monotonic()
        for document_id, document_score in zip(document_ids, prediction_scores, strict=True):
            if not math.isfinite(document_score):
                raise ValueError("Оценка модели равна NaN или бесконечности.")
            csv_writer.writerow(
                [
                    document_id,
                    repr(float(document_score)),
                    int(document_score >= active_detector.threshold),
                ]
            )
        if hasattr(active_detector, "timing_stats") and isinstance(active_detector.timing_stats, dict):
            active_detector.timing_stats["csv_s"] = (
                active_detector.timing_stats.get("csv_s", 0) + time.monotonic() - started_at
            )
        document_ids.clear()
        document_texts.clear()

    try:
        with (
            open(input_path, encoding="utf-8-sig") as input_stream,
            tempfile.NamedTemporaryFile(
                dir=Path(output_path).parent, mode="w", encoding="utf-8", newline="", delete=False
            ) as output_stream,
        ):
            temporary_path = Path(output_stream.name)
            csv_writer = csv.writer(output_stream)
            csv_writer.writerow(["id", "score", "pred"])
            for line_number, input_line in enumerate(input_stream, 1):
                try:
                    input_row = json.loads(input_line)
                    document_id, document_text = input_row["id"], input_row["text"]
                    if (
                        not isinstance(document_id, str)
                        or not isinstance(document_text, str)
                        or document_id in seen_ids
                    ):
                        raise ValueError
                except (KeyError, ValueError, TypeError) as caught_error:
                    raise ValueError(
                        f"В строке {line_number} ожидаются уникальный строковый id и строковое поле text."
                    ) from caught_error
                document_ids.append(document_id)
                seen_ids.add(document_id)
                document_texts.append(document_text)
                if len(document_ids) >= 32:
                    flush()
            flush()
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--input", required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    argument_parser.add_argument("--model", choices=["ensemble", "control"], default="ensemble")
    argument_parser.add_argument(
        "--mode", choices=["strict", "global", "f1", "precision"], default="strict"
    )
    argument_parser.add_argument(
        "--profile", help="Сохранение времени работы и расхода памяти PyTorch в JSON"
    )
    arguments = argument_parser.parse_args()
    if arguments.profile and Path(arguments.profile).resolve() in (
        Path(arguments.input).resolve(),
        Path(arguments.output).resolve(),
    ):
        argument_parser.error("Для профиля требуется отдельный файл.")
    detector = load_detector(arguments.device, arguments.model, arguments.mode)
    predict(arguments.input, arguments.output, detector)
    if arguments.profile:
        Path(arguments.profile).write_text(json.dumps(detector.profile(), indent=2))
