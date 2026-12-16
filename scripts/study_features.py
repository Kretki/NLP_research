"""Вычисление признаков с проверкой кэша."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from detector.study import local_scores, partial_model, project_root, route, specialist, style, view
from scripts.study_data import dataset_dir, digest, read, uid

base_models = {"partial": "mmBERT-small-partial", "rank": "paired-rank", "control": "detector"}
cache_dir = dataset_dir / "features"
cache_dir.mkdir(exist_ok=True)


def cache_key(source_name, branch_name, run_mode="canonical", precision="float32", window_width=192):
    file_paths = [
        dataset_dir / (source_name + ".jsonl"),
        Path("detector/study.py"),
        Path("detector/torch_model.py"),
        Path("detector/classic.py"),
    ]
    if branch_name in base_models:
        file_paths += [project_root / "models/gpu" / (base_models[branch_name] + ".safetensors")]
        file_paths += list((project_root / "models/base/mmBERT-small").glob("*.json"))
        if branch_name == "partial":
            file_paths += [project_root / "models/base/mmBERT-small/pytorch_model.bin"]
    elif branch_name.startswith("E"):
        from scripts.study_train import recipe

        model_config = recipe(branch_name)
        base_model = project_root / "models/base" / model_config["base"]
        file_paths += [
            project_root / "models/study" / (branch_name + ".safetensors"),
            *base_model.glob("*.json"),
        ]
        if model_config["mode"] != "full":
            file_paths.append(base_model / "pytorch_model.bin")
        branch_name += json.dumps(model_config, sort_keys=True)
    elif branch_name != "style":
        file_paths += list((dataset_dir / branch_name).glob("*.json")) + [
            dataset_dir / branch_name / "model.safetensors"
        ]
    return uid(
        str(
            [branch_name, run_mode, precision, window_width]
            + [digest(feature_path) for feature_path in sorted(file_paths)]
        )
    )


def get(source_name, branch_name, run_mode="canonical", precision="float32", window_width=192):
    return cache_dir / f"{source_name}-{run_mode}-{branch_name}-{precision}-{window_width}.npz"


def load(source_name, branch_name, **parameters):
    with np.load(get(source_name, branch_name, **parameters)) as feature_archive:
        if feature_archive["key"].item() != cache_key(source_name, branch_name, **parameters):
            raise ValueError(
                f"Устарели признаки {source_name} для модели {branch_name}. Требуется повторный расчёт."
            )
        return feature_archive["x"]


def run(
    source_names,
    branches,
    run_mode="canonical",
    precision="float32",
    window_width=192,
    compute_device="cuda",
):
    import gc

    import torch

    for branch_name in branches:
        prediction_model = None
        for data_source in source_names:
            file_path = get(data_source, branch_name, run_mode, precision, window_width)
            lookup_key = cache_key(data_source, branch_name, run_mode, precision, window_width)
            if file_path.is_file():
                with np.load(file_path) as cached_features:
                    if cached_features["key"].item() == lookup_key:
                        continue
            if compute_device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            document_texts = [
                view(source_record["text"], run_mode)
                for source_record in read(dataset_dir / (data_source + ".jsonl"))
            ]
            branch_start = time.monotonic()
            if branch_name in base_models and prediction_model is None:
                prediction_model = partial_model(base_models[branch_name], compute_device)
            if branch_name not in base_models and branch_name != "style" and prediction_model is None:
                prediction_model = specialist(dataset_dir / branch_name, compute_device)
            extraction_start = time.monotonic()
            if branch_name in base_models:
                prediction_scores = local_scores(
                    prediction_model,
                    document_texts,
                    window_width,
                    2 if branch_name == "rank" else 3,
                    batch_size=32 if window_width <= 256 else max(1, 4096 // window_width),
                )
            elif branch_name == "style":
                prediction_scores = style(document_texts)
            else:
                prediction_scores = route(
                    prediction_model, document_texts, branch_name, compute_device, precision
                )
            assert np.isfinite(prediction_scores).all()
            end_offset = time.monotonic()
            temporary_path = file_path.with_suffix(".partial.npz")
            np.savez(temporary_path, key=lookup_key, x=prediction_scores)
            temporary_path.replace(file_path)
            input_row = dict(
                key=lookup_key,
                dataset=data_source,
                branch=branch_name,
                mode=run_mode,
                precision=precision,
                width=window_width,
                n=len(document_texts),
                load=extraction_start - branch_start,
                elapsed=end_offset - extraction_start,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                vram=torch.cuda.max_memory_allocated() / 2**20 if compute_device == "cuda" else 0,
            )
            print(input_row, flush=True)
            with (dataset_dir / "timing.jsonl").open("a") as output_stream:
                print(json.dumps(input_row), file=output_stream)
        del prediction_model
        gc.collect()
        if compute_device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("sources")
    argument_parser.add_argument("--branches", default="partial,rank,control,ruai,voi")
    argument_parser.add_argument("--mode", default="canonical")
    argument_parser.add_argument("--device", default="cuda")
    argument_parser.add_argument("--precision", default="float32")
    argument_parser.add_argument("--width", type=int, default=192)
    arguments = argument_parser.parse_args()
    run(
        arguments.sources.split(","),
        arguments.branches.split(","),
        arguments.mode,
        arguments.precision,
        arguments.width,
        arguments.device,
    )
