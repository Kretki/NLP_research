"""Локальный ансамбль с выбором моделей по письменности."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import json
import time

import numpy as np

from detector.fusion import cat_score, combine, counts, lex_score
from detector.study import (
    language,
    local_scores,
    partial_model,
    project_root,
    route,
    specialist,
    style,
    view,
)

ensemble_dir = project_root / "models/study/ensemble"
base_models = {"partial": "mmBERT-small-partial", "rank": "paired-rank", "control": "detector"}


class TimedTokenizer:
    def __init__(timed_tokenizer, tokenizer, timing_owner):
        timed_tokenizer.tokenizer = tokenizer
        timed_tokenizer.timing_owner = timing_owner

    def __call__(timed_tokenizer, *arguments, **keyword_arguments):
        started_at = time.monotonic()
        tokenized_batch = timed_tokenizer.tokenizer(*arguments, **keyword_arguments)
        timed_tokenizer.timing_owner.timing_stats["tokenize_s"] += time.monotonic() - started_at
        if keyword_arguments.get("return_tensors") == "pt":
            timed_tokenizer.timing_owner.token_count += int(tokenized_batch.attention_mask.sum())
        else:
            timed_tokenizer.timing_owner.token_count += sum(map(len, tokenized_batch.input_ids))
        return tokenized_batch

    def __getattr__(timed_tokenizer, attribute_name):
        return getattr(timed_tokenizer.tokenizer, attribute_name)


def decision(prediction_scores, language_routes, decision_rules, run_mode):
    if run_mode == "strict":
        score_shift = np.asarray([decision_rules[route_name] for route_name in language_routes])
    elif run_mode == "global":
        score_shift = decision_rules["strict"]
    elif run_mode in ("precision", "f1"):
        score_shift = decision_rules[run_mode]
    else:
        raise ValueError("Неизвестный режим классификации.")
    return np.asarray(prediction_scores) - score_shift + 1.0


class Stack:
    threshold = 1.0

    def __init__(ensemble, compute_device="cpu", run_mode="strict"):
        from detector.torch_model import Encoder, digest

        started_at = time.monotonic()
        ensemble.compute_device = compute_device
        ensemble.decision_mode = run_mode
        ensemble.model_config = json.loads((ensemble_dir / "manifest.json").read_text())
        ensemble.timing_stats = {"tokenize_s": 0.0}
        ensemble.branch_models = {}
        ensemble.document_count = 0
        ensemble.token_count = 0
        ensemble.branch_spec = ensemble.model_config["spec"]
        ensemble.branch_names = [
            branch_name.removesuffix("_mil") for branch_name in ensemble.branch_spec
        ]
        for asset_path, expected in ensemble.model_config["files"].items():
            if not (project_root / asset_path).is_file():
                raise FileNotFoundError(
                    f"Отсутствует файл {asset_path}. Порядок установки весов приведён в README.md."
                )
            if digest(project_root / asset_path) != expected:
                raise ValueError(f"Контрольная сумма файла {asset_path} не совпадает.")
        ensemble.timing_stats["checksums_s"] = time.monotonic() - started_at
        with np.load(ensemble_dir / "trees.npz") as weight_archive:
            ensemble.tree_parameters = dict(weight_archive)
        for branch_name in ensemble.branch_names:
            start_time = time.monotonic()
            if branch_name in ["word", "char"]:
                with np.load(ensemble_dir / (branch_name + ".npz")) as weight_archive:
                    ensemble.branch_models[branch_name] = dict(weight_archive)
            elif branch_name in base_models:
                ensemble.branch_models[branch_name] = partial_model(
                    base_models[branch_name], compute_device
                )
            elif branch_name in ["E5", "E5full", "E5strong"]:
                encoder_model = Encoder(
                    dict(
                        base="mmBERT-small",
                        mode="partial" if branch_name == "E5" else "full",
                        pool="mean",
                        tokens=192,
                        windows=1,
                        prefix="",
                    ),
                    restoring=True,
                )
                encoder_model.restore(project_root / "models/study" / (branch_name + ".safetensors"))
                ensemble.branch_models[branch_name] = encoder_model.to(compute_device).eval()
            elif branch_name != "style":
                ensemble.branch_models[branch_name] = specialist(
                    project_root / "data/study" / branch_name, compute_device
                )
            if branch_name in base_models or branch_name.startswith("E"):
                window_tokenizer = ensemble.branch_models[branch_name].tokenize
                window_tokenizer.tokenizer = TimedTokenizer(window_tokenizer.tokenizer, ensemble)
            elif branch_name in ["frida", "voi", "ruai"]:
                tokenizer, neural_model = ensemble.branch_models[branch_name]
                ensemble.branch_models[branch_name] = (
                    TimedTokenizer(tokenizer, ensemble),
                    neural_model,
                )
            ensemble.timing_stats["load_" + branch_name] = time.monotonic() - start_time
        ensemble.timing_stats["load_s"] = time.monotonic() - started_at

    def predict(ensemble, document_texts):
        if not document_texts:
            return np.array([])
        from detector.torch_model import infer

        started_at = time.monotonic()
        normalized_texts = [view(source_text) for source_text in document_texts]
        ensemble.document_count += len(normalized_texts)

        def record(timer_name, start_time):
            ensemble.timing_stats[timer_name] = (
                ensemble.timing_stats.get(timer_name, 0.0) + time.monotonic() - start_time
            )

        record("normalize_s", started_at)
        feature_arrays = {}
        for branch_name in ensemble.branch_names:
            branch_start = time.monotonic()
            if branch_name in base_models:
                branch_scores = local_scores(
                    ensemble.branch_models[branch_name],
                    normalized_texts,
                    192,
                    2 if branch_name == "rank" else 3,
                )
            elif branch_name in ["char", "word"]:
                branch_scores = lex_score(
                    counts(normalized_texts, branch_name), ensemble.branch_models[branch_name]
                )[:, None]
            elif branch_name == "style":
                branch_scores = style(normalized_texts)
            elif branch_name in ["E5", "E5full", "E5strong"]:
                encoder_model = ensemble.branch_models[branch_name]
                branch_scores = infer(
                    encoder_model, encoder_model.tokenize(normalized_texts), batch_size=64
                )[:, None]
            else:
                branch_scores = route(
                    ensemble.branch_models[branch_name],
                    normalized_texts,
                    branch_name,
                    ensemble.compute_device,
                )
            record("run_" + branch_name, branch_start)
            feature_arrays[branch_name] = branch_scores
        branch_start = time.monotonic()
        tree_scores = cat_score(combine(feature_arrays, ensemble.branch_spec), ensemble.tree_parameters)
        adjusted_scores = decision(
            tree_scores,
            [language(sample_record) for sample_record in normalized_texts],
            ensemble.model_config["rules"],
            ensemble.decision_mode,
        )
        adjusted_scores[[not sample_record for sample_record in normalized_texts]] = 0.0
        record("meta_s", branch_start)
        record("predict_s", started_at)
        return adjusted_scores

    def profile(ensemble):
        import torch

        return dict(
            model=ensemble.model_config["model"],
            mode=ensemble.decision_mode,
            device=ensemble.compute_device,
            docs=ensemble.document_count,
            tokenized_tokens=ensemble.token_count,
            peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20
            if ensemble.compute_device == "cuda"
            else 0,
            reserved_vram_mib=torch.cuda.max_memory_reserved() / 2**20
            if ensemble.compute_device == "cuda"
            else 0,
            **ensemble.timing_stats,
        )
