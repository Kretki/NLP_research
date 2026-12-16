"""Подготовка окон, обучение и применение энкодера."""

import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "models/gpu"


def digest(file_path):
    with open(file_path, "rb") as input_stream:
        return hashlib.file_digest(input_stream, "sha256").hexdigest()


def sync(compute_device):
    if compute_device == "cuda":
        torch.cuda.synchronize()


def segments(input_size, window_width, max_count=3):
    """Разнесённые окна без пересечения."""
    window_count = min(max_count, max(1, (input_size + window_width - 1) // window_width))
    if window_count * window_width >= input_size:
        return [
            slice(
                window_index * input_size // window_count,
                (window_index + 1) * input_size // window_count,
            )
            for window_index in range(window_count)
        ]
    if window_count == 1:
        return [slice(0, window_width)]
    positions = [
        window_index * (input_size - window_width) // (window_count - 1)
        for window_index in range(window_count)
    ]
    return [slice(window_start, window_start + window_width) for window_start in positions]


class TokenWindows:
    def __init__(window_builder, tokenizer_path, token_budget, window_limit, prompt_prefix):
        window_builder.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        window_builder.window_count = window_limit
        window_builder.prefix_tokens = (
            window_builder.tokenizer.encode(prompt_prefix, add_special_tokens=False)
            if prompt_prefix
            else []
        )
        window_builder.start_token_id, window_builder.end_token_id = window_builder.tokenizer.encode(
            "", add_special_tokens=True
        )
        window_builder.window_width = token_budget - 2 - len(window_builder.prefix_tokens)
        if window_builder.window_width < 1 or window_limit not in (1, 2, 3):
            raise ValueError("Недопустимое число окон или токенов.")
        window_builder.padding_id = window_builder.tokenizer.pad_token_id

    def __call__(window_builder, document_texts):
        if not document_texts:
            return []
        text_pieces = []
        piece_counts = []
        for document_text in document_texts:
            text_parts = (
                segments(len(document_text), 2400, window_builder.window_count)
                if len(document_text) > 7200
                else [slice(None)]
            )
            piece_counts.append(len(text_parts))
            for data_partition in text_parts:
                normalized_text = unicodedata.normalize("NFC", document_text[data_partition])
                text_pieces.append(re.sub(r"\s+", " ", normalized_text).strip())
        token_stream = iter(
            window_builder.tokenizer(text_pieces, add_special_tokens=False, verbose=False)["input_ids"]
        )
        tokenized_documents = []
        for part_count in piece_counts:
            token_chunks = []
            for part_index in range(part_count):
                piece_tokens = next(token_stream)
                if part_count == 1:
                    token_chunks.extend(
                        piece_tokens[window_slice]
                        for window_slice in segments(
                            len(piece_tokens), window_builder.window_width, window_builder.window_count
                        )
                    )
                else:
                    token_offset = (
                        part_index
                        * max(0, len(piece_tokens) - window_builder.window_width)
                        // (part_count - 1)
                    )
                    token_chunks.append(
                        piece_tokens[token_offset : token_offset + window_builder.window_width]
                    )
            tokenized_documents.append(
                [
                    [window_builder.start_token_id]
                    + window_builder.prefix_tokens
                    + token_chunk
                    + [window_builder.end_token_id]
                    for token_chunk in token_chunks
                ]
            )
        return tokenized_documents


def padded(tokenized_documents, padding_id, compute_device):
    text_windows = [token_window for document in tokenized_documents for token_window in document]
    window_width = (max(map(len, text_windows)) + 7) // 8 * 8
    padded_tokens = np.full((len(text_windows), window_width), padding_id, dtype=np.int64)
    attention_mask = np.zeros_like(padded_tokens)
    for window_index, token_window in enumerate(text_windows):
        padded_tokens[window_index, : len(token_window)] = token_window
        attention_mask[window_index, : len(token_window)] = 1
    # Фиксированный размер исключает атомарные операции CUDA.
    group_sizes = [len(document_windows) for document_windows in tokenized_documents]
    selected_rows = np.cumsum([0] + group_sizes[:-1])[:, None] + np.arange(max(group_sizes))
    valid_mask = np.arange(max(group_sizes))[None, :] < np.array(group_sizes)[:, None]
    return tuple(
        torch.as_tensor(tensor_values, device=compute_device)
        for tensor_values in (
            padded_tokens,
            attention_mask,
            np.where(valid_mask, selected_rows, 0),
            valid_mask,
        )
    )


class LoRA(nn.Module):
    """LoRA для QKV и выхода внимания mmBERT."""

    def __init__(adapter_layer, original_layer):
        super().__init__()
        adapter_layer.add_module("base", original_layer)
        adapter_layer.add_module("a", nn.Linear(original_layer.in_features, 8, bias=False))
        adapter_layer.add_module("b", nn.Linear(8, original_layer.out_features, bias=False))
        nn.init.zeros_(adapter_layer.b.weight)

    def forward(adapter_layer, layer_input):
        return adapter_layer.base(layer_input) + 2 * adapter_layer.b(
            adapter_layer.a(F.dropout(layer_input, 0.05, adapter_layer.training))
        )


class Encoder(nn.Module):
    def __init__(encoder_model, model_recipe, *, restoring=False):
        super().__init__()
        encoder_model.model_recipe = model_recipe
        base_model = project_root / "models/base" / model_recipe["base"]
        encoder_model.tokenize = TokenWindows(
            base_model, model_recipe["tokens"], model_recipe["windows"], model_recipe["prefix"]
        )
        if restoring and model_recipe["mode"] == "full":
            configuration = AutoConfig.from_pretrained(base_model, local_files_only=True)
            base_encoder = AutoModel.from_config(
                configuration, attn_implementation="sdpa", dtype=torch.float32
            )
        else:
            base_encoder, loading_info = AutoModel.from_pretrained(
                base_model,
                local_files_only=True,
                weights_only=True,
                use_kernels=False,
                attn_implementation="sdpa",
                output_loading_info=True,
                dtype=torch.float32,
            )
            if loading_info["missing_keys"] or loading_info["mismatched_keys"]:
                raise ValueError(f"Не все параметры энкодера загружены. Подробности — {loading_info}")
        encoder_model.add_module("body", base_encoder)
        encoder_model.body.requires_grad_(False)
        modern_encoder = hasattr(encoder_model.body, "layers")
        encoder_layers = (
            encoder_model.body.layers if modern_encoder else encoder_model.body.encoder.layer
        )
        run_mode = model_recipe["mode"]
        if run_mode == "partial":
            encoder_layers[-4:].requires_grad_(True)
            if modern_encoder:
                encoder_model.body.final_norm.requires_grad_(True)
        elif run_mode == "full":
            encoder_model.body.requires_grad_(True)
            if getattr(encoder_model.body, "pooler", None) is not None:
                encoder_model.body.pooler.requires_grad_(False)
        elif run_mode == "lora":
            if not modern_encoder:
                raise ValueError("Слои LoRA проверены только для mmBERT.")
            for linear_layer in encoder_layers:
                linear_layer.attn.Wqkv = LoRA(linear_layer.attn.Wqkv)
                linear_layer.attn.Wo = LoRA(linear_layer.attn.Wo)
        elif run_mode != "frozen":
            raise ValueError(f"Неизвестный режим обучения {run_mode}")
        encoder_model.add_module("head", nn.Linear(encoder_model.body.config.hidden_size, 1))

    def embeddings(encoder_model, documents):
        padded_tokens, attention_mask, window_indices, valid_mask = padded(
            documents, encoder_model.tokenize.padding_id, encoder_model.head.weight.device
        )
        hidden_states = encoder_model.body(
            input_ids=padded_tokens, attention_mask=attention_mask
        ).last_hidden_state.float()
        mean_embedding = (hidden_states * attention_mask[:, :, None]).sum(1) / attention_mask.sum(
            1, keepdim=True
        )
        cls_embedding = hidden_states[:, 0]

        def pool(window_embeddings):
            window_embeddings = (window_embeddings[window_indices] * valid_mask[:, :, None]).sum(
                1
            ) / valid_mask.sum(1, keepdim=True)
            return (
                F.normalize(window_embeddings, dim=-1)
                if encoder_model.model_recipe["mode"] == "frozen"
                else window_embeddings
            )

        return pool(mean_embedding), pool(cls_embedding)

    def forward(encoder_model, documents):
        features = encoder_model.embeddings(documents)[int(encoder_model.model_recipe["pool"] == "cls")]
        return encoder_model.head(features).flatten().float()

    def learned(encoder_model):
        return {
            parameter_name: parameter.detach().cpu().contiguous().clone()
            for parameter_name, parameter in encoder_model.named_parameters()
            if parameter.requires_grad
        }

    def restore(encoder_model, file_path):
        model_weights = load_file(file_path)
        lookup_keys = {
            parameter_name
            for parameter_name, parameter in encoder_model.named_parameters()
            if parameter.requires_grad
        }
        if set(model_weights) != lookup_keys:
            raise ValueError("Параметры весов не соответствуют конфигурации модели.")
        encoder_model.load_state_dict(model_weights, strict=False)


@torch.inference_mode()
def infer(prediction_model, documents, batch_size=16, return_features=False):
    prediction_model.eval()
    if not documents:
        return np.array([])
    sort_order = sorted(
        range(len(documents)),
        key=lambda row_index: (len(documents[row_index]), max(map(len, documents[row_index]))),
    )
    result_rows = []
    for batch_start in range(0, len(sort_order), batch_size):
        text_chunk = [
            documents[document_index]
            for document_index in sort_order[batch_start : batch_start + batch_size]
        ]
        batch_embeddings = (
            torch.stack(prediction_model.embeddings(text_chunk), 1)
            if return_features
            else prediction_model(text_chunk)
        )
        result_rows.append(batch_embeddings.cpu().numpy())
    return np.concatenate(result_rows)[np.argsort(sort_order)].astype(float)


class TorchDetector:
    def __init__(torch_detector, compute_device="cuda", config_path=results_dir / "selected.json"):
        if compute_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA недоступна. Требуются драйвер NVIDIA и сборка PyTorch с поддержкой CUDA."
            )
        torch_detector.compute_device = compute_device
        start_time = time.monotonic()
        if compute_device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        torch_detector.model_config = json.loads(Path(config_path).read_text())
        torch_detector.model_name = torch_detector.model_config["name"]
        torch_detector.threshold = torch_detector.model_config["threshold"]
        for file_path, expected in torch_detector.model_config["files"].items():
            if not (project_root / file_path).is_file():
                raise FileNotFoundError(
                    f"Не найден файл {file_path}. Требуются веса контрольной модели из web_detector.zip."
                )
            if digest(project_root / file_path) != expected:
                raise ValueError("Контрольная сумма не совпадает для файла " + file_path)
        torch_detector.prediction_model = Encoder(torch_detector.model_config["recipe"], restoring=True)
        torch_detector.prediction_model.restore(
            results_dir / (torch_detector.model_name + ".safetensors")
        )
        torch_detector.prediction_model.to(compute_device).eval()
        sync(compute_device)
        torch_detector.loading_seconds = time.monotonic() - start_time
        torch_detector.token_count = torch_detector.window_count = torch_detector.token_seconds = (
            torch_detector.forward_s
        ) = 0

    def predict(torch_detector, document_texts):
        start_time = time.monotonic()
        documents = torch_detector.prediction_model.tokenize(document_texts)
        torch_detector.token_seconds += time.monotonic() - start_time
        torch_detector.token_count += sum(
            len(token_window) for document in documents for token_window in document
        )
        torch_detector.window_count += sum(map(len, documents))
        start_time = time.monotonic()
        prediction_scores = infer(torch_detector.prediction_model, documents)
        torch_detector.forward_s += time.monotonic() - start_time
        # Пустой текст получает нулевую оценку.
        for row_index, document_text in enumerate(document_texts):
            if not document_text.strip():
                prediction_scores[row_index] = 0.0
        return prediction_scores

    def profile(torch_detector):
        return dict(
            model=torch_detector.model_name,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name() if torch_detector.compute_device == "cuda" else "cpu",
            vram_mib=torch.cuda.max_memory_allocated() / 2**20
            if torch_detector.compute_device == "cuda"
            else 0,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20
            if torch_detector.compute_device == "cuda"
            else 0,
            load_s=torch_detector.loading_seconds,
            tokenization_s=torch_detector.token_seconds,
            forward_s=torch_detector.forward_s,
            tokens=torch_detector.token_count,
            windows=torch_detector.window_count,
            tokens_s=torch_detector.token_count / max(1e-9, torch_detector.forward_s),
        )
