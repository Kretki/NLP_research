"""Подготовка текста и оценки отдельных моделей."""

import math
import re
import unicodedata
from pathlib import Path

import numpy as np

from detector.classic import features

project_root = Path(__file__).resolve().parents[1]
invisible_pattern = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
html_tag_pattern = re.compile(r"</?[a-zA-Z][^<>]{0,299}>")
markdown_pattern = re.compile(r"(?m)^\s{0,6}(?:#{1,6}\s+|[-+>•]\s+|\d{1,3}[.)]\s+)|[*_|\x60~#]+")
url_pattern = re.compile(r"(?i)https?://\S{1,512}|www\.\S{1,512}")
link_pattern = re.compile(r"!?\[([^\]\n]{0,240})\]\([^\s()]{1,512}\)")
russian_letters = re.compile(r"[а-яёА-ЯЁ]")
latin_letters = re.compile("[a-zA-Z]")


def bounded(document_text):
    if len(document_text) > 30000:
        midpoint = len(document_text) // 2
        return (
            document_text[:10000]
            + "\n"
            + document_text[midpoint - 5000 : midpoint + 5000]
            + "\n"
            + document_text[-10000:]
        )
    return document_text


def view(document_text, run_mode="canonical"):
    normalized_text = bounded(document_text.strip())
    if run_mode == "raw":
        return normalized_text[:10000].rstrip()
    normalized_text = invisible_pattern.sub(
        "", unicodedata.normalize("NFKC" if run_mode == "compat" else "NFC", normalized_text)
    )
    if run_mode in ("plain", "paragraph"):
        normalized_text = markdown_pattern.sub(
            " ",
            html_tag_pattern.sub(" ", url_pattern.sub(" ", link_pattern.sub(r"\1", normalized_text))),
        )
    if run_mode == "paragraph":
        return "\n".join(
            " ".join(paragraph_text.split())
            for paragraph_text in normalized_text.splitlines()
            if paragraph_text.strip()
        )[:10000].rstrip()
    return " ".join(normalized_text.split())[:10000].rstrip()


def language(document_text):
    text_sample = document_text[:4096]
    alphabetic_count = sum(map(str.isalpha, text_sample)) or 1
    return (
        "ru"
        if len(russian_letters.findall(text_sample)) > 0.6 * alphabetic_count
        else "en"
        if len(latin_letters.findall(text_sample)) > 0.75 * alphabetic_count
        else "other"
    )


def style(document_texts):
    return np.asarray([features(input_text, "full") for input_text in document_texts], dtype=np.float32)


def window_stats(window_scores):
    score_array = np.array(window_scores, float)
    high_threshold = score_array >= 0
    longest_run = current_run = 0
    for flagged_window in high_threshold:
        current_run = current_run + 1 if flagged_window else 0
        longest_run = max(longest_run, current_run)
    return [
        score_array.mean(),
        np.median(score_array),
        score_array.min(),
        score_array.max(),
        *np.quantile(score_array, [0.25, 0.75]),
        np.sort(score_array)[-2:].mean(),
        score_array.std(),
        high_threshold.mean(),
        score_array[0],
        score_array[len(score_array) // 2],
        score_array[-1],
        longest_run / len(score_array),
        np.abs(np.diff(score_array)).mean() if len(score_array) > 1 else 0.0,
        np.logaddexp.reduce(score_array) - math.log(len(score_array)),
    ]


def paragraphs(document_text, max_count=5):
    text_parts = [
        paragraph_text.strip()
        for paragraph_text in re.split(r"\n+|(?<=[.!?])\s+", document_text)
        if paragraph_text.strip()
    ]
    text_units = []
    for data_partition in text_parts:
        if text_units and len(text_units[-1]) + len(data_partition) < 550:
            text_units[-1] += " " + data_partition
        else:
            text_units.append(data_partition)
    if not text_units:
        return [""]
    return [
        text_units[row_index]
        for row_index in np.linspace(0, len(text_units) - 1, min(max_count, len(text_units)), dtype=int)
    ]


def norm_ru(document_text):
    return " ".join(
        view(document_text, "paragraph")
        .translate(str.maketrans("ёЁ“”«»‘’–—−", 'еЕ""""\'\'---'))
        .split()
    )


def specialist(file_path, compute_device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(file_path, local_files_only=True, trust_remote_code=False)
    specialist_model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        file_path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    if loading_info["missing_keys"] or loading_info["mismatched_keys"]:
        raise ValueError(
            f"Веса классификатора неполны или несовместимы. Сведения о загрузке — {str(loading_info)[:250]}"
        )
    return tokenizer, specialist_model.eval().to(compute_device)


def classify(
    tokenizer_and_model,
    document_texts,
    compute_device,
    batch_size=16,
    window_width=512,
    precision="float32",
):
    import torch

    tokenizer, specialist_model = tokenizer_and_model
    length_order = sorted(
        range(len(document_texts)), key=lambda row_index: len(document_texts[row_index])
    )
    output_scores = np.empty(len(length_order))
    with torch.inference_mode():
        for start_offset in range(0, len(length_order), batch_size):
            batch_indices = length_order[start_offset : start_offset + batch_size]
            model_inputs = tokenizer(
                [document_texts[row_index] or " " for row_index in batch_indices],
                truncation=True,
                max_length=window_width,
                padding=True,
                return_tensors="pt",
            ).to(compute_device)
            with torch.autocast(
                compute_device, dtype=getattr(torch, precision), enabled=precision != "float32"
            ):
                batch_logits = specialist_model(
                    input_ids=model_inputs.input_ids, attention_mask=model_inputs.attention_mask
                ).logits.float()
            output_scores[batch_indices] = (
                (
                    batch_logits[:, 0]
                    if batch_logits.shape[1] == 1
                    else batch_logits[:, 1] - batch_logits[:, 0]
                )
                .cpu()
                .numpy()
            )
    if not np.isfinite(output_scores).all():
        raise ValueError("Одна из моделей вернула NaN или бесконечность.")
    return output_scores


def partial_model(checkpoint_name, compute_device, root_dir=project_root):
    from detector.torch_model import Encoder

    encoder_model = Encoder(
        dict(
            base="mmBERT-small",
            mode="partial" if checkpoint_name == "mmBERT-small-partial" else "full",
            pool="mean",
            tokens=192,
            windows=2 if checkpoint_name == "paired-rank" else 3,
            prefix="",
        ),
        restoring=True,
    )
    encoder_model.restore(root_dir / "models/gpu" / f"{checkpoint_name}.safetensors")
    return encoder_model.to(compute_device).eval()


def local_scores(prediction_model, document_texts, window_width=192, window_limit=3, batch_size=32):
    from detector.torch_model import infer

    window_builder = prediction_model.tokenize
    window_builder.window_width = window_width - 2
    window_builder.window_count = window_limit
    all_stats = []
    for batch_start in range(0, len(document_texts), 256):
        documents = window_builder(document_texts[batch_start : batch_start + 256])
        flat_values = [
            [window_ids] for document_windows in documents for window_ids in document_windows
        ]
        sample_values = infer(prediction_model, flat_values, batch_size=batch_size)
        window_offset = 0
        for document_windows in documents:
            all_stats.append(
                window_stats(sample_values[window_offset : window_offset + len(document_windows)])
            )
            window_offset += len(document_windows)
    return np.array(all_stats)


def route(
    tokenizer_and_model,
    document_texts,
    branch_name,
    compute_device,
    precision="float32",
    window_width=512,
):
    russian_branch = branch_name in ("ruai", "ruber", "frida")
    routed_indices = [
        row_index
        for row_index, document_text in enumerate(document_texts)
        if (language(document_text) == "ru") == russian_branch
    ]
    route_scores = np.zeros(len(document_texts))
    route_scores[routed_indices] = classify(
        tokenizer_and_model,
        [
            norm_ru(document_texts[row_index][:8192]) if russian_branch else document_texts[row_index]
            for row_index in routed_indices
        ],
        compute_device,
        window_width=window_width,
        precision=precision,
    )
    return route_scores[:, None]
