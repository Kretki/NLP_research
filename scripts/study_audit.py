"""Проверка устойчивости без изменения модели."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from detector.ensemble import decision, ensemble_dir
from detector.fusion import cat_score, combine
from detector.study import view
from scripts.study_data import (
    dataset_dir,
    digest,
    domain,
    fingerprint,
    manifest_dir,
    read,
    results_dir,
    transfer_dir,
)
from scripts.study_metrics import metrics
from scripts.study_select import basekeys, catfit
from scripts.study_stack import frame, inputs, mask_weights, mixed_data, valid


def audit():
    public_frame = frame("public")
    original_public = pd.read_parquet("public.parquet")
    original_frame = pd.DataFrame(read("data/processed/dataset.jsonl"))
    audit_results = {}
    for class_value in [0, 1]:
        sample_text = public_frame.text[public_frame.label == class_value]
        audit_results[f"public_{class_value}"] = dict(
            n=len(sample_text),
            ends_lf=int(sample_text.str.endswith("\n").sum()),
            median=int(sample_text.str.len().median() * 10) / 10,
        )
    previous_metrics = original_frame.query("split=='train' and label==1")
    audit_results["train"] = dict(
        max_chars=int(original_frame[original_frame.split == "train"].text.str.len().max()),
        ru=previous_metrics[previous_metrics.lang == "ru"].generator_family.value_counts().to_dict(),
    )
    for random_seed_value in [2721, 9517]:
        file_path = transfer_dir / f"pred_public_{random_seed_value}_None.csv"
        if not file_path.exists():
            continue
        comparison_table = pd.read_csv(file_path, dtype={"id": str})
        assert list(public_frame.id) == list(comparison_table.id)
        missed_positive_mask = (comparison_table.strict == 0) & (public_frame.label == 1)
        audit_results[str(random_seed_value)] = dict(
            fn=int(missed_positive_mask.sum()),
            medium_fn=int(
                (missed_positive_mask & public_frame.text.str.len().between(1000, 7999)).sum()
            ),
            **{
                language_code: int(
                    (
                        (comparison_table.strict == 1)
                        & (public_frame.label == 0)
                        & (public_frame.lang == language_code)
                    ).sum()
                )
                for language_code in ["ru", "en"]
            },
        )
    model_config = json.loads((ensemble_dir / "manifest.json").read_text())
    branch_spec = model_config["spec"]
    from detector.fusion import counts, lex_score

    branch_inputs = inputs("public", basekeys(branch_spec), "all")
    for lookup_key in ["char", "word"]:
        feature_counts = counts([view(sample_text) for sample_text in public_frame.text], lookup_key)
        branch_inputs[lookup_key] = lex_score(
            feature_counts, np.load(ensemble_dir / (lookup_key + ".npz"))
        )[:, None]
    feature_matrix = combine(branch_inputs, branch_spec)
    ensemble_scores = cat_score(feature_matrix, np.load(ensemble_dir / "trees.npz"))
    expected = decision(ensemble_scores, public_frame.route, model_config["rules"], "strict")
    replayed_predictions = pd.read_csv(dataset_dir / "public_refit_predictions.csv", dtype={"id": str})
    assert list(public_frame.id) == list(replayed_predictions.id)
    audit_results["cached_vs_cli"] = dict(
        max_diff=float(np.max(abs(expected - replayed_predictions.score))),
        different=int(((expected >= 1) != replayed_predictions.pred).sum()),
    )
    metrics_out = []
    for data_partition in ("cal", "fit", "dev"):
        selected_indices = public_frame.part == data_partition
        metrics_out.append(
            dict(
                part=data_partition,
                **metrics(
                    public_frame.label[selected_indices],
                    replayed_predictions.score[selected_indices],
                    1,
                ),
            )
        )
    pd.DataFrame(metrics_out).to_csv(results_dir / "refit_parts.csv", index=False)
    for dataset_name in [
        "public",
        "tune",
        "locked",
        "archive",
        "practical",
        "external",
        "own",
        "pool_ru",
        "pool_en",
        "russian",
    ]:
        file_path = dataset_dir / f"{dataset_name}.jsonl"
        audit_results[dataset_name] = dict(bytes=file_path.stat().st_size, sha256=digest(file_path))
    audit_results["old_training_sites_in_public"] = len(
        set(original_frame[original_frame.split == "train"].source_url.map(domain))
        & set(original_public.url.map(domain))
    )
    (results_dir / "audit.json").write_text(json.dumps(audit_results, indent=2) + "\n")
    file_names = [
        *sorted(manifest_dir.glob("*.safetensors")),
        Path("public.parquet"),
        transfer_dir / "en/train.parquet",
        Path("data/processed/dataset.jsonl"),
        *sorted(transfer_dir.glob("*_news.json")),
        Path("data/cache/fw_inputs.jsonl"),
    ]
    pd.DataFrame(
        [
            dict(file=str(field_name), bytes=field_name.stat().st_size, sha256=digest(field_name))
            for field_name in file_names
            if field_name.exists()
        ]
    ).to_csv(results_dir / "checksums.csv", index=False)
    pd.DataFrame(read(dataset_dir / "timing.jsonl")).drop_duplicates("key", keep="last").to_csv(
        results_dir / "feature_timing.csv", index=False
    )
    manifests = []
    for dataset_name in ("archive", "own", "practical"):
        for previous_metrics in read(dataset_dir / f"{dataset_name}.jsonl"):
            manifests.append(
                dict(
                    panel=dataset_name,
                    **{
                        field_name: previous_metrics.get(field_name)
                        for field_name in (
                            "id",
                            "source",
                            "part",
                            "lang",
                            "kind",
                            "group",
                            "label",
                            "date",
                            "arm",
                            "prompt_id",
                            "parent",
                        )
                    },
                    hash=fingerprint(previous_metrics["text"]),
                )
            )
    pd.DataFrame(manifests).to_csv(results_dir / "groups.csv", index=False)
    print(audit_results["cached_vs_cli"])


def ablate():
    model_config = json.loads((ensemble_dir / "manifest.json").read_text())
    branch_spec = model_config["spec"]
    combined_frame, branch_inputs = mixed_data(basekeys(branch_spec))
    selected_mask, sample_weights = mask_weights(combined_frame, "fit", model_config["mix"])
    validation_mask = combined_frame.part.eq("dev").values & valid(combined_frame)
    true_labels = combined_frame.label.values
    output_rows = []
    reference_data = None
    for omitted_branch in ["none"] + branch_spec:
        feature_matrix = combine(
            branch_inputs, [field_name for field_name in branch_spec if field_name != omitted_branch]
        )
        start_time = time.monotonic()
        prediction_model = catfit(
            feature_matrix[selected_mask], true_labels[selected_mask], sample_weights[selected_mask]
        )
        ensemble_scores = cat_score(feature_matrix, prediction_model)
        duration_seconds = time.monotonic() - start_time
        if reference_data is None:
            reference_data = ensemble_scores
        for data_source, subset_rows in combined_frame[validation_mask].groupby("source"):
            subset_indices = subset_rows.index.to_numpy()
            metric_record = metrics(true_labels[subset_indices], ensemble_scores[subset_indices])
            output_rows.append(
                dict(
                    omitted=omitted_branch,
                    source=data_source,
                    seconds=duration_seconds,
                    rho=pd.Series(ensemble_scores[subset_indices]).corr(
                        pd.Series(reference_data[subset_indices]), method="spearman"
                    ),
                    fp_both=int(
                        (
                            (ensemble_scores[subset_indices] >= 0)
                            & (reference_data[subset_indices] >= 0)
                            & (true_labels[subset_indices] == 0)
                        ).sum()
                    ),
                    fn_both=int(
                        (
                            (ensemble_scores[subset_indices] < 0)
                            & (reference_data[subset_indices] < 0)
                            & (true_labels[subset_indices] == 1)
                        ).sum()
                    ),
                    fixed_by_full=int(
                        (
                            ((ensemble_scores[subset_indices] >= 0) != true_labels[subset_indices])
                            & ((reference_data[subset_indices] >= 0) == true_labels[subset_indices])
                        ).sum()
                    ),
                    **metric_record,
                )
            )
    pd.DataFrame(output_rows).to_csv(results_dir / "ablation.csv", index=False)


def stress():
    import re

    from detector.ensemble import Stack

    public_frame = frame("public")
    calibration_sample = public_frame[public_frame.part == "cal"].iloc[:240]
    transforms = dict(
        canonical=lambda text_item: text_item,
        plain=lambda text_item: view(text_item, "plain"),
        compat=lambda text_item: view(text_item, "compat"),
        no_opening=lambda text_item: text_item[90:],
        short=lambda text_item: text_item[:950],
        tail_first=lambda text_item: (
            text_item[len(text_item) // 2 :] + " " + text_item[: len(text_item) // 2]
        ),
        punctuation=lambda text_item: re.sub("[,;:!?.—–-]", " ", text_item),
        whitespace=lambda text_item: "\n ".join(text_item.split()) + "\n",
    )
    prediction_model = Stack("cuda")
    source_records = []
    for transformation_name, transform_text in transforms.items():
        document_texts = [transform_text(document_text) for document_text in calibration_sample.text]
        model_scores = np.concatenate(
            [
                prediction_model.predict(document_texts[batch_start : batch_start + 32])
                for batch_start in range(0, len(calibration_sample), 32)
            ]
        )
        if transformation_name == "canonical":
            reference_data = model_scores
        source_records.append(
            dict(
                transform=transformation_name,
                delta=float(np.abs(model_scores - reference_data).mean()),
                flips=int(((model_scores >= 1) != (reference_data >= 1)).sum()),
                **metrics(calibration_sample.label, model_scores, 1.0),
            )
        )
    pd.DataFrame(source_records).to_csv(results_dir / "stress.csv", index=False)


if __name__ == "__main__":
    for job_name in sys.argv[1:]:
        dict(audit=audit, ablate=ablate, stress=stress)[job_name]()
