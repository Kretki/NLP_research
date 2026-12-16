"""Сравнение программ на одних и тех же текстах."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from detector.web import strip_disclosures
from predict import load_detector, predict
from scripts.study_data import dataset_dir, results_dir, sha, write
from scripts.study_metrics import interval, metrics
from scripts.study_stack import frame, valid


def panel():
    text_parts = []
    for data_source in ["archive", "locked", "practical", "tune"]:
        data_frame = frame(data_source)
        selection_mask = (
            data_frame.part.eq("locked") if data_source != "tune" else data_frame.source.eq("news")
        )
        text_parts.append(data_frame[selection_mask & valid(data_frame)])
    combined_frame = pd.concat(text_parts, ignore_index=True)
    reference_data = pd.read_csv(dataset_dir / "locked_predictions.csv", dtype={"id": str}).set_index(
        "id"
    )
    assert reference_data.index.is_unique and combined_frame.id.is_unique
    combined_frame["strict"] = reference_data.loc[combined_frame.id, "strict"].values
    combined_frame["replay"] = reference_data.loc[combined_frame.id, "control_replay"].values
    extra_data = []
    for input_row in pd.read_csv(results_dir / "followup.csv").itertuples():
        text_lines = (dataset_dir / f"site_{input_row.site}.txt").read_text().splitlines()
        document_text = strip_disclosures("\n".join(text_lines[input_row.start : input_row.end]))
        assert sha(document_text) == input_row.sha256
        extra_data.append(
            dict(
                id=input_row.site,
                group=input_row.site,
                source="published" if input_row.label else "declared",
                text=document_text,
                label=input_row.label,
                strict=input_row.strict,
            )
        )
    return pd.concat([combined_frame, pd.DataFrame(extra_data)], ignore_index=True)


def run():
    input_data = panel()
    with tempfile.TemporaryDirectory(dir=dataset_dir) as temporary_dir:
        input_path = Path(temporary_dir) / "panel.jsonl"
        write(input_path, input_data[["id", "text"]].to_dict("records"))
        for model_column in ["control", "ensemble"]:
            output_path = dataset_dir / ("raw_" + model_column + ".csv")
            predict(input_path, output_path, load_detector("cuda", model_column))
            prediction_frame = pd.read_csv(output_path, dtype={"id": str})
            assert np.array_equal(input_data.id, prediction_frame.id)
            assert np.array_equal(prediction_frame.pred, (prediction_frame.score >= 1))
            input_data[model_column] = prediction_frame.score
            print(model_column, len(prediction_frame), flush=True)
    result_rows, confidence_interval = [], []
    for source_name, source_frame in input_data.groupby("source"):
        true_labels = source_frame.label.values
        for model_column, reference_column in [("control", "replay"), ("ensemble", "strict")]:
            model_scores = source_frame[model_column].values
            selected_indices = source_frame[reference_column].notna()
            mismatch = (
                (source_frame.loc[selected_indices, model_column] >= 1)
                != (source_frame.loc[selected_indices, reference_column] >= 1)
            ).sum()
            result_rows.append(
                dict(
                    source=source_name,
                    model=model_column,
                    compared=int(selected_indices.sum()),
                    flips=mismatch,
                    max_delta=(source_frame[model_column] - source_frame[reference_column]).abs().max(),
                    **metrics(true_labels, model_scores, 1),
                )
            )
        if len(source_frame) > 10:
            for metric_result in interval(
                true_labels,
                source_frame.ensemble.values,
                source_frame.group.values,
                1,
                source_frame.control.values,
            ):
                confidence_interval.append(dict(source=source_name, **metric_result))
    table_rows = pd.DataFrame(result_rows)
    table_rows.to_csv(results_dir / "delivery.csv", index=False)
    pd.DataFrame(confidence_interval).to_csv(results_dir / "delivery_intervals.csv", index=False)
    print(table_rows[["source", "model", "ap", "tp", "fp", "flips", "max_delta"]].round(5))


if __name__ == "__main__":
    run()
