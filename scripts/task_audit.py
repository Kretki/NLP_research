"""Сверка с разделами 4–8 ТЗ по локальным данным и прогнозам."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector.web import topic
from evaluate import evaluate, tpr_at_fpr
from scripts.estimate_cc_share import estimate
from scripts.study_data import dataset_dir, random_seed, read, results_dir

audit_dir = Path("experiments/task_audit")
score_fields = ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "fpr", "tpr"]


def checksum(file_path):
    with open(file_path, "rb") as input_stream:
        return hashlib.file_digest(input_stream, "sha256").hexdigest()


def validate_csv(predictions, identifiers):
    assert predictions.columns.tolist() == ["id", "score", "pred"]
    assert predictions.id.is_unique and list(predictions.id) == list(identifiers)
    assert np.isfinite(predictions.score).all() and predictions.pred.isin([0, 1]).all()


def public_scores():
    public_data = pd.read_parquet("public.parquet")
    assert len(public_data) == 4113 and public_data.label.sum() == 993
    assert pd.read_csv(results_dir / "folds.csv").id.equals(public_data.id)
    assert [document["id"] for document in read(dataset_dir / "public.jsonl")] == list(public_data.id)
    result_rows = []

    def measure(method_name, protocol, seed_value, prediction_table):
        validate_csv(prediction_table, public_data.id)
        measured = evaluate(public_data, prediction_table, 0)
        result_rows.append(
            dict(
                method=method_name,
                protocol=protocol,
                seed=seed_value,
                **{metric_name: measured[metric_name] for metric_name in score_fields},
                short_ap=measured["by_length"]["<1k"]["pr_auc"],
            )
        )
        return measured

    def load_csv(file_path):
        return pd.read_csv(file_path, dtype={"id": str})

    for baseline in pd.read_csv("results/public/comparison.csv").to_dict("records"):
        measured = measure(
            baseline["method"],
            baseline["protocol"],
            "",
            load_csv(Path("results/public") / (baseline["method"] + ".csv")),
        )
        for metric_name in score_fields:
            np.testing.assert_allclose(measured[metric_name], baseline[metric_name], rtol=0, atol=1e-10)
    for seed_value in [2721, 9517]:
        with np.load(dataset_dir / f"oof-{seed_value}.npz") as predictions:
            for model_name, scores_array in predictions.items():
                for threshold_index, run_mode in enumerate(["f1", "strict", "precision"], 1):
                    output_frame = pd.DataFrame(
                        dict(
                            id=public_data.id,
                            score=scores_array[:, 0],
                            pred=(scores_array[:, 0] >= scores_array[:, threshold_index]).astype(int),
                        )
                    )
                    measure(model_name, "oof_" + run_mode, seed_value, output_frame)
        for run_mode in ["strict", "f1"]:
            measured = measure(
                "ensemble",
                "oof_" + run_mode,
                seed_value,
                load_csv(dataset_dir / f"oof-{seed_value}-{run_mode}.csv"),
            )
            reference = json.loads((results_dir / f"public_{seed_value}_{run_mode}.json").read_text())
            assert all(measured[field_name] == reference[field_name] for field_name in score_fields)
    measured = measure("ensemble", "fit_and_calibration", "", load_csv(audit_dir / "public.csv"))
    assert checksum(audit_dir / "public.csv") == checksum(dataset_dir / "public_refit_predictions.csv")
    assert json.loads((audit_dir / "public.json").read_text()) == json.loads(
        (results_dir / "public_refit.json").read_text()
    )
    validate_csv(
        load_csv(audit_dir / "sample.csv"), [document["id"] for document in read("sample_input.jsonl")]
    )
    return pd.DataFrame(result_rows)


def verify_crawl():
    crawl_table = pd.read_csv("cc_share.csv")
    assert (
        list(crawl_table) == "year lang domain n_docs raw_share corrected_share ci_low ci_high".split()
    )
    assert not crawl_table.duplicated(["year", "lang", "domain"]).any()
    assert (crawl_table.ci_low <= crawl_table.ci_high).all()
    generator_state = np.random.default_rng(random_seed)
    crawl_records = list(read(dataset_dir / "cc.jsonl"))
    calibration = pd.read_csv(dataset_dir / "locked_predictions.csv")
    expected_groups = set((document["year"], document["lang"]) for document in crawl_records)
    assert expected_groups == set(crawl_table.groupby(["year", "lang"]).groups)
    for (crawl_year, language_code), panel_table in crawl_table.groupby(["year", "lang"], sort=False):
        panel_data = [
            document
            for document in crawl_records
            if (document["year"], document["lang"]) == (crawl_year, language_code)
        ]
        top_domains = Counter(document["domain"] for document in panel_data).most_common(10)
        assert list(panel_table.domain[:11]) == [
            "ALL",
            *[site_name for site_name, site_count in top_domains],
        ]
        assert set(panel_table.domain[11:]) == {"topic/" + document["topic"] for document in panel_data}
        language_rows = calibration[calibration.lang == language_code]
        human_scores = language_rows.query("source=='archive' and label==0").strict
        generated_scores = language_rows.query("source=='own' and label==1").strict
        for summary_row in panel_table.itertuples(index=False):
            selected = [
                document
                for document in panel_data
                if summary_row.domain in ("ALL", document["domain"], "topic/" + document["topic"])
            ]
            replayed, statistics = estimate(
                selected,
                (int((human_scores >= 1).sum()), len(human_scores)),
                (int((generated_scores >= 1).sum()), len(generated_scores)),
                generator_state,
                boundary=True,
            )
            np.testing.assert_allclose(replayed, summary_row[3:], rtol=0, atol=1e-10)
    historical = crawl_table.query("domain=='ALL' and year<2022")
    return dict(
        rows=len(crawl_table),
        panels=len(expected_groups),
        documents=len(crawl_records),
        historical=len(historical),
        includes_zero=int(((historical.ci_low <= 0) & (historical.ci_high >= 0)).sum()),
    )


def confound_checks(training_rows):
    document_texts = training_rows.text
    feature_sets = {
        "length": document_texts.str.len().to_frame(),
        "language": pd.get_dummies(training_rows.lang),
        "topic": pd.get_dummies(document_texts.map(topic)),
        "format": pd.DataFrame(
            dict(
                newlines=document_texts.str.count("\n"),
                markdown=document_texts.str.count(r"[*#_`]"),
                list_items=document_texts.str.count(r"(?m)^[ \t]*(?:[-+*]|\d+\.)\s+"),
                tags=document_texts.str.count(r"</?\w+[^>]*>"),
            )
        ),
    }
    feature_sets["combined"] = pd.concat(list(feature_sets.values()), axis=1)
    measurements = {}
    for feature_name, feature_matrix in feature_sets.items():
        predictions = cross_val_predict(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
            feature_matrix,
            training_rows.label,
            groups=training_rows.source_document_id,
            cv=GroupKFold(5),
            method="predict_proba",
        )[:, 1]
        measurements[feature_name] = dict(
            ap=average_precision_score(training_rows.label, predictions),
            auc=roc_auc_score(training_rows.label, predictions),
        )
    return measurements


def audit_corpus():
    corpus_path = Path("data/processed/dataset.jsonl")
    corpus_frame = pd.DataFrame(read(corpus_path))
    assert (
        checksum(corpus_path)
        == json.loads(Path("data/manifests/detector/delivery.json").read_text())["sha256"]
    )
    split_counts = {
        column_name: int((corpus_frame.groupby(column_name).split.nunique() > 1).sum())
        for column_name in ["source_document_id", "topic_id", "source_url", "text", "domain"]
    }
    training_rows = corpus_frame.query("split=='train'")
    assert training_rows.groupby("source_document_id").label.nunique().eq(2).all()
    machine_rows = training_rows.query("label==1")
    return dict(
        cross_split=split_counts,
        confounds=confound_checks(training_rows),
        groups=training_rows.source_document_id.nunique(),
        generators=machine_rows.generator.value_counts().to_dict(),
        families=machine_rows.generator_family.value_counts().to_dict(),
        languages=machine_rows.lang.value_counts().to_dict(),
        types=machine_rows.generation_type.value_counts().to_dict(),
    )


def genre_checks():
    score_table = pd.read_csv(dataset_dir / "locked_predictions.csv")
    document_texts = {
        document["id"]: document["text"]
        for dataset_name in ["archive", "external", "practical"]
        for document in read(dataset_dir / (dataset_name + ".jsonl"))
    }
    code_pattern = r"(?m)^\s*(?:```|#include\s*<|def\s+\w+\s*\(|function\s+\w+\s*\(|(?:var|const|let)\s+\w+\s*=|import\s+\w+\s+from\s+|<\?php|(?:if|for|while)\s*\(.*\)\s*\{)"
    assert score_table.id.isin(document_texts).all()
    code_rows = score_table.id.map(document_texts).str.contains(code_pattern, na=False)
    summary_rows = []
    for group_name, selection in {
        "slop_hn_reddit": score_table.source.eq("slop") & score_table.genre.isin(["hn", "reddit"]),
        "slop_se": score_table.source.eq("slop") & score_table.genre.eq("se"),
        "scientific_texts": score_table.source.eq("scientific_texts"),
        "code_pattern": code_rows,
    }.items():
        selected = score_table[selection & score_table.label.isin([0, 1])]
        for run_mode in ["strict", "f1"]:
            positives = selected.label.eq(1)
            detected = selected[run_mode] >= 1
            summary_rows.append(
                dict(
                    source=group_name,
                    mode=run_mode,
                    n=len(selected),
                    human=int((~positives).sum()),
                    generated=int(positives.sum()),
                    fp=int((detected & ~positives).sum()),
                    tp=int((detected & positives).sum()),
                )
            )
    return summary_rows


def baseline_transfer():
    saved_rows = pd.read_csv("results/test_predictions.csv")
    pairs_frame = pd.DataFrame(read("data/processed/pairs.jsonl"))
    selected_ids = pairs_frame.query(
        "split=='test' and (label==0 or generator=='granite-3.1-1b-a400m-instruct')"
    ).id
    comparison = {}
    for method_name in ["char", "mean", "judge"]:
        method_rows = saved_rows[saved_rows.model == method_name]
        granite_rows = method_rows[method_rows.id.isin(selected_ids)]
        repeat_rows = method_rows[method_rows.split == "paraphrase"]
        assert len(granite_rows) == 58 and len(repeat_rows) == 30
        comparison[method_name] = dict(
            granite_tpr1=tpr_at_fpr(granite_rows.label.values, granite_rows.score.values, 0.01),
            granite_fp=int(granite_rows.query("label==0").pred.sum()),
            rewrite_tp=int(repeat_rows.pred.sum()),
        )
    return comparison


def check_rewrites():
    from predict import load_detector

    pair_data = {document["id"]: document for document in read("data/processed/pairs.jsonl")}
    grouped_texts = []
    for rewrite_row in pair_data.values():
        if rewrite_row["split"] != "test" or rewrite_row["generation_type"] != "paraphrase":
            continue
        source_key = rewrite_row["source_document_id"]
        parent_row = pair_data[rewrite_row["parent_id"]]
        source_row = pair_data[source_key]
        assert parent_row["label"] == 1 and source_row["label"] == 0
        assert (
            parent_row["source_document_id"] == source_key
            and parent_row["split"] == source_row["split"] == "test"
        )
        grouped_texts.append((source_row["text"], parent_row["text"], rewrite_row["text"]))
    assert len(grouped_texts) == 30
    prediction_model = load_detector()
    prediction_scores = np.array(
        prediction_model.predict(
            [document_text for text_group in grouped_texts for document_text in text_group]
        )
    ).reshape(-1, 3)
    assert np.isfinite(prediction_scores).all()
    detected = prediction_scores >= prediction_model.threshold
    return dict(
        groups=len(grouped_texts),
        fp=int(detected[:, 0].sum()),
        parent_tp=int(detected[:, 1].sum()),
        paraphrase_tp=int(detected[:, 2].sum()),
        lost=int((detected[:, 1] & ~detected[:, 2]).sum()),
        gained=int((~detected[:, 1] & detected[:, 2]).sum()),
    )


def main():
    if not __debug__:
        raise RuntimeError("Для сверки необходим запуск без флага -O.")
    measured = public_scores()
    report_data = dict(
        task_sha256=checksum("Task.docx"),
        predictions_sha256=checksum(audit_dir / "public.csv"),
        sample_rows=sum(1 for document in read("sample_input.jsonl")),
        public_runs=len(measured),
        data=audit_corpus(),
        cc=verify_crawl(),
        genres=genre_checks(),
        baseline_transfer=baseline_transfer(),
        rewrites=check_rewrites(),
    )
    measured.to_csv(results_dir / "task_public.csv", index=False)
    (results_dir / "task_audit.json").write_text(
        json.dumps(report_data, indent=2, ensure_ascii=False) + "\n"
    )
    print("Сверены прогнозы, группы, метрики и срезы Common Crawl.")


if __name__ == "__main__":
    main()
