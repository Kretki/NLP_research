"""Сравнение разрядности вычислений."""

import time

from scipy.stats import spearmanr

from detector.study import classify, norm_ru, specialist, view
from scripts.study_data import dataset_dir, results_dir
from scripts.study_features import load
from scripts.study_metrics import metrics
from scripts.study_stack import frame, np, pd


def run(use_cuda):
    from transformers import AutoTokenizer

    public_frame = frame("public")
    result_rows = []
    for model_name, file_path, language_code in [
        ("ruai", "model_int8.onnx", "ru"),
        ("voi", "onnx/model_quantized.onnx", "en"),
    ]:
        subset_rows = public_frame[
            (public_frame.part == "dev")
            & (public_frame.route == language_code)
            & (public_frame.lang == language_code)
        ].iloc[:200]
        document_texts = [view(input_text) for input_text in subset_rows.text]
        if language_code == "ru":
            document_texts = [norm_ru(input_text[:8192]) for input_text in document_texts]
        reference_data = load("public", model_name)[subset_rows.index, 0]
        if not use_cuda:
            import onnxruntime as rt

            session_options = rt.SessionOptions()
            session_options.intra_op_num_threads = 4
            tokenizer = AutoTokenizer.from_pretrained(dataset_dir / model_name, local_files_only=True)
            started_at = time.monotonic()
            onnx_session = rt.InferenceSession(
                str(dataset_dir / model_name / file_path),
                session_options,
                providers=["CPUExecutionProvider"],
            )
            batch_scores = []
            for batch_start in range(0, len(subset_rows), 8):
                model_inputs = tokenizer(
                    document_texts[batch_start : batch_start + 8],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="np",
                )
                onnx_predictions = onnx_session.run(
                    None,
                    {
                        model_key: model_inputs[model_key].astype("int64")
                        for model_key in ["input_ids", "attention_mask"]
                    },
                )[0]
                batch_scores.extend(
                    onnx_predictions[:, 0]
                    if model_name == "voi"
                    else onnx_predictions[:, 1] - onnx_predictions[:, 0]
                )
            test_cases = [("int8", np.array(batch_scores), time.monotonic() - started_at)]
        else:
            test_cases = []
            for model_key in ["ruai", "ruber", "frida"] if model_name == "ruai" else ["voi"]:
                try:
                    tokenizer_and_model = specialist(dataset_dir / model_key, "cuda")
                    for data_type in (
                        ["float16", "bfloat16"] if model_key == model_name else ["float32"]
                    ):
                        started_at = time.monotonic()
                        batch_scores = classify(
                            tokenizer_and_model, document_texts, "cuda", precision=data_type
                        )
                        test_cases.append(
                            (model_key + "-" + data_type, batch_scores, time.monotonic() - started_at)
                        )
                except Exception as caught_error:
                    print(model_key, str(caught_error)[:160])
        for data_kind, score_values, elapsed_seconds in [
            ("reference", reference_data, None),
            *test_cases,
        ]:
            result_rows.append(
                dict(
                    model=model_name,
                    variant=data_kind,
                    seconds=elapsed_seconds,
                    rho=spearmanr(reference_data, score_values).statistic,
                    **metrics(subset_rows.label, score_values),
                )
            )
        print(model_name, flush=True)
        pd.DataFrame(result_rows).to_csv(
            results_dir / f"precision_{'gpu' if use_cuda else 'cpu'}.csv", index=False
        )


if __name__ == "__main__":
    import sys

    run("--gpu" in sys.argv)
