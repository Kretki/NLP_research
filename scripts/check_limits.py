"""Проверка архива в Linux с libseccomp и GPU NVIDIA."""

import argparse
import csv
import ctypes
import errno
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.package import prepare_run, runtime_archive

results_dir = Path("results/study")
working_dir = Path("experiments/compliance").absolute()


def sha(file_path):
    with open(file_path, "rb") as input_stream:
        return hashlib.file_digest(input_stream, "sha256").hexdigest()


def require(condition, rejection_reason):
    if not condition:
        raise ValueError(rejection_reason)


def deny_ip():
    """Запрет IP-сокетов в дочернем процессе."""

    class Compare(ctypes.Structure):
        _fields_ = [
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_int),
            ("a", ctypes.c_uint64),
            ("b", ctypes.c_uint64),
        ]

    seccomp_library = ctypes.CDLL("libseccomp.so.2")
    seccomp_library.seccomp_init.restype = ctypes.c_void_p
    security_context = ctypes.c_void_p(seccomp_library.seccomp_init(0x7FFF0000))
    syscall_number = seccomp_library.seccomp_syscall_resolve_name(b"socket")
    require(security_context.value and syscall_number >= 0, "Механизм seccomp недоступен.")
    for address_family in [socket.AF_INET, socket.AF_INET6]:
        socket_rule = Compare(
            0, 4, address_family, 0
        )  # Первый аргумент socket задаёт семейство адресов.
        return_code = seccomp_library.seccomp_rule_add_array(
            security_context, 0x00050000 | errno.EPERM, syscall_number, 1, ctypes.byref(socket_rule)
        )
        require(return_code == 0, "Не удалось ограничить создание IP-сокетов.")
    require(
        seccomp_library.seccomp_load(security_context) == 0, "Не удалось включить автономный режим."
    )
    seccomp_library.seccomp_release(security_context)
    for address_family in [socket.AF_INET, socket.AF_INET6]:
        try:
            socket.socket(address_family).close()
        except PermissionError:
            continue
        raise RuntimeError("Не удалось заблокировать сетевой доступ.")


def read_csv(file_path, document_ids):
    with file_path.open(encoding="utf-8", newline="") as prediction_stream:
        csv_reader = csv.reader(prediction_stream)
        require(next(csv_reader) == ["id", "score", "pred"], "Неверный состав столбцов CSV.")
        document_rows = list(csv_reader)
    require(
        [prediction_row[0] for prediction_row in document_rows] == document_ids
        and len(document_ids) == len(set(document_ids)),
        "Нарушен порядок строк или повторяются идентификаторы.",
    )
    prediction_scores = []
    for unused_item, current_value, decision in document_rows:
        parsed_score = float(current_value)
        require(
            math.isfinite(parsed_score) and decision == str(int(parsed_score >= 1)),
            "Оценка не является конечным числом или метка не соответствует порогу.",
        )
        prediction_scores.append(parsed_score)
    return prediction_scores


def execute(root_dir, input_path, document_ids, lookup_key, run_profile=True):
    output_path, profile_path = working_dir / f"{lookup_key}.csv", working_dir / f"{lookup_key}.json"
    command_line = [
        sys.executable,
        "predict.py",
        "--input",
        str(input_path),
        "--output",
        str(output_path),
    ]
    if run_profile:
        command_line.extend(["--profile", str(profile_path)])
    environment = dict(
        os.environ,
        HOME=str(root_dir),
        HF_HOME=str(root_dir / ("cache_" + lookup_key)),
        PYTHONPATH="",
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="0",
    )
    environment.pop("HF_HUB_OFFLINE", None)
    gpu_monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
            "--loop-ms=250",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        start_time = time.monotonic()
        with (working_dir / f"{lookup_key}.log").open("w") as process_log:
            child_process = subprocess.Popen(
                command_line,
                cwd=root_dir,
                env=environment,
                stdout=process_log,
                stderr=process_log,
                preexec_fn=deny_ip,
            )
            unused_item, exit_status, resource_usage = os.wait4(child_process.pid, 0)
            child_process.returncode = os.waitstatus_to_exitcode(exit_status)
        elapsed_seconds = time.monotonic() - start_time
        require(
            not child_process.returncode, "Ошибка запуска predict.py. Журнал — " + lookup_key + ".log"
        )
    finally:
        gpu_monitor.terminate()
        memory_samples = [
            int(memory_reading)
            for memory_reading in gpu_monitor.communicate()[0].split()
            if memory_reading.isdecimal()
        ]
    prediction_scores = read_csv(output_path, document_ids)
    file_info = json.loads(profile_path.read_text()) if run_profile else {}
    if run_profile:
        require(
            file_info["device"] == "cuda" and file_info["docs"] == len(document_ids),
            "Не совпало устройство или число обработанных документов.",
        )
    output_data = dict(
        name=lookup_key,
        n=len(prediction_scores),
        seconds=elapsed_seconds,
        rss_mib=resource_usage.ru_maxrss / 1024,
        gpu_total_used_mib=max(memory_samples, default=None),
        samples=len(memory_samples),
        sha256=sha(output_path),
        profile=file_info,
    )
    print(
        lookup_key,
        len(prediction_scores),
        round(elapsed_seconds, 2),
        output_data["rss_mib"],
        output_data["gpu_total_used_mib"],
        flush=True,
    )
    require(
        memory_samples
        and max(memory_samples) <= 16384
        and output_data["rss_mib"] <= 32768
        and elapsed_seconds <= 1800,
        "Превышен лимит ресурсов или отсутствуют данные о памяти GPU.",
    )
    return output_data, prediction_scores


def stress_file(file_path):
    # Повторы фрагментов без меток.
    with open("sample_input.jsonl") as sample_stream:
        sample_rows = [json.loads(input_row)["text"] for input_row in sample_stream]
    document_ids = []
    with file_path.open("w", encoding="utf-8") as output_stream:
        for row_index in range(3000):
            sample_position = row_index % 20
            text_body = sample_rows[
                0
                if sample_position == 19
                else (6, 7, 8, 10, 11)[sample_position - 14]
                if sample_position >= 14
                else (2, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19)[row_index % 11]
            ]
            document_text = (
                str(row_index) + " " + (text_body + "\n") * (650000 // len(text_body) + 1)
            )[:650000]
            require(len(document_text) == 650000, "Неверная длина документа для нагрузочной проверки.")
            document_ids.append("long-" + str(row_index))
            print(
                json.dumps({"id": document_ids[-1], "text": document_text}, ensure_ascii=False),
                file=output_stream,
            )
    return document_ids


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--long",
        action="store_true",
        help="Дополнительная проверка на 3 000 документах по 650 000 символов",
    )
    arguments = argument_parser.parse_args()
    working_dir.mkdir(exist_ok=True, parents=True)
    benchmark_data = json.loads((results_dir / "benchmark.json").read_text())
    input_path = Path("data/study/bench.jsonl").absolute()
    require(sha(input_path) == benchmark_data["input_sha256"], "Входные данные замера изменились.")
    with input_path.open() as input_stream:
        document_ids = [json.loads(input_row)["id"] for input_row in input_stream]
    require(len(document_ids) == 3000, "Неверное количество входных документов.")
    compute_device = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
            "-i",
            "0",
        ],
        text=True,
    ).strip()
    measurements = dict(
        zip_sha256=sha(runtime_archive),
        input_sha256=sha(input_path),
        device=compute_device,
        network="AF_INET and AF_INET6 socket creation denied by seccomp",
        runs=[],
    )
    require(
        measurements["zip_sha256"]
        == json.loads((results_dir / "distribution.json").read_text())["sha256"],
        "Контрольная сумма архива поставки изменилась.",
    )
    with tempfile.TemporaryDirectory(dir=working_dir) as temporary_dir:
        root_dir = Path(temporary_dir)
        measurements["checked_files"] = prepare_run(root_dir)
        require(
            sha(root_dir / "models/study/ensemble/manifest.json") == benchmark_data["manifest"],
            "Реестр весов отличается от контрольного",
        )
        first_run, first_scores = execute(root_dir, input_path, document_ids, "first", False)
        second_run, second_scores = execute(root_dir, input_path, document_ids, "second")
        measurements["runs"] = [first_run, second_run]
        measurements["max_abs_delta"] = max(
            abs(first_score - second_score)
            for first_score, second_score in zip(first_scores, second_scores, strict=True)
        )
        measurements["changed"] = sum(
            (first_score >= 1) != (second_score >= 1)
            for first_score, second_score in zip(first_scores, second_scores, strict=True)
        )
        measurements["matches_past_csv"] = (
            first_run["sha256"] == second_run["sha256"] == benchmark_data["runs"][0]["output_sha256"]
        )
        require(
            measurements["max_abs_delta"] <= 0.001 and measurements["changed"] == 0,
            "Прогнозы не воспроизводятся.",
        )
        if arguments.long:
            file_path = root_dir / "long.jsonl"
            document_ids = stress_file(file_path)
            measurements["long_input_bytes"] = file_path.stat().st_size
            measurements["long_input_sha256"] = sha(file_path)
            measurements["long_chars_per_document"] = 650000
            measurements["long"], unused_item = execute(root_dir, file_path, document_ids, "long")
    (results_dir / "execution_limits.json").write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    main()
