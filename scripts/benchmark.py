import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

from detector.data import PROC, RAW, read, write


def build():
    docs = []
    for r in read(PROC / "pairs.jsonl"):
        docs.append(dict(id=r["id"], text=r["text"]))
    for i, r in enumerate(islice(read(next(RAW.glob("c4-validation*gz"))), 2996 - len(docs))):
        docs.append(dict(id=f"archive-{i}", text=r["text"][:650000]))
    docs.extend(
        [
            dict(id="empty", text=""),
            dict(id="one", text="ñ"),
            dict(id='тест,"🚲', text="Привет! 你好 — é"),
            dict(id="long", text=("Русский и English. 天気は晴れ。 " * 35000)[:650000]),
        ]
    )
    assert len({x["id"] for x in docs}) == 3000 and len(docs[-1]["text"]) == 650000
    return docs


def main(device="cuda"):
    cli = "predict.py"
    folder = Path("results/detector")
    folder.mkdir(exist_ok=True, parents=True)
    docs = build()
    inp = Path("data/cache/bench.jsonl")
    write(inp, docs)
    stats = []
    predictions = []
    for i in range(2):
        out = folder / f"bench{i}.csv"
        metrics = folder / f"profile{i}.json"
        opts = ["--device", device] + ["--profile", str(metrics)]
        start = time.perf_counter()
        proc = subprocess.Popen([sys.executable, cli, "--input", str(inp), "--output", str(out), *opts])
        pid, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        if proc.returncode:
            raise RuntimeError("Prediction failed")
        dt = time.perf_counter() - start
        with out.open(encoding="utf8") as f:
            rd = csv.DictReader(f)
            assert rd.fieldnames == ["id", "score", "pred"]
            rows = list(rd)
        assert [x["id"] for x in rows] == [x["id"] for x in docs]
        scores = np.array([float(x["score"]) for x in rows])
        labels = np.array([int(x["pred"]) for x in rows])
        assert np.isfinite(scores).all() and set(labels) <= {0, 1}
        profile = json.loads(metrics.read_text())
        assert np.array_equal(
            labels,
            scores >= json.loads(Path("models/detector/selected.json").read_text())["threshold"],
        )
        predictions.append((scores, labels))
        stats.append(
            dict(
                elapsed_s=dt,
                profile=profile,
                docs_s=len(docs) / dt,
                peak_mib=usage.ru_maxrss / 1024,
                sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            )
        )
    delta = float(np.max(abs(predictions[0][0] - predictions[1][0])))
    changed = int(sum(predictions[0][1] != predictions[1][1]))
    report = dict(
        runs=stats,
        docs=len(docs),
        chars=sum(len(r["text"]) for r in docs),
        max_chars=max(len(x["text"]) for x in docs),
        median_chars=float(np.median([len(x["text"]) for x in docs])),
        max_delta=delta,
        changed=changed,
        device=device,
        input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
    )
    (folder / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(report)
    assert delta <= 1e-3 and changed == 0 and max(x["elapsed_s"] for x in stats) < 1800


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    main(p.parse_args().device)
