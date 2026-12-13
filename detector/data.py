import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

CFG = json.loads(Path("configs/run.json").read_text())
SEED = CFG["seed"]
RAW = Path("data/raw")
PROC = Path("data/processed")
GEN = Path("data/generated")
QW = "Qwen3.5-0.8B"
Q2 = "Qwen2.5-0.5B-Instruct"
IBM = "granite-3.1-1b-a400m-instruct"
PYTH = "pythia-410m"


def read(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def write(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def domain(url):
    host = (urlsplit(url).hostname or "").lower().split(".")
    return ".".join(
        host[-(3 if ".".join(host[-2:]) in {"co.uk", "com.au", "co.nz", "co.za", "com.br"} else 2) :]
    )


def lang(s):
    letters = sum(map(str.isalpha, s)) or 1
    if len(re.findall("[а-яёА-ЯЁ]", s)) / letters > 0.6:
        return "ru"
    if len(re.findall("[a-zA-Z]", s)) / letters > 0.8:
        return "en"
    return "other"


def shingles(s):
    w = re.findall(r"\w+", s.casefold())
    return set(zip(w, w[1:], w[2:], w[3:]))


def clean(s):
    return (
        len(s) >= 250
        and "\ufffd" not in s
        and sum(c.isalpha() for c in s) / len(s) > 0.70
        and not re.search(
            r"(?i)www\.|https?://|@|copyright|privacy policy|cookies?|sign up|log in|read more|all rights|translator|translate this|add to cart|subscribe|shipping|order now|in stock|click here|\d{7}|lorem ipsum|[{}<>]|\.\.\.",
            s,
        )
        and len(set(s.lower().split())) / len(s.split()) > 0.48
    )


def excerpt(text, limit=455):
    s = norm(text)
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", s[:limit])]
    return s[: ends[-1]] if ends else ""


def record(source, i, url, s, split, stamp=None):
    k = sha(url)[:18]
    return dict(
        id=k,
        source=source,
        source_url=url,
        source_document_id=k,
        topic_id=k,
        domain=domain(url),
        row=i,
        split=split,
        crawl_date=stamp,
        publication_date=None,
        lang=lang(s),
        label=0,
        text=s,
        text_hash=sha(s),
        length_chars=len(s),
        generator="human",
        generator_family="human",
        generation_type="original",
        label_confidence="historical" if stamp else "translated",
        provenance="CC archived before 2020" if stamp else "FLORES passage via Belebele",
    )


def prepare():
    rows, web = [], []
    used = set()
    sigs = set()

    def distinct(s):
        sig = shingles(s)
        if not sig or len(sig & sigs) / len(sig) > 0.18:
            return False
        sigs.update(sig)
        return True

    c4 = enumerate(read(next(RAW.glob("c4-train*gz"))))
    ru = enumerate(read(RAW / "rus_Cyrl.jsonl"))
    for split, (en_count, ru_count) in CFG["n_groups"].items():
        group = []
        for i, x in c4:
            d = domain(x["url"])
            s = excerpt(x["text"])
            if not d or d in used or not clean(s) or lang(s) != "en" or not distinct(s):
                continue
            used.add(d)
            group.append(record("c4", i, x["url"], s, split, x["timestamp"]))
            if len(group) == en_count:
                break
        for i, x in ru:
            s = excerpt(x["flores_passage"])
            if x["link"] in used or not clean(s) or lang(s) != "ru" or not distinct(s):
                continue
            used.add(x["link"])
            group.append(record("belebele", i, x["link"], s, split))
            if len(group) == en_count + ru_count:
                break
        assert len(group) == en_count + ru_count
        rows += group
    # Mix splits in generation batches. Ordering is fixed before sampling.
    rows.sort(key=lambda r: sha(str(SEED) + r["id"]))
    write(PROC / "originals.jsonl", rows)
    for split, n in CFG["web"].items():
        group = []
        for i, x in c4:
            d = domain(x["url"])
            s = norm(x["text"])
            if not d or d in used or "wiki" in d or not 540 <= len(s) <= 3500:
                continue
            if (
                not clean(s)
                or lang(s) != "en"
                or len(re.findall(r"[.!?] ", s)) < 5
                or not s.endswith((".", "!", "?"))
                or not distinct(s)
            ):
                continue
            used.add(d)
            r = record("c4", i, x["url"], s, split, x["timestamp"])
            r["archive"] = (
                "https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00000-of-01024.json.gz#row="
                + str(i)
            )
            group.append(r)
            if len(group) == n:
                break
        web += group
    write(PROC / "archive.jsonl", web)


if __name__ == "__main__":
    prepare()
