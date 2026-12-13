"""Validate the new corpus without using any detector outputs."""

import argparse
import collections
import re
from difflib import SequenceMatcher

from detector.data import lang, read, sha, shingles, write
from scripts.assemble import prose
from scripts.corpus import B, D, M, previous


def quality(x, r):
    s = prose(re.sub(r"<think>.*?</think>", "", x["raw"], flags=re.S | re.I))
    if not s or not 0.63 <= len(s) / len(r["text"]) <= 1.50:
        return "length", None
    if not s.endswith((".", "?", "!", "»", '"', "”")) or "\ufffd" in s or lang(s) != r["lang"]:
        return "format", None
    if re.search(
        r"(?i)^(вот |конечно|новая версия|переписанный|sure[,!. ]|certainly|here('s| is| are)|sorry|i cannot|as an ai)|не могу|исходный текст|<\||</?think|\[INST\]|[一-龥]|\x60{3}|rewritten (version|text|passage)|provided text|https?://",
        s,
    ):
        return "boilerplate", None
    sim = SequenceMatcher(None, r["text"].lower().split(), s.lower().split(), autojunk=False).ratio()
    if sim > 0.85:
        return "copy", None
    if len(shingles(s)) < 0.84 * (len(s.split()) - 3):
        return "repeat", None
    assert x["generator"] == r["assigned"]
    family = {"Qwen3-4B": "Qwen", "SmolLM3-3B": "SmolLM", "Phi-4-mini-instruct": "Phi"}[r["assigned"]]
    return "accept", dict(
        r,
        id=sha(r["id"] + r["assigned"])[:18],
        text=s,
        text_hash=sha(s),
        length_chars=len(s),
        label=1,
        generator=r["assigned"],
        generator_family=family,
        generation_type="rewrite",
        generation_parameters=x["generation_parameters"],
        provenance="local/detector",
        label_confidence="controlled",
        parent_id=r["id"],
        prompt_id=sha(x["prompt"]),
        similarity=round(sim, 4),
    )


def build(mode):
    raw = list(read(D / "originals.jsonl"))
    parents = {r["id"]: r for r in raw if r["assigned"]}
    counts = collections.Counter()
    done = set()
    out = [r for r in raw if r["assigned"] is None]
    seen = {sha(r["text"].casefold()) for r in raw}
    for path in sorted(B.glob("*.jsonl")):
        for x in read(path):
            h = parents[x["parent_id"]]
            assert h["id"] not in done
            done.add(h["id"])
            reason, g = quality(x, h)
            if g is not None:
                key = sha(g["text"].casefold())
                if key in seen:
                    reason = "duplicate"
                else:
                    g["provenance"] = str(path)
                    out.extend([h, g])
                    seen.add(key)
            counts[(h["lang"], h["split"], reason)] += 1
    print(len(done), "of", len(parents), sorted(counts.items()), flush=True)
    if mode == "pilot":
        return
    if mode == "train":
        assert all(r["id"] in done for r in parents.values() if r["split"] != "test")
        out = [r for r in out if not r["split"].startswith("test")]
    else:
        assert set(parents) == done
    # Inverted index of 4-word shingles. Within one split allow close
    # human-rewrite pairs, while rejecting duplicates across families of texts.
    old = list(previous())
    hashes = {sha(r["text"].casefold()) for r in old}
    inverted = collections.defaultdict(list)
    sizes = {}

    def index(r):
        sig = shingles(r["text"])
        for g in sig:
            inverted[g].append(r["id"])
        sizes[r["id"]] = (r["source_document_id"], len(sig))

    for r in {x["id"]: x for x in old}.values():
        index(r)
    for r in out:
        key = sha(r["text"].casefold())
        assert key not in hashes
        hashes.add(key)
        sig = shingles(r["text"])
        hits = collections.Counter(k for g in sig for k in inverted.get(g, ()))
        for k, n in hits.items():
            parent, length = sizes[k]
            if parent != r["source_document_id"] and n > 0.5 * min(len(sig), length):
                raise ValueError((k, r["id"]))
        index(r)
    assert len({r["id"] for r in out}) == len(out)
    if mode == "final" and (D / "train.jsonl").exists():
        assert [x for x in out if not x["split"].startswith("test")] == list(read(D / "train.jsonl"))
    write(D / (mode + ".jsonl"), out)
    write(M / (mode + ".jsonl"), [{k: v for k, v in x.items() if k != "text"} for x in out])
    print("verified", len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "train", "final"])
    build(p.parse_args().mode)
