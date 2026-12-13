"""Audit generated variants before attaching labels. Rebuildable from batch files."""

import argparse
import collections
import re
from difflib import SequenceMatcher

from detector.data import GEN, IBM, PROC, PYTH, Q2, QW, excerpt, lang, norm, read, sha, shingles, write


def prose(text):
    return norm(re.sub(r"(?m)^\s*(?:#{1,6}|[-*])\s+", "", text.replace("**", "")))


def clean_reply(x):
    y = re.sub(r"<think>.*?</think>", "", x["raw"], flags=re.S | re.I).strip()
    if x["generator"] == PYTH:
        y = x["prompt"] + (" " if x["raw"][:1].isspace() else "") + y
    y = re.sub(
        r"^(?:\*\*)?(?:rewritten (?:passage|text)|rephrased passage|итоговый текст|переписанный текст|summary|пересказ):\**\s*",
        "",
        y,
        flags=re.I,
    )
    return excerpt(prose(y), 520)


def audit(rows):
    by_key = {}
    sh = []
    conflicts = []
    for r in rows:
        for k in ("id", "source_url", "text_hash", "source_document_id", "topic_id"):
            key = (k, r[k])
            if by_key.setdefault(key, r["split"]) != r["split"]:
                conflicts.append(key)
        sig = shingles(r["text"])
        for old, other in sh:
            if old["split"] == r["split"]:
                continue
            if len(sig & other) > 0.55 * min(len(sig), len(other)):
                conflicts.append((old["id"], r["id"]))
        sh.append((r, sig))
    if conflicts:
        raise ValueError(conflicts[:10])
    return len(rows)


def build(partial=False):
    originals = {r["id"]: r for r in read(PROC / "originals.jsonl")}
    seen = set()
    for r in originals.values():
        s = prose(r["text"])
        r.update(text=s, text_hash=sha(s), length_chars=len(s))
        seen.add(sha(s.casefold()))
    positives = []
    rejected = []
    borderline = []
    parents = dict(originals)
    files = sorted(GEN.glob("*.jsonl"), key=lambda p: ("paraphrase" in p.name, p.name))
    for path in files:
        for x in read(path):
            h = parents[x["id"]]
            s = clean_reply(x)
            k = x["generator"]
            sim = SequenceMatcher(
                None, h["text"].lower().split(), s.lower().split(), autojunk=False
            ).ratio()
            r = dict(
                h,
                id=sha(x["id"] + k + x["mode"])[:18],
                label=1,
                text=s,
                text_hash=sha(s),
                length_chars=len(s),
                generator=k,
                generator_family={QW: "Qwen", Q2: "Qwen", IBM: "Granite", PYTH: "Pythia"}[k],
                generation_type=x["generation_type"],
                generation_parameters=x["generation_parameters"],
                prompt_id=sha(x["prompt"]),
                parent_id=h["id"],
                provenance="local/" + path.name,
                label_confidence="controlled",
                similarity=round(sim, 4),
                mode=x["mode"],
            )
            reason = None
            if not 185 <= len(s) <= 520:
                reason = "length"
            elif lang(s) != h["lang"] or "\ufffd" in s:
                reason = "language/encoding"
            elif sha(s.casefold()) in seen:
                reason = "duplicate"
            elif re.search(
                r"(?i)\b(?:as an ai|as a language model|my apologies|i cannot|i.m sorry|cannot produce|сохрани детали|выведи только|provided text|the (?:original )?passage|this text|the rewritten|rephrase|rewrite this|sure[,!]|here (?:is|are)|вот (?:текст|переписан|переработан)|без заголовка|в данном отрывке|данный текст|отрывок|не могу)\b|^вот (?:перефраз|перепис|переработ|измен|вариант|версия)|^certainly[.!,:]|<\||</?think|\[INST\]|https?://|\*\*|www\.",
                s,
            ):
                reason = "boilerplate"
            elif len(shingles(s)) < 0.82 * (len(s.split()) - 3):
                reason = "repetition"
            elif sim > 0.82 or x["mode"] == "edit":
                borderline.append(dict(r, label=None, label_confidence="ambiguous"))
                continue
            if reason:
                rejected.append(dict(id=r["id"], reason=reason, generator=k))
                continue
            seen.add(sha(s.casefold()))
            positives.append(r)
            parents[r["id"]] = r
    used = {r["source_document_id"] for r in positives}
    rows = [r for r in originals.values() if r["id"] in used] + positives
    web = list(read(PROC / "web.jsonl"))
    audit(rows + web)
    assert not {r["domain"] for r in rows} & {r["domain"] for r in web}
    print(
        "groups",
        len(used),
        "counts",
        collections.Counter((r["split"], r["generator"], r["lang"]) for r in rows),
    )
    print("rejected", collections.Counter(r["reason"] for r in rejected), "borderline", len(borderline))
    if partial:
        write(PROC / "partial.jsonl", rows)
        return
    write(PROC / "pairs.jsonl", rows)
    write(PROC / "borderline.jsonl", borderline)
    write("results/rejected.jsonl", rejected)
    write("data/manifests/pairs.jsonl", ({k: v for k, v in r.items() if k != "text"} for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    build(p.parse_args().partial)
