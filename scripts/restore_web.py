"""Try to reconstruct the manually selected article segments. Fail closed on page drift."""

import re

from detector.data import RAW, norm, read, sha, write
from detector.web import dom, fetch, strip_disclosures


def restore(manifest, markup):
    root = dom.fromstring(markup, parser=dom.HTMLParser(no_network=True))
    for el in root.xpath("//script|//style|//nav|//footer|//noscript|//iframe"):
        el.drop_tree()
    variants = [
        norm(" ".join(root.itertext())),
        norm(root.text_content()),
        norm(" ".join(e.text_content() for e in root.xpath("//p|//h2|//li|//blockquote"))),
    ]
    parts = []
    for rule in manifest["selectors"]:
        answer = None
        for txt in variants:
            if manifest["domain"] == "devonhousecreative.com":
                txt = re.sub(r" *\([^)]*\)", "", txt)
            for hit in re.finditer(re.escape(rule["start"]), txt):
                phrase = " ".join(txt[hit.start() :].split()[: rule["words"]])
                if sha(phrase) == rule["hash"]:
                    answer = phrase
        if answer is None:
            raise ValueError("Passage has changed or could not be located")
        parts.append(answer)
    if sha(strip_disclosures(" ".join(parts))) != manifest["text_hash"]:
        raise ValueError("Digest mismatch")
    return dict(
        source_url=manifest["source_url"],
        parts=parts,
        topic=manifest["topic"],
        generator=manifest["generator"],
        provenance=manifest["provenance"],
        split=manifest["split"],
        disclosure="",
    )


if __name__ == "__main__":
    dest = RAW / "disclosures.jsonl"
    if dest.exists():
        raise SystemExit("Existing manual collection preserved")
    restored = []
    missing = []
    for m in read("data/manifests/web.jsonl"):
        if m["source"] != "published":
            continue
        try:
            restored.append(restore(m, fetch(m["source_url"])))
        except Exception as e:
            missing.append((m["source_url"], str(e)))
    if missing:
        write(RAW / "recovered.jsonl", restored)
        raise SystemExit(f"Incomplete recovery. Manual verification required for {missing}")
    write(dest, restored)
    print("All passages match. Original disclosure text still requires separate manual retrieval.")
