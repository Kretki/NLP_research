"""Восстановление ранее проверенных фрагментов."""

import re

from detector.data import norm, raw_data_dir, read, sha, write
from detector.web import dom, fetch, strip_disclosures


def restore(manifest, markup_text):
    html_root = dom.fromstring(markup_text, parser=dom.HTMLParser(no_network=True))
    for html_element in html_root.xpath("//script|//style|//nav|//footer|//noscript|//iframe"):
        html_element.drop_tree()
    variants = [
        norm(" ".join(html_root.itertext())),
        norm(html_root.text_content()),
        norm(
            " ".join(
                page_element.text_content()
                for page_element in html_root.xpath("//p|//h2|//li|//blockquote")
            )
        ),
    ]
    text_parts = []
    for socket_rule in manifest["selectors"]:
        answer_text = None
        for input_text in variants:
            if manifest["domain"] == "devonhousecreative.com":
                input_text = re.sub(r" *\([^)]*\)", "", input_text)
            for match_result in re.finditer(re.escape(socket_rule["start"]), input_text):
                search_phrase = " ".join(
                    input_text[match_result.start() :].split()[: socket_rule["words"]]
                )
                if sha(search_phrase) == socket_rule["hash"]:
                    answer_text = search_phrase
        if answer_text is None:
            raise ValueError("Фрагмент изменён или отсутствует.")
        text_parts.append(answer_text)
    if sha(strip_disclosures(" ".join(text_parts))) != manifest["text_hash"]:
        raise ValueError("Контрольная сумма не совпадает.")
    return dict(
        source_url=manifest["source_url"],
        parts=text_parts,
        topic=manifest["topic"],
        generator=manifest["generator"],
        provenance=manifest["provenance"],
        split=manifest["split"],
        disclosure="",
    )


if __name__ == "__main__":
    destination = raw_data_dir / "disclosures.jsonl"
    if destination.exists():
        raise SystemExit("Собранная вручную выборка уже существует. Перезапись отменена.")
    restored = []
    missing_rows = []
    for page_metadata in read("data/manifests/web.jsonl"):
        if page_metadata["source"] != "published":
            continue
        try:
            restored.append(restore(page_metadata, fetch(page_metadata["source_url"])))
        except Exception as caught_error:
            missing_rows.append((page_metadata["source_url"], str(caught_error)))
    if missing_rows:
        write(raw_data_dir / "recovered.jsonl", restored)
        raise SystemExit(
            f"Часть страниц не восстановлена. Требуется ручная проверка записей {missing_rows}"
        )
    write(destination, restored)
    print("Фрагменты совпадают. Сведения об авторстве восстанавливаются отдельно.")
