"""Archive public primary papers and page-numbered extracted text for research review."""
import hashlib
import json
from pathlib import Path

import pymupdf
import requests

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "reference/literature/20261010"


def main():
    registry = json.loads((ROOT / "docs/research/04_source_registry_20261010.json").read_text(encoding="utf-8"))
    DESTINATION.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in registry["papers"]:
        record = dict(entry)
        path = DESTINATION / (entry["id"] + ".pdf")
        try:
            if not path.exists():
                response = requests.get(entry["pdf"], timeout=35)
                response.raise_for_status()
                if not response.content.startswith(b"%PDF"):
                    raise ValueError("Response is not a PDF")
                path.write_bytes(response.content)
            with pymupdf.open(path) as document:
                content = "\n".join(f"\n=== PDF PAGE {index + 1} ===\n{page.get_text()}" for index, page in enumerate(document))
                record["pages"] = len(document)
            path.with_suffix(".txt").write_text(content, encoding="utf-8")
            record.update(status="downloaded", path=str(path.relative_to(ROOT)),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
        except Exception as error:
            record.update(status="unavailable", error=str(error))
        records.append(record)
        (DESTINATION / "manifest.json").write_text(json.dumps({"review_date": registry["review_date"], "papers": records}, indent=2), encoding="utf-8")
        print(json.dumps({k:record[k] for k in ("id", "status", "pages", "error") if k in record}), flush=True)


if __name__ == "__main__":
    main()
