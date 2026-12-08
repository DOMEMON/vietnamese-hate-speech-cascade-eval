from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def within(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside the intended workspace: {resolved}")
    return resolved


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload) -> None:
    path = within(ROOT, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def store_immutable(path: Path, payload: bytes) -> str:
    path = within(ROOT, path)
    digest = hashlib.sha256(payload).hexdigest().upper()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path) != digest:
            raise ValueError(f"Immutable snapshot differs; refusing overwrite: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
        path.chmod(stat.S_IREAD)
    return digest


def clone_file(source: Path, destination: Path, source_root: Path) -> dict:
    source = within(source_root, source)
    destination = within(ROOT, destination)
    original = sha256(source)
    clone_hash = store_immutable(destination, source.read_bytes())
    after = sha256(source)
    if original != clone_hash or original != after:
        raise ValueError(f"Source/copy integrity mismatch: {source}")
    return {
        "source": str(source), "path": str(destination.relative_to(ROOT)),
        "sha256": clone_hash, "bytes": source.stat().st_size,
        "source_unchanged_verified": True,
    }


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        if not columns:
            raise ValueError(f"Missing CSV header: {path}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"Duplicate CSV headers: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV rows with missing or extra fields: {path}")
    return columns, rows


def text_key(value: str | None, profile: str) -> str:
    text = value or ""
    if profile == "raw":
        return text
    if profile == "whitespace":
        return " ".join(text.split())
    text = unicodedata.normalize("NFC", text).lower()
    if profile == "nfc_lower":
        return " ".join(text.split())
    if profile == "punctuation_candidate":
        text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
        return " ".join(text.split())
    raise ValueError(f"Unknown normalization profile: {profile}")


def text_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def valid_spans(value: str, text: str) -> tuple[list[int], str | None]:
    try:
        spans = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return [], "span_json_invalid"
    if not isinstance(spans, list):
        return [], "span_not_list"
    if any(type(index) is not int or not 0 <= index < len(text) for index in spans):
        return [], "span_index_out_of_bounds_or_non_integer"
    if len(set(spans)) != len(spans):
        return spans, "duplicate_span_indices"
    return spans, None


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path = within(ROOT, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
