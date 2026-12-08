"""Invoke the frozen full trainer with only its data-loading entry point adapted."""
from __future__ import annotations

from . import train_full
from .content_data import CONTROL_FILES, load_control_views
from tools.audit_common import ROOT, sha256


def content_code_hashes():
    return {name: sha256(ROOT / name) for name in (*train_full.CODE_FILES, *CONTROL_FILES)}


def main():
    old_encode, old_hashes = train_full.encode_views, train_full.code_hashes
    try:
        train_full.encode_views = load_control_views
        train_full.code_hashes = content_code_hashes
        train_full.main()
    finally:
        train_full.encode_views, train_full.code_hashes = old_encode, old_hashes


if __name__ == "__main__":
    main()
