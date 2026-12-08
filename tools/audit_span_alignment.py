from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from audit_common import ROOT, read_json, sha256, write_csv, write_json

sys.path.insert(0, str(ROOT))
from src.alignment import encode_aligned


def main():
    config = read_json(ROOT / "configs/pilot_v1.json")
    manifest = read_json(ROOT / config["data_dir"] / "manifest.json")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["model_revision"],
                                             local_files_only=True, use_fast=False)
    summaries, rejected = {}, []
    for name in ("train", "dev", "targets_dev", "spans_dev"):
        entry = manifest["files"][name]
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("Derived view hash mismatch")
        counts, issues = Counter(), Counter()
        for position, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            row = json.loads(line)
            payload, audit = encode_aligned(row, tokenizer, config["max_length"])
            counts["rows"] += 1
            counts["span_annotation_rows"] += int(audit["span_available"])
            counts["span_aligned_rows"] += int(any(label >= 0 for label in payload["span_labels"]))
            counts["truncated_rows"] += int(audit["truncated"])
            counts["positive_span_tokens_retained"] += audit["positive_tokens_retained"]
            if audit["issue"]:
                issues[audit["issue"]] += 1
                if audit["span_available"]:
                    rejected.append({"view": name, "row_id": row["row_id"], "reason": audit["issue"]})
            if position % 5000 == 0:
                print(f"Alignment audit: {name} {position}/{entry['rows']}", flush=True)
        summaries[name] = {"counts": dict(counts), "all_row_issue_counts": dict(issues), "token_id_parity_verified": True}
    output = {"config_sha256": sha256(ROOT / "configs/pilot_v1.json"),
              "data_manifest_sha256": sha256(ROOT / config["data_dir"] / "manifest.json"),
              "alignment_code_sha256": sha256(ROOT / "src/alignment.py"), "max_length": config["max_length"],
              "views": summaries, "rejected_span_rows": len(rejected), "test_loaded": False,
              "metric_scope": "Alignment and truncation audit only; no model inference"}
    write_json(ROOT / "audits/pilot_span_alignment.json", output)
    write_csv(ROOT / "audits/pilot_span_rejections.csv", rejected, ["view", "row_id", "reason"])
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
