from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from pyvi import ViTokenizer

from audit_common import ROOT, read_csv, read_json, sha256, store_immutable, text_id, text_key, valid_spans, within, write_json

TARGETS = ["individual", "groups", "religion/creed", "race/ethnicity", "politics"]
PRIORITY = {"train": 0, "dev": 1, "test": 2, "functional_test": 3}


class Groups:
    def __init__(self):
        self.parents = {}

    def find(self, value):
        self.parents.setdefault(value, value)
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def dump_rows(path: Path, rows: list[dict]) -> dict:
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    digest = store_immutable(path, content.encode("utf-8"))
    return {"path": str(path.relative_to(ROOT)), "sha256": digest, "rows": len(rows)}


def main():
    manifest_path = ROOT / "audits/source_manifest.json"
    manifest = read_json(manifest_path)
    groups, source_rows, key_text = Groups(), {}, {}
    legacy_inputs = defaultdict(list)
    for source in manifest["snapshots"]:
        if source["status"] != "available" or source.get("kind") == "annotation_metadata":
            continue
        path = within(ROOT, ROOT / source["path"])
        if sha256(path) != source["sha256"]:
            raise ValueError("Source hash mismatch")
        _, rows = read_csv(path)
        entries = []
        for i, row in enumerate(rows):
            raw = row[source["text_column"]]
            key = text_key(raw, "nfc_lower")
            if not key:
                continue
            ident = text_id(key)
            groups.find(ident)
            key_text.setdefault(ident, key)
            entries.append({"raw": raw, "key": ident, "row": row, "index": i,
                            "ref": f"{source['dataset']}/{source['split']}:{i}"})
            if source["dataset"] == "vihsd_legacy":
                old_key = text_key(row["preprocessed_text"], "whitespace")
                if old_key:
                    legacy_inputs[text_id(old_key)].append(ident)
        source_rows[(source["dataset"], source["split"])] = entries
    for members in legacy_inputs.values():
        for ident in members[1:]:
            groups.union(members[0], ident)
    near_path = ROOT / "audits/near_duplicate_candidates.csv"
    audit = read_json(ROOT / "audits/dataset_audit.json")
    if audit["source_manifest_sha256"] != sha256(manifest_path) or not audit["near_duplicate"]["candidate_scan_complete"]:
        raise ValueError("Audit stale or near-duplicate scan incomplete")
    _, edges = read_csv(near_path)
    for edge in edges:
        if float(edge["jaccard"]) >= audit["near_duplicate"]["policy"]["verified_jaccard_threshold"]:
            groups.union(edge["left_group_sha256"], edge["right_group_sha256"])
    model_inputs = {}
    for count, (ident, key) in enumerate(sorted(key_text.items()), 1):
        segmented = text_key(ViTokenizer.tokenize(key), "nfc_lower")
        other = model_inputs.setdefault(text_id(segmented), ident)
        groups.union(other, ident)
        if count % 5000 == 0:
            print(f"Grouping segmented-input collisions: {count}/{len(key_text)}", flush=True)
    roles = {}
    for (dataset, split), entries in source_rows.items():
        for entry in entries:
            gid = groups.find(entry["key"])
            roles[gid] = max(roles.get(gid, 0), PRIORITY[split])
    outputs, summary = {}, {}
    quarantine = Counter()

    def by_key(dataset, split):
        indexed = defaultdict(list)
        for entry in source_rows.get((dataset, split), []):
            indexed[entry["key"]].append(entry)
        return indexed

    for split in ("train", "dev"):
        primary = by_key("vihsd_legacy", split)
        targets = by_key("vithsd", split)
        spans = by_key("vihos", split)
        derived = []
        for key, entries in sorted(primary.items()):
            gid = groups.find(key)
            if roles[gid] != PRIORITY[split]:
                quarantine[f"main_{split}_protected_group"] += len(entries)
                continue
            labels = {int(e["row"]["label_id"]) for e in entries}
            if len(labels) != 1:
                quarantine[f"main_{split}_label_conflict"] += len(entries)
                continue
            item = entries[0]
            target_values = {tuple(int(e["row"][t]) for t in TARGETS) for e in targets.get(key, [])}
            matching_targets = [e for e in targets.get(key, []) if e["raw"] == item["raw"]]
            target_labels = list(next(iter(target_values))) if len(target_values) == 1 and matching_targets else [-100] * 5
            span_values, matching_spans = set(), []
            for entry in spans.get(key, []):
                values, error = valid_spans(entry["row"]["index_spans"], entry["raw"])
                if error:
                    raise ValueError("Invalid span annotation in verified source")
                span_values.add(tuple(sorted(values)))
                if entry["raw"] == item["raw"]:
                    matching_spans.append(entry)
            raw_spans = list(next(iter(span_values))) if len(span_values) == 1 and matching_spans else None
            if len(target_values) > 1:
                quarantine[f"target_{split}_annotation_conflict"] += 1
            if len(span_values) > 1:
                quarantine[f"span_{split}_annotation_conflict"] += 1
            derived.append({"row_id": key, "group_id": gid, "text": item["raw"],
                "model_text": ViTokenizer.tokenize(item["raw"]), "main_label": next(iter(labels)),
                "target_labels": target_labels, "span_indices": raw_spans,
                "source_refs": [item["ref"]] + ([e["ref"] for e in matching_targets] if target_labels[0] >= 0 else [])
                               + ([e["ref"] for e in matching_spans] if raw_spans is not None else [])})
        outputs[split] = derived
        summary[split] = {"rows": len(derived), "main_counts": dict(Counter(r["main_label"] for r in derived)),
            "target_supervised_rows": sum(r["target_labels"][0] >= 0 for r in derived),
            "span_supervised_rows": sum(r["span_indices"] is not None for r in derived)}
    for dataset, task in (("vithsd", "targets_dev"), ("vihos", "spans_dev")):
        derived = []
        for key, entries in sorted(by_key(dataset, "dev").items()):
            gid = groups.find(key)
            if roles[gid] != PRIORITY["dev"]:
                continue
            if dataset == "vithsd":
                labels = {tuple(int(e["row"][t]) for t in TARGETS) for e in entries}
            else:
                labels = {tuple(sorted(valid_spans(e["row"]["index_spans"], e["raw"])[0])) for e in entries}
            if len(labels) != 1:
                continue
            item = entries[0]
            derived.append({"row_id": key, "group_id": gid, "text": item["raw"],
                "model_text": ViTokenizer.tokenize(item["raw"]), "main_label": -100,
                "target_labels": list(next(iter(labels))) if dataset == "vithsd" else [-100] * 5,
                "span_indices": list(next(iter(labels))) if dataset == "vihos" else None,
                "source_refs": [item["ref"]]})
        outputs[task] = derived
        summary[task] = {"rows": len(derived)}
    train_groups = {r["group_id"] for r in outputs["train"]}
    dev_groups = {r["group_id"] for name, rows in outputs.items() if name != "train" for r in rows}
    test_groups = {gid for gid, rank in roles.items() if rank >= PRIORITY["test"]}
    if train_groups & (dev_groups | test_groups) or dev_groups & test_groups:
        raise ValueError("Cross-task group leakage remains")
    train_inputs = {text_key(r["model_text"], "nfc_lower") for r in outputs["train"]}
    if any(text_key(r["model_text"], "nfc_lower") in train_inputs for name, rows in outputs.items() if name != "train" for r in rows):
        raise ValueError("Actual segmented-input train/dev collision remains")
    folder = ROOT / "data/processed/pilot_v1"
    files = {name: dump_rows(folder / f"{name}.jsonl", rows) for name, rows in outputs.items()}
    report = {"protocol_id": "target_evidence_pilot_v1_20261009", "files": files, "counts": summary,
        "source_manifest_sha256": sha256(manifest_path), "near_edges_sha256": sha256(near_path),
        "builder_sha256": sha256(Path(__file__)), "quarantine_counts": dict(quarantine),
        "group_policy": "NFC lower whitespace exact + legacy-input equality + verified near edges + segmented-input equality; test then dev then train",
        "auxiliary_join": "Native annotation from same split, consistent within exact group, identical raw text only",
        "raw_sources_unchanged": True, "test_texts_exported": False, "test_labels_used": False,
        "cross_task_train_dev_group_overlap": 0, "train_test_group_overlap": 0}
    write_json(folder / "manifest.json", report)
    print(json.dumps({"counts": summary, "quarantine": dict(quarantine)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
