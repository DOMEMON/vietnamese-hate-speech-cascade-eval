"""Measure auxiliary supervision availability under the frozen batch schedule."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_json


def main():
    torch.set_num_threads(2)
    config = read_json(ROOT / "configs/full_dev_v1.json")
    bundle_path = ROOT / "data/processed/content_controls_v1/bundle.json"
    bundle = read_json(bundle_path)
    entry = bundle["tensors"]["bridge"]["train"]
    path = ROOT / entry["path"]
    if sha256(path) != entry["sha256"]:
        raise ValueError("Reference train tensor changed")
    values = torch.load(path, weights_only=True, map_location="cpu")
    target = values["target_labels"].ne(-100).any(1).numpy()
    span = values["span_labels"].ne(-100).any(1).numpy()
    main = values["main_labels"].numpy()
    n = len(main)
    report = {"source_sha256": entry["sha256"], "config_sha256": sha256(ROOT / "configs/full_dev_v1.json"),
              "rows": n, "batch_size": config["batch_size"], "grad_accum": config["grad_accum"],
              "test_loaded": False, "gradients_measured": False, "schedules": [],
              "aligned_coverage_by_class": {}}
    for label, name in enumerate(("CLEAN", "OFFENSIVE", "HATE")):
        mask = main == label
        labels = values["span_labels"][mask]
        report["aligned_coverage_by_class"][name] = {
            "rows": int(mask.sum()), "target_rows": int(target[mask].sum()),
            "span_rows": int(span[mask].sum()), "positive_span_tokens": int(labels.eq(1).sum()),
            "negative_span_tokens": int(labels.eq(0).sum())}
    for seed in config["seeds"]:
        for epoch in range(1, config["epochs"] + 1):
            generator = torch.Generator().manual_seed(seed + 1000003 * epoch)
            order = torch.randperm(n, generator=generator).numpy()
            batches = []
            for start in range(0, n, config["batch_size"]):
                indices = order[start:start + config["batch_size"]]
                batches.append((bool(target[indices].any()), bool(span[indices].any())))
            flags = np.asarray(batches)
            steps = np.asarray([flags[start:start + config["grad_accum"]].any(0)
                                for start in range(0, len(flags), config["grad_accum"])])
            report["schedules"].append({"seed": seed, "epoch": epoch, "physical_batches": len(flags),
                "batches_no_target": int((~flags[:, 0]).sum()), "batches_no_span": int((~flags[:, 1]).sum()),
                "batches_no_auxiliary": int((~flags.any(1)).sum()), "batches_both_tasks": int(flags.all(1).sum()),
                "optimizer_steps": len(steps), "steps_no_auxiliary": int((~steps.any(1)).sum()),
                "fraction_no_target": float((~flags[:, 0]).mean()),
                "fraction_no_span": float((~flags[:, 1]).mean()),
                "fraction_no_auxiliary": float((~flags.any(1)).mean())})
    report["mean_batch_fractions"] = {name: float(np.mean([row[name] for row in report["schedules"]]))
                                       for name in ("fraction_no_target", "fraction_no_span", "fraction_no_auxiliary")}
    report["interpretation"] = ("Masked means are computed within physical batches before accumulation. "
        "Accumulation does not turn them into a global valid-label mean over 16 rows. "
        "Availability diagnostic alone does not establish harmful task-gradient interference.")
    if sha256(path) != entry["sha256"]:
        raise ValueError("Source tensor changed during diagnostic")
    write_json(ROOT / "audits/auxiliary_exposure_20261011.json", report)
    print(json.dumps({"mean_batch_fractions": report["mean_batch_fractions"],
                      "aligned_coverage_by_class": report["aligned_coverage_by_class"],
                      "test_loaded": False, "gradients_measured": False}, indent=2))


if __name__ == "__main__":
    main()
