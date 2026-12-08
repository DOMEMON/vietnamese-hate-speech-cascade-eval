"""Summarize existing journal artifacts on CPU; no raw data, inference or training."""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_json

DESTINATION = ROOT / "audits/journal_synthesis_20261017"


def describe(values):
    vals = [float(v) for v in values if v is not None]
    return {"defined": len(vals), "mean": statistics.mean(vals) if vals else None,
            "median": statistics.median(vals) if vals else None,
            "min": min(vals) if vals else None, "p95": float(np.quantile(vals, 0.95)) if vals else None,
            "max": max(vals) if vals else None,
            "negative_fraction": sum(v < 0 for v in vals) / len(vals) if vals else None}


def main():
    paths = {
        "pilot": "experiments/pilot_v1/suite_summary.json",
        "full": "experiments/full_dev_v1/suite_summary.json",
        "factorial": "experiments/aux_ablation_v1/suite_summary.json",
        "content": "experiments/content_controls_v1/suite_summary.json",
        "native": "experiments/vicorpreviews_native_v1/suite_summary.json",
        "native_analysis": "audits/vicorpreviews_native_analysis_v1/analysis.json",
        "auxiliary": "audits/native_aux_dev_v1/summary.json",
        "auxiliary_span": "audits/native_aux_dev_v1/subgroup_analysis.json",
        "probe_lock": "experiments/native_gradient_probe_v1/probe_lock.json",
        "probe_result": "experiments/native_gradient_probe_v1/full/result.json",
        "probe_budget": "experiments/native_gradient_probe_v1/budget_ledger.json",
        "backbone_sources": "docs/research/21_BASELINE_SOURCE_SNAPSHOT_20261017.json",
    }
    sources = {name: read_json(ROOT / path) for name, path in paths.items()}
    if any(sources[name]["test_loaded"] for name in
           ("pilot", "full", "factorial", "content", "native", "native_analysis", "auxiliary", "auxiliary_span", "probe_result")):
        raise ValueError("Unexpected test evaluation in the summarized scope")
    if not all(sources[name]["complete"] for name in ("factorial", "content", "native", "probe_result")):
        raise ValueError("Incomplete source suite")
    counts = {"full_dev": sum(a["runs"] for a in sources["full"]["summary"]),
              "factorial_new": sources["factorial"]["completed_runs_including_reference"] - 3,
              "content_new": sources["content"]["completed_new_runs"],
              "native": sources["native"]["completed_runs"]}
    if counts != {"full_dev": 9, "factorial_new": 9, "content_new": 6, "native": 6}:
        raise ValueError("Unexpected full-run accounting")

    vihsd = {}
    for entry in sources["full"]["summary"]:
        vihsd[entry["variant"]] = {"origin": paths["full"], "metrics": entry["development_metrics"]}
    for entry in sources["content"]["summary"]:
        vihsd[entry["arm"]] = {"origin": paths["content"], "metrics": entry["metrics"]}
    # MTS is the same three training runs in the full, factorial and content summaries.
    if vihsd["multitask"]["metrics"]["macro_f1"]["mean"] != vihsd["mts"]["metrics"]["macro_f1"]["mean"]:
        raise ValueError("Reused MTS summary differs")
    native = {entry["arm"]: entry["metrics"] for entry in sources["native"]["summary"]}
    auxiliary = {}
    for entry in sources["auxiliary"]["summary"]:
        if entry["arm"] in {"mt", "mts"}:
            auxiliary[entry["arm"]] = {key: entry["metrics"][key] for key in (
                "target_detection.harmonic_of_mean_pr_f1", "target_with_level.harmonic_of_mean_pr_f1")}
    for entry in sources["auxiliary_span"]["summary"]:
        if entry["arm"] in {"ms", "mts"}:
            auxiliary.setdefault(entry["arm"], {}).update({key: entry["metrics"][key] for key in (
                "positive_gold_mean_character_f1", "empty_gold_false_positive_rate", "positive_gold_rows", "empty_gold_rows")})

    folder = ROOT / "experiments/native_gradient_probe_v1/full"
    window_paths = sorted((folder / "windows").glob("*.json"))
    lock_hash = sha256(ROOT / paths["probe_lock"])
    expected = {(arm, seed, mode, panel, w) for arm in ("m0", "ms") for seed in (42, 2024, 3407)
                for mode in ("eval", "dropout") for panel in ("distribution", "diagnostic") for w in range(8)}
    seen, groups, pooled = set(), defaultdict(list), defaultdict(list)
    for path in window_paths:
        record = read_json(path)
        ident = record["identity"]
        key = tuple(ident[k] for k in ("arm", "seed", "mode", "panel", "window"))
        if (key not in expected or key in seen or ident["lock_sha256"] != lock_hash
                or ident["smoke_only"] or not record["complete"] or record["optimizer_steps"]
                or record["test_loaded"] or record["dev_examples_loaded"]):
            raise ValueError(f"Invalid diagnostic identity: {path.name}")
        seen.add(key)
        gradients = record["accumulated_gradients"]
        groups[key[:4]].append(gradients)
        pooled[(ident["arm"], ident["mode"], ident["panel"])].append(gradients)
    if seen != expected or sources["probe_result"]["completed_windows"] != len(expected):
        raise ValueError("Missing diagnostic windows")
    invariants = sorted(folder.glob("*_invariants.json"))
    if len(invariants) != 6:
        raise ValueError("Missing checkpoint invariants")
    for path in invariants:
        record = read_json(path)
        if record["lock_sha256"] != lock_hash or not record["unchanged"] or not record["parameter_grads_unset"]:
            raise ValueError("Read-only invariant failed")

    def gradient_stats(records):
        result = {"windows": len(records)}
        for main_term in ("main", "main_cb"):
            for span_term in ("span_w1", "span_w10"):
                key = f"{main_term}:{span_term}"
                result[f"ratio/{key}"] = describe(r["weighted_span_to_main_norm_ratio"][key] for r in records)
                result[f"cosine/{key}"] = describe(r["cosines"][key] for r in records)
                result[f"cosine/{main_term}+rdrop:{span_term}"] = describe(
                    r["cosines"][f"{main_term}+rdrop:{span_term}"] for r in records)
        result["ratio_w10_lower_than_w1_windows"] = sum(
            r["weighted_span_to_main_norm_ratio"]["main:span_w10"]
            < r["weighted_span_to_main_norm_ratio"]["main:span_w1"]
            for r in records if r["weighted_span_to_main_norm_ratio"]["main:span_w1"] is not None
            and r["weighted_span_to_main_norm_ratio"]["main:span_w10"] is not None)
        return result

    probe = {"by_seed_mode_panel": {"/".join(map(str, key)): gradient_stats(vals) for key, vals in sorted(groups.items())},
             "pooled_windows_descriptive_only": {"/".join(key): gradient_stats(vals) for key, vals in sorted(pooled.items())},
             "completed_windows": len(seen), "unchanged_checkpoint_invariants": len(invariants),
             "elapsed_seconds_including_smoke": sum(a["elapsed_seconds"] for a in sources["probe_budget"]["attempts"]),
             "peak_cuda_allocated_gib": sources["probe_result"]["peak_cuda_allocated_gib"],
             "interpretation": "Fixed training panels and selected checkpoints; no new independent samples or causal estimates"}
    input_files = [ROOT / path for path in paths.values()] + window_paths + invariants + [Path(__file__)]
    result = {"date": "2026-10-17", "scope": "CPU synthesis of existing development artifacts, no new predictions",
              "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(input_files))},
              "unique_new_full_runs": sum(counts.values()), "run_accounting": counts,
              "pilot_runs_separate": 6, "native_auxiliary_checkpoint_evaluations_separate": 9,
              "vihsd": vihsd, "vicorpreviews": native, "native_auxiliary": auxiliary, "gradient_probe": probe,
              "test_loaded": False, "new_inference_or_training": False,
              "human_review": "pending", "journal_candidate_finalized": False}
    target = DESTINATION / "facts.json"
    if target.exists() and read_json(target) != result:
        raise ValueError("Existing synthesis differs; use a new version rather than overwriting evidence")
    write_json(target, result)
    lines = ["# Verified Numeric Extract", "", "All classification scores below are development means/sample SDs.", "",
             "| Corpus | Configuration | Macro-F1 | OFFENSIVE F1 | HATE F1 |", "|---|---|---:|---:|---:|"]

    def row(corpus, name, metrics):
        macro = metrics["macro_f1"]
        return f'| {corpus} | {name} | {macro["mean"]:.4f} +/- {macro["sample_sd"]:.4f} | {metrics["offensive_f1"]["mean"]:.4f} | {metrics["hate_f1"]["mean"]:.4f} |'

    for name in ("pac", "m0", "mt", "ms", "mts", "target_attention", "tperm", "srand"):
        lines.append(row("ViHSD", name, vihsd[name]["metrics"]))
    for name in ("m0", "ms"):
        lines.append(row("ViCorpReviews", name, native[name]))
    lines.extend(["", "MS fixed-checkpoint gradients. Ratios include span coefficient 0.1.",
                  "| Seed / mode / panel | Mean ratio w1 | Mean ratio w10 | Main/span10 negative windows |",
                  "|---|---:|---:|---:|"])
    for name, entry in probe["by_seed_mode_panel"].items():
        if name.startswith("ms/"):
            lines.append(f'| {name} | {entry["ratio/main:span_w1"]["mean"]:.4f} | {entry["ratio/main:span_w10"]["mean"]:.4f} | {entry["cosine/main:span_w10"]["negative_fraction"]:.3f} |')
    (DESTINATION / "NUMERIC_EXTRACT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"unique_full_runs": result["unique_new_full_runs"], "diagnostic_windows": len(seen),
                      "input_hashes": len(result["input_sha256"]), "test_loaded": False,
                      "native_auxiliary": auxiliary, "ms_probe_pooled": {
                          k: v for k, v in probe["pooled_windows_descriptive_only"].items() if k.startswith("ms/")}},
                     ensure_ascii=True))


if __name__ == "__main__":
    main()
