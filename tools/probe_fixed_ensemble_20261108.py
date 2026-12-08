"""One post-hoc equal-probability diagnostic; no fitting, sweep or inference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.analyze_aux_ablation import SEEDS, metrics
from tools.analyze_reference_calibration import compare
from tools.audit_common import ROOT, read_json, write_csv, write_json
from tools.synthesize_journal_20261029 import Inputs, describe, prediction_arrays

OUT = ROOT/"audits/full_data_benchmark_analysis_20261108/uniform_ensemble_diagnostic"
PAIR = ("phobert_linear", "xlmr_large_linear")


def uniform_probabilities(first, second):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not a.shape[0]
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a < 0).any() or (b < 0).any()
            or not np.allclose(a.sum(1), 1, atol=1e-5, rtol=0)
            or not np.allclose(b.sum(1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Aligned three-class probability matrices required")
    return .5*a + .5*b


def main():
    inputs = Inputs()
    inputs.track(Path(__file__))
    inputs.track("tests/test_fixed_ensemble_probe.py")
    parent = inputs.json("audits/full_data_benchmark_analysis_20261108/analysis.json")
    if parent["verified_new_runs"] != 9 or parent["test_loaded"]:
        raise ValueError("Verified development-only parent analysis required")
    expected = {str((ROOT/p).resolve()):h for p,h in parent["input_sha256"].items()}
    reference = None
    scores, predictions, probabilities = {}, {}, {}
    rows = []
    for seed in SEEDS:
        pair_probs = []
        for arm in PAIR:
            path = ROOT/f"experiments/full_data_benchmark_v1/{arm}_seed{seed}/dev_predictions.jsonl"
            inputs.track(path, expected[str(path.resolve())])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            reference, gold, pred, p = prediction_arrays(records, reference)
            scores[arm,seed], predictions[arm,seed] = metrics(gold,pred), pred
            pair_probs.append(p)
        combined = uniform_probabilities(*pair_probs)
        name = "uniform_two_backbone"
        pred = combined.argmax(1)
        scores[name,seed], predictions[name,seed] = metrics(gold,pred), pred
        rows.append(dict(seed=seed, macro_f1=scores[name,seed]["macro_f1"], accuracy=scores[name,seed]["accuracy"],
            off_f1=scores[name,seed]["f1"][1], hate_f1=scores[name,seed]["f1"][2],
            off_recall=scores[name,seed]["recall"][1], hate_recall=scores[name,seed]["recall"][2],
            clean_fpr=1-scores[name,seed]["recall"][0]))
    contrast = compare(gold,predictions,name,PAIR[0],scores)
    inputs.verify_unchanged()
    payload = {"date":"2026-11-08", "rule":"0.5 * PhoBERT-linear probabilities + 0.5 * XLM-R-large probabilities; argmax",
        "pair":list(PAIR), "macro_f1":describe(r["macro_f1"] for r in rows), "seeds":rows,
        "versus_phobert_linear":contrast, "test_loaded":False, "new_training":False,
        "new_model_inference":False, "weights_tuned":False, "temperature_tuned":False,
        "threshold_tuned":False, "ensemble_pairs_examined":1,
        "chosen_after_inspecting_individual_dev_results":True, "independent_confirmation":False,
        "limitations":["Post-hoc DEV diagnostic only, after adaptive reuse and checkpoint selection",
            "No trained selector, oracle selection, temperature or weight search",
            "Standard two-model ensemble, not a novel architecture or an economical single model",
            "A positive diagnostic cannot bypass protocol16 closure or open test/another training queue"],
        "input_sha256":inputs.hashes}
    destination = OUT/"analysis.json"
    if destination.exists() and read_json(destination) != payload:
        raise ValueError("Changed diagnostic: use a new version")
    write_json(destination,payload)
    write_csv(OUT/"seeds.csv",rows,list(rows[0]))
    inputs.verify_unchanged()
    print(json.dumps({k:v for k,v in payload.items() if k not in ("input_sha256",)},indent=2))


if __name__ == "__main__":
    main()
