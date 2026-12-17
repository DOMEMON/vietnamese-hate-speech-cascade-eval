"""Paired, in-sample ViCorp DEV diagnostic. Never run inference or open TEST."""
import argparse
import json
import statistics

import numpy as np

from src import full_data_benchmark as p16
from src import review_extension as ext
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    apply_controlled_online_cascade, extended_metrics, fit_temperature_nll, shannon_entropy, temp_scale,
)

LINEAR, PAC, LARGE = p16.ARMS


def transitions(gold, first, final, mask):
    before, after = first.argmax(1), final.argmax(1)
    changed = before != after
    if np.any(changed & ~mask):
        raise ValueError("Decision changed outside escalation mask")
    fixed = (before != gold) & (after == gold)
    harmed = (before == gold) & (after != gold)
    counts = lambda select: np.bincount(gold[select], minlength=3).tolist()
    calls = int(mask.sum())
    return {"calls": calls, "changed": int(changed.sum()), "fixed": int(fixed.sum()),
            "harmed": int(harmed.sum()), "wrong_to_wrong": int((changed & ~fixed & ~harmed).sum()),
            "fixed_by_gold": counts(fixed), "harmed_by_gold": counts(harmed),
            "net_correct_per_100_calls": 100*(int(fixed.sum())-int(harmed.sum()))/calls if calls else None}


def entropy_aurc(gold, p):
    errors = p.argmax(1) != gold
    ranked = errors[np.argsort(shannon_entropy(p), kind="stable")]
    return float((np.cumsum(ranked)/np.arange(1, len(gold)+1)).mean())


def compare(gold, probs):
    temperatures = {k: fit_temperature_nll(p, gold) for k,p in probs.items()}
    calibrated = {k: temp_scale(p, temperatures[k]) for k,p in probs.items()}
    models = dict(calibrated)
    counts, cutoffs = {}, {}
    for gate, budgets in ((LINEAR, (10,20,30)), (PAC, (20,))):
        ent = shannon_entropy(probs[gate])
        for budget in budgets:
            key = f"{gate}_{budget}"
            tau = float(np.quantile(ent, 1-budget/100))
            cutoffs[key] = tau
            mask = ent >= tau
            for method in (("replace","soft") if budget == 20 else ("soft",)):
                name = f"{key}_{method}"
                out, _ = apply_controlled_online_cascade(probs[gate], probs[LARGE], "entropy", tau,
                    method+"_allcal", temperatures[gate], temperatures[LARGE])
                counts[name] = transitions(gold, calibrated[gate], out, mask)
                models[name] = out
    models["full_fusion"] = 0.5*(calibrated[LINEAR]+calibrated[LARGE])
    scores = {k: dict(extended_metrics(gold,p), entropy_aurc=entropy_aurc(gold,p)) for k,p in models.items()}
    return dict(temperatures=temperatures, thresholds=cutoffs, scores=scores, changes=counts)


def read_predictions(path, expected_hash, cohort):
    if sha256(path) != expected_hash:
        raise ValueError(f"DEV predictions changed: {path}")
    rows = sorted((json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()),
                  key=lambda r: r["row_id"])
    if [(r["row_id"],r["group_id"],r["gold"]) for r in rows] != cohort:
        raise ValueError("Unpaired DEV")
    p = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
    if (p.shape != (len(rows),3) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(1), 1.0, rtol=0, atol=1e-6)
            or not np.array_equal(p.argmax(1), [r["prediction"] for r in rows])):
        raise ValueError("Invalid probabilities")
    return p


def run(complete):
    old, c = p16.master_config(), ext.master_config()
    lock_path = ROOT/c["output_dir"]/"suite_lock.json"
    lock = ext.verify_lock(c, inputs=False)
    seeds = ext.SEEDS if complete else old["seeds"]
    arms = ext.ARMS if complete else p16.ARMS
    if complete:
        state = read_json(ROOT/c["output_dir"]/"queue_state.json")
        if state["state"] != "complete" or state["completed_runs"] != len(ext.PLAN):
            raise ValueError("All eleven new fits must complete before five-seed analysis")
    bundle = ROOT/c["data_dir"]/"phobert/bundle.json"
    if sha256(bundle) != lock["input_sha256"][str(bundle)]:
        raise ValueError("Changed DEV cohort")
    cohort = sorted((r["row_id"], r["group_id"], r["main_label"])
                    for r in read_json(bundle)["splits"]["dev"]["rows"])
    if len(cohort) != 2120 or len({r[0] for r in cohort}) != 2120:
        raise ValueError("Cohort mismatch")
    gold = np.array([r[2] for r in cohort])
    prior = read_json(ROOT/"audits/calibration_controlled_cascade_v3_20261123/analysis.json")
    by_seed, inputs = {}, {}
    for s in seeds:
        arrays = {}
        for arm in arms:
            if (arm,s) in ext.PLAN:
                folder = ext.run_folder(c,arm,s)
                result = read_json(folder/"result.json")
                if (result["lock_sha256"] != sha256(lock_path) or result["test_loaded"]
                        or result["smoke_only"] or result["epochs_completed"] != 5
                        or (result["arm"],result["seed"]) != (arm,s)):
                    raise ValueError("Invalid new run")
                digest = result["dev_predictions_sha256"]
            else:
                folder = p16.run_folder(old,arm,s)
                digest = lock["prior_artifact_sha256"][str((folder/"dev_predictions.jsonl").relative_to(ROOT))]
            path = folder/"dev_predictions.jsonl"
            arrays[arm] = read_predictions(path, digest, cohort)
            inputs[str(path.relative_to(ROOT))] = digest
        res = compare(gold, arrays)
        if s in old["seeds"]:
            hist = prior["dev_thresholds_and_temperatures"][str(s)]
            for arm,name in ((LINEAR,"T_phobert"),(PAC,"T_pac"),(LARGE,"T_xlmr")):
                if round(res["temperatures"][arm],4) != hist[name]:
                    raise ValueError("P20 DEV temperature mismatch")
            for b in (10,20,30):
                if abs(res["thresholds"][f"{LINEAR}_{b}"]-hist[f"entropy_tau{b}"]) > 1e-10:
                    raise ValueError("P20 DEV cutoff mismatch")
        by_seed[s] = res
    summary = {}
    for name in by_seed[42]["scores"]:
        scores = [by_seed[s]["scores"][name] for s in seeds]
        summary[name] = {k: {"mean": statistics.mean(r[k] for r in scores),
                             "sd": statistics.stdev(r[k] for r in scores)} for k in scores[0]}
        if name in by_seed[42]["changes"]:
            changes = [by_seed[s]["changes"][name] for s in seeds]
            summary[name]["per_seed_average"] = {k: np.mean([r[k] for r in changes],axis=0).tolist()
                                                 for k in changes[0]}
        print(f'{name:34s} F1={summary[name]["macro_f1"]["mean"]:.5f} '
              f'ECE={summary[name]["ece_15_bins"]["mean"]:.5f}')
    dest = ROOT/f"audits/review_dev_{len(seeds)}seeds_20261214/analysis.json"
    document = {"scope":"DEV only; selection, temperatures, cutoffs and scoring on the same rows",
                "test_loaded":False, "rows":len(gold), "seeds":seeds, "label_order":["CLEAN","OFFENSIVE","HATE"],
                "source_sha256":sha256(ROOT/"tools/analyze_review_dev.py"), "lock_sha256":sha256(lock_path),
                "prediction_sha256":inputs, "summary":summary, "by_seed":by_seed}
    if dest.exists():
        if read_json(dest) != json.loads(json.dumps(document)):
            raise ValueError("Existing diagnostic differs; do not overwrite")
    else:
        write_json(dest,document)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--five-seeds", action="store_true")
    run(parser.parse_args().five_seeds)
