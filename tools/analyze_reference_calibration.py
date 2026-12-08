"""CPU-only G1 verification, error analysis and historical replay accounting."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reference_calibration import MASTER, master_config, run_folder, verify_lock
from tools.analyze_aux_ablation import LABELS, SEEDS, metrics, sign_flip_diagnostic, transitions
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.run_reference_calibration import validate_run
from tools.synthesize_journal_20261029 import (Inputs, SUITES, close, describe, error_cohort,
    prediction_arrays, verify_score)

OUT = ROOT / "audits/reference_calibration_analysis_20261104"
ARMS = ("a0", "a1", "a2")


def curve_summary(history, result):
    scores = [r["primary_dev"]["macro_f1"] for r in history]
    if (not scores or [r["epoch"] for r in history] != list(range(1, len(scores) + 1))
            or not all(np.isfinite(scores)) or result["epochs_completed"] != len(scores)):
        raise ValueError("Incomplete/nonfinite learning curve")
    best = int(np.argmax(scores)) + 1
    if result["best_epoch"] != best:
        raise ValueError("Earliest-best selection mismatch")
    close(scores[best - 1], result["primary_dev"]["macro_f1"])
    after_five = max(scores[5:]) if len(scores) > 5 else None
    return {"scores": scores, "best_epoch": best, "actual_epochs": len(scores),
            "best_after_epoch5": best > 5,
            "best_after5_minus_best_first5": None if after_five is None else after_five - max(scores[:5]),
            "last_minus_best": scores[-1] - max(scores),
            "first_training_loss": history[0]["mean_training_loss"],
            "last_training_loss": history[-1]["mean_training_loss"]}


def compare(gold, predictions, candidate, control, scores):
    deltas = [scores[candidate, s]["macro_f1"] - scores[control, s]["macro_f1"] for s in SEEDS]
    recall = [[scores[candidate, s]["recall"][i] - scores[control, s]["recall"][i] for s in SEEDS] for i in range(3)]
    checks = {"macro_gain_ge_005": statistics.mean(deltas) >= .005,
              "wins_ge_two_of_three": sum(d > 0 for d in deltas) >= 2,
              "off_recall_drop_le_01": statistics.mean(recall[1]) >= -.01,
              "hate_recall_drop_le_01": statistics.mean(recall[2]) >= -.01,
              "clean_fpr_increase_le_005": -statistics.mean(recall[0]) <= .005}
    return {"macro_delta": describe(deltas), "by_seed": dict(zip(map(str, SEEDS), deltas)),
            "wins": sum(d > 0 for d in deltas), "screen": checks, "screen_passed": all(checks.values()),
            "off_recall_delta": statistics.mean(recall[1]), "hate_recall_delta": statistics.mean(recall[2]),
            "clean_fpr_delta": -statistics.mean(recall[0]),
            "leave_one_seed_out_mean_delta": {str(s): statistics.mean(d for i, d in enumerate(deltas) if SEEDS[i] != s) for s in SEEDS},
            "sign_flip_descriptive_only": sign_flip_diagnostic(deltas),
            "transitions": {str(s): transitions(gold, predictions[control, s], predictions[candidate, s]) for s in SEEDS}}


def replay_summary(old_result, new_result, old_history, new_history, old_meta, new_meta):
    first = next((i for i, (a, b) in enumerate(zip(old_history, new_history), 1)
                  if a["primary_dev"] != b["primary_dev"] or a["mean_training_loss"] != b["mean_training_loss"]), None)
    return {"old_macro_f1": old_result["primary_dev"]["macro_f1"],
            "new_macro_f1": new_result["primary_dev"]["macro_f1"],
            "delta": new_result["primary_dev"]["macro_f1"] - old_result["primary_dev"]["macro_f1"],
            "same_initial_model": old_meta["initial_model_state_sha256"] == new_meta["initial_model_sha256"],
            "same_environment_versions": old_meta["environment"] == new_meta["environment"],
            "same_exported_predictions": old_result["dev_predictions_sha256"] == new_result["dev_predictions_sha256"],
            "first_divergent_epoch": first,
            "cause_established": first is None,
            "interpretation": "Exact exported-prediction replay" if first is None else
                "Same recorded initialization/versions, non-bitwise historical trajectory; cause not established"}


def workbook(tables):
    book = Workbook()
    book.remove(book.active)
    for name, rows in tables.items():
        sheet = book.create_sheet(name)
        if not rows:
            continue
        sheet.append(list(rows[0]))
        for row in rows:
            sheet.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in row.values()])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="193C55")
            cell.font = Font(color="FFFFFF", bold=True)
            sheet.column_dimensions[cell.column_letter].width = min(38, max(14, len(str(cell.value)) + 2))
    book.save(OUT / "G1_Evidence_20261104.xlsx")


def main():
    c = master_config()
    lock = verify_lock(c)
    inputs = Inputs()
    for path in (Path(__file__), ROOT / "tests/test_reference_calibration_analysis.py", MASTER):
        inputs.track(path)
    directory = ROOT / c["output_dir"]
    suite = inputs.json(directory / "suite_summary.json")
    state = inputs.json(directory / "queue_state.json")
    ledger = inputs.json(directory / "budget_ledger.json")
    inputs.track(directory / "suite_lock.json")
    if (not suite["complete"] or suite["completed_runs"] != 9 or suite["smoke_only"]
            or suite["test_loaded"] or state["state"] != "complete" or ledger["active"]):
        raise ValueError("Completed nine-run development queue required")
    proof = inputs.json(ROOT / c["smoke_output_dir"] / "verified_smoke.json")
    if not proof["passed"] or not proof["exact_resume_checked"]:
        raise ValueError("Recovery proof missing")
    # Verify locked external cache resources without exporting their contents.
    for path, digest in lock["input_sha256"].items():
        close_digest = sha256(Path(path))
        if close_digest != digest:
            raise ValueError(f"Source/clone changed: {path}")
    bundle = inputs.json(ROOT / c["data_dir"] / "bundle.json")
    ref = {r["row_id"]: (r["main_label"], r["group_id"]) for r in bundle["splits"]["dev"]["rows"]}
    scores, predictions, runs, probabilities = {}, {}, {}, {}
    seed_rows, epoch_rows, arm_rows = [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            folder = run_folder(c, arm, seed)
            validated = validate_run(c, arm, seed)
            result = inputs.json(folder / "result.json")
            meta = inputs.json(folder / "metadata.json")
            history = inputs.json(folder / "history.json")
            inputs.track(folder / f'selected_epoch{result["best_epoch"]}.pt', result["selected_model_sha256"])
            path = inputs.track(folder / "dev_predictions.jsonl", result["dev_predictions_sha256"])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _, gold, pred, probs = prediction_arrays(records, ref)
            score = metrics(gold, pred)
            verify_score(score, result["primary_dev"])
            curve = curve_summary(history, result)
            saved = suite["summary"][arm]["by_seed"][str(seed)]
            if saved != validated:
                raise ValueError("Suite run differs from validated artifacts")
            runs[arm, seed] = dict(result=result, metadata=meta, curve=curve, history=history, calibration=validated["calibration"])
            scores[arm, seed], predictions[arm, seed], probabilities[arm, seed] = score, pred, probs
            seed_rows.append(dict(arm=arm, seed=seed, macro_f1=score["macro_f1"], accuracy=score["accuracy"],
                clean_f1=score["f1"][0], off_f1=score["f1"][1], hate_f1=score["f1"][2],
                off_recall=score["recall"][1], hate_recall=score["recall"][2], clean_fpr=1-score["recall"][0],
                best_epoch=result["best_epoch"], actual_epochs=result["epochs_completed"],
                trainer_hours=result["elapsed_seconds"]/3600, resumes=result["resume_count"], **validated["calibration"]))
            for h in history:
                epoch_rows.append(dict(arm=arm, seed=seed, epoch=h["epoch"], macro_f1=h["primary_dev"]["macro_f1"],
                    training_loss=h["mean_training_loss"], off_f1=h["primary_dev"]["per_class"][1]["f1"],
                    hate_recall=h["primary_dev"]["per_class"][2]["recall"], drw_active=h["drw_active"],
                    encoder_lr=h["learning_rates_after_epoch"][0], head_lr=h["learning_rates_after_epoch"][1]))
            print(f"Verified {arm}/{seed}", flush=True)
    summaries = {}
    for arm in ARMS:
        values = [scores[arm, s] for s in SEEDS]
        summary = {"macro_f1": describe(v["macro_f1"] for v in values),
            "accuracy": describe(v["accuracy"] for v in values),
            "classes": {name: {k: describe(v[k][i] for v in values) for k in ("f1", "precision", "recall")}
                        for i, name in enumerate(LABELS)},
            "clean_fpr": describe(1-v["recall"][0] for v in values),
            "mean_confusion_matrix": np.mean([v["confusion_matrix"] for v in values], axis=0).tolist(),
            "mean_trainer_hours": statistics.mean(runs[arm, s]["result"]["elapsed_seconds"] for s in SEEDS)/3600,
            "best_epochs": [runs[arm, s]["result"]["best_epoch"] for s in SEEDS],
            "actual_epochs": [runs[arm, s]["result"]["epochs_completed"] for s in SEEDS],
            "curves": {str(s): runs[arm, s]["curve"] for s in SEEDS},
            "calibration": {k: describe(runs[arm, s]["calibration"][k] for s in SEEDS)
                            for k in runs[arm, 42]["calibration"]}}
        close(summary["macro_f1"]["mean"], suite["summary"][arm]["mean_macro_f1"])
        close(summary["macro_f1"]["sample_sd"], suite["summary"][arm]["sample_sd"])
        summaries[arm] = summary
        arm_rows.append(dict(arm=arm, macro_f1=summary["macro_f1"]["mean"], sample_sd=summary["macro_f1"]["sample_sd"],
            clean_f1=summary["classes"]["CLEAN"]["f1"]["mean"], off_f1=summary["classes"]["OFFENSIVE"]["f1"]["mean"],
            hate_f1=summary["classes"]["HATE"]["f1"]["mean"], off_recall=summary["classes"]["OFFENSIVE"]["recall"]["mean"],
            hate_recall=summary["classes"]["HATE"]["recall"]["mean"], clean_fpr=summary["clean_fpr"]["mean"],
            mean_trainer_hours=summary["mean_trainer_hours"], best_epochs=summary["best_epochs"], actual_epochs=summary["actual_epochs"],
            **{k: v["mean"] for k, v in summary["calibration"].items()}))
    contrasts = {f"{a}_minus_{b}": compare(gold, predictions, a, b, scores)
                 for a, b in (("a1", "a0"), ("a2", "a1"), ("a2", "a0"))}
    for key, value in contrasts.items():
        close(value["macro_delta"]["mean"], suite["paired_contrasts"][key]["mean_delta"])
        if value["screen_passed"] != suite["paired_contrasts"][key]["screen_passed"]:
            raise ValueError("Preregistered screen does not reproduce")

    old_analysis = inputs.json("audits/journal_synthesis_20261029/analysis.json")
    old_hashes = {str((ROOT / p).resolve()): h for p, h in old_analysis["input_sha256"].items()}
    old_pred, old_baselines = [], {}
    for suite_name, (corpus, arms) in SUITES.items():
        if corpus != "ViCorpReviews":
            continue
        for arm, pattern in arms:
            for seed in SEEDS:
                folder = ROOT / "experiments" / suite_name / pattern.format(seed=seed)
                path = inputs.track(folder / "dev_predictions.jsonl", old_hashes[str((folder / "dev_predictions.jsonl").resolve())])
                records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                _, old_gold, pred, _ = prediction_arrays(records, ref)
                if not np.array_equal(old_gold, gold):
                    raise ValueError("Historical gold changed")
                old_pred.append(pred)
                if suite_name == "native_baselines_v1" and arm == "phobert_linear":
                    result = inputs.json(folder / "result.json")
                    history = inputs.json(folder / "history.json")
                    meta = inputs.json(folder / "metadata.json")
                    verify_score(metrics(gold, pred), result["primary_dev"])
                    new = runs["a0", seed]
                    old_baselines[str(seed)] = replay_summary(result, new["result"], history, new["history"], meta, new["metadata"])
    if len(old_pred) != 36:
        raise ValueError("Expected 36 historical native runs")
    historical, old_wrong = error_cohort(gold, old_pred)
    if historical != old_analysis["persistent_all36"]:
        raise ValueError("Historical persistent cohort changed")
    new_pred = [predictions[a, s] for a in ARMS for s in SEEDS]
    new_errors, new_wrong = error_cohort(gold, new_pred)
    combined, combined_wrong = error_cohort(gold, old_pred + new_pred)
    per_arm_errors = {a: error_cohort(gold, [predictions[a, s] for s in SEEDS])[0] for a in ARMS}
    rescue_old = {f"{a}/{s}": int((old_wrong & (predictions[a, s] == gold)).sum()) for a in ARMS for s in SEEDS}
    cases = []
    for i, ident in enumerate(sorted(ref)):
        cases.append(dict(row_id=ident, group_id=ref[ident][1], gold=LABELS[gold[i]],
            historical36_wrong_all=bool(old_wrong[i]), new9_wrong_all=bool(new_wrong[i]), all45_wrong_all=bool(combined_wrong[i]),
            new9_wrong_count=sum(int(p[i] != gold[i]) for p in new_pred),
            **{f"{a}_{s}": LABELS[predictions[a, s][i]] for a in ARMS for s in SEEDS}))
    verify_lock(c)
    inputs.verify_unchanged()
    payload = {"date": "2026-11-04", "test_loaded": False, "new_training": False, "native_labels_modified": False,
        "scope": "CPU saved DEV artifacts; selected model files hash-checked, never loaded for inference",
        "verified_new_runs": 9, "native_history_runs": 36, "total_supervised_runs_to_date": 69,
        "seeds": list(SEEDS), "dev_support": np.bincount(gold, minlength=3).tolist(),
        "summary": summaries, "contrasts": contrasts, "historical_baseline_replay": old_baselines,
        "persistent_old36": historical, "persistent_new9": new_errors, "persistent_all45_native": combined,
        "persistent_by_new_arm": per_arm_errors, "old121_rescued_per_new_run": rescue_old,
        "old121_ever_correct_new9": int((old_wrong & ~new_wrong).sum()),
        "worker_budget_charged_hours": ledger["charged_seconds"]/3600,
        "selected_trainer_hours_sum": sum(v["result"]["elapsed_seconds"] for v in runs.values())/3600,
        "completed_at_utc": state["updated_at"], "input_sha256": inputs.hashes,
        "locked_external_and_cloned_input_sha256": lock["input_sha256"],
        "limitations": ["Reused DEV-selected checkpoints; no final-test inference or independent confirmation",
            "Three paired seeds, not nine independent trials per contrast",
            "Historical A0 replay drift at two seeds has no established cause",
            "Persistent panel is descriptive, not verified gold-label error or dataset ceiling"]}
    output = OUT / "analysis.json"
    if output.exists() and read_json(output) != payload:
        raise ValueError("Existing analysis differs; use a new dated/versioned audit")
    write_json(output, payload)
    contrast_rows = [dict(contrast=k, mean_delta=v["macro_delta"]["mean"], sample_sd=v["macro_delta"]["sample_sd"],
                          wins=v["wins"], off_recall_delta=v["off_recall_delta"], hate_recall_delta=v["hate_recall_delta"],
                          clean_fpr_delta=v["clean_fpr_delta"], screen_passed=v["screen_passed"], **v["by_seed"])
                     for k, v in contrasts.items()]
    replay_rows = [dict(seed=s, **v) for s, v in old_baselines.items()]
    tables = {"arms": arm_rows, "seeds": seed_rows, "learning_curves": epoch_rows,
              "paired_contrasts": contrast_rows, "replay": replay_rows, "dev_cases_no_raw_text": cases}
    for name, rows in tables.items():
        write_csv(OUT / f"{name}.csv", rows, list(rows[0]))
    workbook(tables)
    inputs.verify_unchanged()
    print(json.dumps({"verified_runs": 9, "historical_runs": 36, "sources_unchanged": True,
                      "all45_persistent": combined, "audit": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
