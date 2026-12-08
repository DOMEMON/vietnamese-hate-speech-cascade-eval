"""CPU-only closure of protocol17; no new training, inference or decoder search."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distillation import (MASTER, TEACHERS, cache_folder, combine_teacher_logits,
    master_config, parent_config, run_folder, validate_cache, verify_lock)
from src.full_data_benchmark import run_folder as parent_folder
from tools.analyze_aux_ablation import LABELS, SEEDS, metrics
from tools.analyze_full_data_benchmark import complementarity, learning_diagnostics, persistent_rescues
from tools.analyze_linear_span import input_groups
from tools.analyze_reference_calibration import compare, curve_summary
from tools.analyze_severity import aggregate_arm
from tools.analyze_vicorpreviews_native import cluster_bootstrap
from tools.audit_common import ROOT, read_json, write_csv, write_json
from tools.run_distillation import validate_student
from tools.run_full_data_benchmark import validate_run as validate_reference
from tools.synthesize_journal_20261029 import (Inputs, close, error_cohort,
    prediction_arrays, verify_score)

OUT = ROOT / "audits/distillation_analysis_20261109"
PARENT = "audits/full_data_benchmark_analysis_20261108"


def retention(gold, baseline, teacher, student):
    gold, baseline, teacher, student = map(np.asarray, (gold, baseline, teacher, student))
    if any(v.shape != gold.shape for v in (baseline, teacher, student)):
        raise ValueError("Teacher-retention rows must align")
    for p in (baseline, teacher, student):
        metrics(gold, p)
    b, t, s = baseline == gold, teacher == gold, student == gold
    useful, harmful = ~b & t, b & ~t
    def subset(mask):
        n = int(mask.sum())
        return {"rows": n, "student_correct": int((mask & s).sum()),
            "student_accuracy": float(s[mask].mean()) if n else None}
    regress = b & ~s
    return {"teacher_rescues_over_baseline": subset(useful),
        "teacher_regressions_vs_baseline": subset(harmful),
        "student_regressions_on_teacher_correct_rows": int((regress & t).sum()),
        "student_regressions_matching_teacher_wrong_label": int((regress & ~t & (student == teacher)).sum()),
        "student_only_rescues_both_baseline_and_teacher_wrong": int((~b & ~t & s).sum()),
        "student_teacher_agreement": float((student == teacher).mean()),
        "baseline_teacher_agreement": float((baseline == teacher).mean()),
        "gold_conditioned_diagnostic_not_a_router": True}


def probability_fidelity(teacher, model):
    a, b = np.asarray(teacher, dtype=float), np.asarray(model, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 3 or b.shape != a.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a < 0).any() or (b < 0).any()
            or not np.allclose(a.sum(1), 1, atol=1e-5, rtol=0)
            or not np.allclose(b.sum(1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Aligned three-class probabilities required")
    return {"mean_kl_teacher_to_model_T1": float((a * (np.log(np.clip(a, 1e-12, 1))
            - np.log(np.clip(b, 1e-12, 1)))).sum(1).mean()),
        "mean_l1_T1": float(np.abs(a-b).sum(1).mean()),
        "not_the_training_KD_loss": True, "log_probability_floor": 1e-12}


def train_signal(first, second):
    if first["rows"] != second["rows"]:
        raise ValueError("Native teacher train rows differ")
    gold = np.array([r["main_label"] for r in first["rows"]])
    a, b = first["logits"], second["logits"]
    if a.shape != (len(gold), 3) or b.shape != a.shape:
        raise ValueError("Train cache shape differs")
    q1 = combine_teacher_logits(a, b, 1.).exp().numpy()
    q2 = combine_teacher_logits(a, b, 2.).exp().numpy()
    pred = q1.argmax(1)
    disagree = a.argmax(1).numpy() != b.argmax(1).numpy()
    def summary(mask):
        return {"rows": int(mask.sum()), "teacher_argmax_label_agreement": float((pred[mask] == gold[mask]).mean()),
            "teacher_disagreement_rate": float(disagree[mask].mean()),
            "mean_confidence_T1": float(q1[mask].max(1).mean()),
            "mean_confidence_T2": float(q2[mask].max(1).mean()),
            "mean_entropy_T1": float(-(q1[mask] * np.log(np.clip(q1[mask], 1e-30, 1))).sum(1).mean()),
            "mean_entropy_T2": float(-(q2[mask] * np.log(np.clip(q2[mask], 1e-30, 1))).sum(1).mean()),
            "mean_target_T2_probability_of_native_gold": float(q2[mask][np.arange(mask.sum()), gold[mask]].mean())}
    return {"all": summary(np.ones(len(gold), dtype=bool)),
        "by_native_class": {name: summary(gold == i) for i, name in enumerate(LABELS)},
        "in_sample_teacher_targets": True, "not_fresh_validation": True,
        "student_train_predictions_available": False,
        "cannot_identify_gradient_conflict_or_relative_loss_magnitude": True}


def write_tables(tables):
    book = Workbook()
    book.remove(book.active)
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for row in rows for k in row))
        normalized = [{k: row.get(k) for k in fields} for row in rows]
        write_csv(OUT / f"{name}.csv", normalized, fields)
        sheet = book.create_sheet(name)
        sheet.append(fields)
        for row in normalized:
            sheet.append([json.dumps(v) if isinstance(v, (dict, list)) else v for v in row.values()])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="193C55")
            sheet.column_dimensions[cell.column_letter].width = min(36, max(14, len(str(cell.value))+2))
    path = OUT / "KD_Evidence_20261109.xlsx"
    book.save(path)
    reopened = load_workbook(path, read_only=True)
    for name, rows in tables.items():
        if reopened[name].max_row != len(rows)+1:
            raise ValueError("Evidence workbook row count differs")
    reopened.close()


def main():
    torch.set_num_threads(4)
    c, pc, inputs = master_config(), parent_config(), Inputs()
    lock = verify_lock(c)
    for path in (Path(__file__), ROOT / "tests/test_distillation_analysis.py", MASTER, ROOT / c["protocol"],
                 ROOT / "tools/analyze_full_data_benchmark.py", ROOT / "tools/analyze_reference_calibration.py",
                 ROOT / "tools/analyze_severity.py", ROOT / "tools/analyze_vicorpreviews_native.py",
                 ROOT / "tools/analyze_linear_span.py", ROOT / "tools/synthesize_journal_20261029.py"):
        inputs.track(path)
    out = ROOT / c["output_dir"]
    suite, state, ledger = [inputs.json(out / n) for n in ("suite_summary.json", "queue_state.json", "budget_ledger.json")]
    inputs.track(out / "suite_lock.json")
    proof = inputs.json(ROOT / c["smoke_output_dir"] / "verified_smoke.json")
    if (not suite["complete"] or suite["completed_runs"] != 3 or state["state"] != "complete"
            or ledger["active"] or ledger["charged_seconds"] > c["max_worker_seconds"]
            or not all(proof[k] for k in ("passed", "fresh_process_repeat_exact",
                "optimizer_boundary_resume_exact", "zero_kd_matches_protocol16_exact"))):
        raise ValueError("Completed bounded KD suite and technical gates required")
    parent = inputs.json(PARENT + "/analysis.json")
    bundles = {f: inputs.json(ROOT / c["data_dir"] / f / "bundle.json") for f in ("phobert", "xlmr")}
    rows = bundles["phobert"]["splits"]["dev"]["rows"]
    if bundles["xlmr"]["splits"]["dev"]["rows"] != rows:
        raise ValueError("Teacher/dev cohorts differ")
    reference = {r["row_id"]: (r["main_label"], r["group_id"]) for r in rows}
    if len(reference) != 2120:
        raise ValueError("Native dev support changed")
    predictions, probabilities, scores, runs = {}, {}, {}, {}
    seed_rows, curve_rows, retention_rows, signal_rows = [], [], [], []
    for arm in ("linear", "kd"):
        for seed in SEEDS:
            folder = run_folder(c, seed) if arm == "kd" else parent_folder(pc, "phobert_linear", seed)
            checked = validate_student(c, seed) if arm == "kd" else validate_reference(pc, "phobert_linear", seed)
            result, meta, history = [inputs.json(folder / n) for n in ("result.json", "metadata.json", "history.json")]
            inputs.track(folder / f'selected_epoch{result["best_epoch"]}.pt', result["selected_model_sha256"])
            path = inputs.track(folder / "dev_predictions.jsonl", result["dev_predictions_sha256"])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _, gold, pred, probs = prediction_arrays(records, reference)
            score = metrics(gold, pred)
            verify_score(score, result["primary_dev"])
            if arm == "kd" and checked != suite["by_seed"][str(seed)]:
                raise ValueError("KD summary differs from verified result")
            curve = dict(curve_summary(history, result), **learning_diagnostics(history))
            scores[arm, seed], predictions[arm, seed], probabilities[arm, seed] = score, pred, probs
            runs[arm, seed] = {"result": result, "metadata": meta, "curve": curve,
                              "calibration": checked["calibration"]}
            seed_rows.append(dict(arm=arm, seed=seed, macro_f1=score["macro_f1"], accuracy=score["accuracy"],
                clean_f1=score["f1"][0], off_f1=score["f1"][1], hate_f1=score["f1"][2],
                off_recall=score["recall"][1], hate_recall=score["recall"][2], clean_fpr=1-score["recall"][0],
                best_epoch=result["best_epoch"], resumes=result["resume_count"],
                trainer_hours=result["elapsed_seconds"]/3600, **checked["calibration"]))
            for h in history:
                curve_rows.append(dict(arm=arm, seed=seed, epoch=h["epoch"], macro_f1=h["primary_dev"]["macro_f1"],
                    off_f1=h["primary_dev"]["per_class"][1]["f1"], hate_f1=h["primary_dev"]["per_class"][2]["f1"],
                    training_loss=h["mean_training_loss"], drw_active=h["drw_active"]))
            print(f"Verified {arm}/{seed}", flush=True)
    summaries = {a: aggregate_arm(scores, runs, a) for a in ("linear", "kd")}
    close(summaries["kd"]["macro_f1"]["mean"], suite["mean_macro_f1"])
    close(summaries["kd"]["macro_f1"]["sample_sd"], suite["sample_sd"])
    contrasts = compare(gold, predictions, "kd", "linear", scores)
    close(contrasts["macro_delta"]["mean"], suite["paired_screen_vs_protocol16_linear"]["mean_delta"])
    if contrasts["screen_passed"] != suite["paired_screen_vs_protocol16_linear"]["passed"]:
        raise ValueError("Practical screen differs")

    # Re-read all60 frozen historical native prediction files, not their models.
    old_predictions = []
    benchmark_predictions = {}
    for relative, digest in parent["input_sha256"].items():
        if not relative.startswith("experiments\\") and not relative.startswith("experiments/"):
            continue
        if Path(relative).name != "dev_predictions.jsonl":
            continue
        path = inputs.track(relative, digest)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        _, g, p, prob = prediction_arrays(records, reference)
        if not np.array_equal(g, gold):
            raise ValueError("Historical native gold differs")
        old_predictions.append(p)
        if path.parent.parent.name == "full_data_benchmark_v1":
            benchmark_predictions[path.parent.name] = (p, prob)
    if len(old_predictions) != 60 or len(benchmark_predictions) != 9:
        raise ValueError("Expected60 historical native predictions and9 benchmark runs")
    old_errors, old_wrong = error_cohort(gold, old_predictions)
    if old_errors != parent["all60_common_errors"]:
        raise ValueError("Historical common-error cohort changed")
    combined, combined_wrong = error_cohort(gold, old_predictions + [predictions["kd", s] for s in SEEDS])
    rescued = persistent_rescues(gold, old_wrong, [predictions["kd", s] for s in SEEDS])
    teacher_scores, fidelity = {}, {}
    prior_probe = inputs.json(PARENT + "/uniform_ensemble_diagnostic/analysis.json")
    for seed in SEEDS:
        baseline = probabilities["linear", seed]
        teacher_prob = .5*(baseline + benchmark_predictions[f"xlmr_large_linear_seed{seed}"][1])
        teacher = teacher_prob.argmax(1)
        teacher_scores[str(seed)] = metrics(gold, teacher)
        close(teacher_scores[str(seed)]["macro_f1"], next(r["macro_f1"] for r in prior_probe["seeds"] if r["seed"] == seed))
        retained = retention(gold, predictions["linear", seed], teacher, predictions["kd", seed])
        retained["student_vs_baseline"] = complementarity(gold, predictions["linear", seed], predictions["kd", seed])
        fidelity[str(seed)] = {"retention": retained,
            "baseline": probability_fidelity(teacher_prob, baseline),
            "kd": probability_fidelity(teacher_prob, probabilities["kd", seed])}
        retention_rows.append(dict(seed=seed, **retained))
        caches = []
        for arm in TEACHERS:
            folder = cache_folder(c, arm, seed)
            receipt = inputs.json(folder / "receipt.json")
            inputs.track(folder / "train_logits.pt", receipt["sha256"])
            caches.append(validate_cache(c, arm, seed))
        signal = train_signal(*caches)
        signal_rows.append(dict(seed=seed, **signal))
    # Cluster both tokenizations exactly as in the preceding benchmark analysis.
    cluster_rows = [dict(r) for r in rows]
    for bundle in bundles.values():
        entry = bundle["splits"]["dev"]
        tensor_path = inputs.track(ROOT / entry["path"], entry["sha256"])
        values = torch.load(tensor_path, map_location="cpu", weights_only=True)
        groups = input_groups(cluster_rows, values["input_ids"].tolist(), values["attention_mask"].tolist())
        cluster_rows = [dict(r, group_id=g) for r, g in zip(cluster_rows, groups)]
    group_lookup = {r["row_id"]: r["group_id"] for r in cluster_rows}
    contrasts["conditional_dev_bootstrap"] = cluster_bootstrap(gold,
        [group_lookup[k] for k in sorted(reference)],
        {(a, s): predictions[b, s] for a, b in (("m0", "linear"), ("ms", "kd")) for s in SEEDS},
        5000, 8112026)
    contrasts["stable_rescues_all_three"] = int(((np.stack([predictions["linear", s] for s in SEEDS]) != gold).all(0)
        & (np.stack([predictions["kd", s] for s in SEEDS]) == gold).all(0)).sum())
    contrasts["stable_regressions_all_three"] = int(((np.stack([predictions["linear", s] for s in SEEDS]) == gold).all(0)
        & (np.stack([predictions["kd", s] for s in SEEDS]) != gold).all(0)).sum())
    verify_lock(c)
    inputs.verify_unchanged()
    arm_rows = [dict(arm=a, macro_f1=s["macro_f1"]["mean"], sample_sd=s["macro_f1"]["sample_sd"],
        accuracy=s["accuracy"]["mean"], clean_f1=s["classes"]["CLEAN"]["f1"]["mean"],
        off_f1=s["classes"]["OFFENSIVE"]["f1"]["mean"], hate_f1=s["classes"]["HATE"]["f1"]["mean"],
        off_recall=s["classes"]["OFFENSIVE"]["recall"]["mean"], hate_recall=s["classes"]["HATE"]["recall"]["mean"],
        clean_fpr=s["clean_fpr"]["mean"], mean_trainer_hours=s["mean_trainer_hours"], best_epochs=s["best_epochs"],
        **{k: v["mean"] for k, v in s["calibration"].items()}) for a, s in summaries.items()]
    payload = {"date": "2026-11-09", "summary": summaries, "kd_minus_linear": contrasts,
        "existing_posthoc_teacher_ensemble_scores": teacher_scores, "teacher_retention_and_dev_fidelity": fidelity,
        "train_teacher_signal": signal_rows, "prior60_common_errors": old_errors,
        "all63_common_errors": combined, "kd_rescues_of_old92": rescued,
        "historical_native_predictions_hash_verified": 60, "new_kd_runs_validated": 3,
        "paired_linear_runs_validated": 3, "recorded_journal_supervised_fits": 87,
        "native_fits": 63, "vihsd_fits_historical_only": 24, "mlm_jobs_separate": 3,
        "new_training": False, "new_model_inference": False, "test_scored": False, "native_labels_modified": False,
        "seed3407": {"resume_count": runs["kd", 3407]["result"]["resume_count"],
            "updates": runs["kd", 3407]["result"]["updates_completed"],
            "epochs": runs["kd", 3407]["result"]["epochs_completed"],
            "full_uninterrupted_counterfactual_tested": False, "CUDA_error_root_cause_established": False},
        "budget_worker_hours": ledger["charged_seconds"]/3600,
        "student_trainer_hours": sum(runs["kd", s]["result"]["elapsed_seconds"] for s in SEEDS)/3600,
        "completed_at_utc": state["updated_at"], "input_sha256": inputs.hashes,
        "locked_input_sha256": lock["input_sha256"],
        "decision": "Close this fixed KD recipe; no automatic search, test evaluation or journal-architecture claim",
        "limits": ["Reused DEV, DEV-selected teachers and student checkpoints; exploratory, not independent confirmation",
            "Training teacher targets are in-sample; no OOF student result or fresh internal holdout",
            "Conditional bootstrap fixes three training seeds and ignores adaptive/multiple selection",
            "T1 DEV fidelity is not the T2 training KL or a causal mechanism test",
            "No student TRAIN predictions or separate KD/CE/gradient logs; cannot diagnose loss dominance",
            "Original two-model ensemble stays POST-HOC; no new ensemble rule, threshold or temperature search",
            "Training time includes a GPU failure/recovery and varying throughput; no pure KD overhead/inference benchmark",
            "Repeated model errors are not proven wrong golds or a dataset performance ceiling"]}
    destination = OUT / "analysis.json"
    if destination.exists() and read_json(destination) != payload:
        raise ValueError("Analysis changed; use a new version instead of overwriting")
    write_json(destination, payload)
    cases = [dict(row_id=k, native_gold=LABELS[gold[i]], old60_wrong_all=bool(old_wrong[i]),
        all63_wrong_all=bool(combined_wrong[i]),
        **{f"{a}_{s}": LABELS[predictions[a, s][i]] for a in ("linear", "kd") for s in SEEDS})
        for i, k in enumerate(sorted(reference))]
    write_tables({"arms": arm_rows, "seeds": seed_rows, "curves": curve_rows,
        "teacher_retention": retention_rows, "train_teacher_signal": signal_rows, "private_dev_cases": cases})
    inputs.verify_unchanged()
    print(json.dumps({"arms": arm_rows, "paired_mean_delta": contrasts["macro_delta"]["mean"],
        "practical_screen_passed": contrasts["screen_passed"],
        "persistent_all63": combined, "rescues_old92": rescued,
        "worker_hours": payload["budget_worker_hours"], "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
