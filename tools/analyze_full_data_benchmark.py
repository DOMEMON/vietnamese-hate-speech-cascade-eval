"""CPU-only, versioned closure of the full-data benchmark and research history."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.full_data_benchmark import ARMS, MASTER, master_config, run_folder, verify_lock
from tools.analyze_aux_ablation import LABELS, SEEDS, metrics
from tools.analyze_linear_span import input_groups
from tools.analyze_reference_calibration import compare, curve_summary
from tools.analyze_severity import aggregate_arm
from tools.analyze_vicorpreviews_native import cluster_bootstrap
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.run_full_data_benchmark import validate_run
from tools.synthesize_journal_20261029 import (Inputs, SUITES, close, describe,
    error_cohort, prediction_arrays, verify_score)

OUT = ROOT / "audits/full_data_benchmark_analysis_20261108"


def complementarity(gold, control, candidate):
    gold, control, candidate = map(np.asarray, (gold, control, candidate))
    metrics(gold, control)
    metrics(gold, candidate)
    a, b = control == gold, candidate == gold
    rows = {"both_correct": int((a & b).sum()), "rescued": int((~a & b).sum()),
            "regressed": int((a & ~b).sum()), "both_wrong": int((~a & ~b).sum())}
    return {**rows, "disagree": int((control != candidate).sum()),
            "net_correct": rows["rescued"] - rows["regressed"],
            "gold_oracle_accuracy": float((a | b).mean()),
            "oracle_is_not_a_real_system": True,
            "by_class": {name: {k: int(v.sum()) for k, v in {
                "rescued": (~a & b & (gold == i)), "regressed": (a & ~b & (gold == i))}.items()}
                for i, name in enumerate(LABELS)}}


def persistent_rescues(gold, mask, predictions):
    matrix = np.stack(predictions)
    if matrix.shape[1:] != np.shape(gold) or np.shape(mask) != np.shape(gold):
        raise ValueError("Persistent cohort must align with predictions")
    any_correct = (matrix == gold).any(0) & mask
    all_correct = (matrix == gold).all(0) & mask
    return {"ever_correct": int(any_correct.sum()), "correct_all_three": int(all_correct.sum()),
            "by_class_ever_correct": {name: int((any_correct & (gold == i)).sum()) for i, name in enumerate(LABELS)}}


def learning_diagnostics(history):
    scores = np.array([h["primary_dev"]["macro_f1"] for h in history])
    if len(scores) != 5 or not np.isfinite(scores).all():
        raise ValueError("Five finite epoch metrics required")
    return {"epoch4_minus_epoch3": float(scores[3]-scores[2]),
            "epoch5_minus_epoch4": float(scores[4]-scores[3]),
            "best_drw_minus_best_pre_drw": float(max(scores[3:])-max(scores[:3])),
            "epoch5_selected": int(np.argmax(scores)) == 4,
            "drw_is_not_isolated": True,
            "note": "Post-hoc: epochs also change LR and exposure; no causal DRW/undertraining conclusion"}


def cohort_metrics(gold, predictions, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != gold.shape:
        raise ValueError("Unaligned cohort mask")
    support = np.bincount(gold[mask], minlength=3)
    data = {"rows": int(mask.sum()), "support": support.tolist(), "arms": {}}
    if not mask.any():
        return data
    for arm in ARMS:
        scores = [metrics(gold[mask], predictions[arm, s][mask]) for s in SEEDS]
        data["arms"][arm] = {"accuracy": describe(v["accuracy"] for v in scores),
            "macro_f1": describe(v["macro_f1"] for v in scores) if (support > 0).all() else None,
            "recall": {name: describe(v["recall"][i] for v in scores) if support[i] else None
                       for i, name in enumerate(LABELS)}}
    return data


def workbook(tables):
    book = Workbook()
    book.remove(book.active)
    for name, rows in tables.items():
        sheet = book.create_sheet(name)
        sheet.append(list(rows[0]))
        for row in rows:
            sheet.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in row.values()])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="193C55")
            sheet.column_dimensions[cell.column_letter].width = min(38, max(14, len(str(cell.value))+2))
    path = OUT / "Full_Data_Evidence_20261108.xlsx"
    book.save(path)
    reopened = load_workbook(path, read_only=True)
    for name, rows in tables.items():
        if reopened[name].max_row != len(rows)+1:
            raise ValueError("Workbook row count changed")
    reopened.close()


def figures(payload):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["PhoBERT-linear", "PAC", "XLM-R-large"]
    colors = ["#33778B", "#90744A", "#A34D71"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for i, arm in enumerate(ARMS):
        s = payload["summary"][arm]
        axes[0].errorbar(i, s["macro_f1"]["mean"], yerr=s["macro_f1"]["sample_sd"], fmt="o", color=colors[i], capsize=6)
        axes[0].scatter([i]*3, list(s["by_seed"].values()), color=colors[i], marker="x")
        axes[1].plot(LABELS, [s["classes"][c]["f1"]["mean"] for c in LABELS], "o-", label=names[i], color=colors[i])
        axes[2].bar(i, s["mean_trainer_hours"], color=colors[i])
    axes[0].set_xticks(range(3), names, rotation=15)
    axes[0].set_title("Native DEV: mean / sample SD / seeds")
    axes[0].set_ylabel("Macro-F1")
    axes[1].set_title("Per-class F1 (mean, three seeds)")
    axes[1].legend(fontsize=8)
    axes[2].set_xticks(range(3), names, rotation=15)
    axes[2].set_title("Recorded trainer hours per run")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Fixed-recipe benchmark, not test results or independent confirmation")
    fig.tight_layout()
    fig.savefig(OUT / "benchmark_overview.png", dpi=160)
    plt.close(fig)


def main():
    c = master_config()
    lock = verify_lock(c)
    inputs = Inputs()
    for p in (Path(__file__), ROOT/"tests/test_full_data_benchmark_analysis.py", MASTER):
        inputs.track(p)
    directory = ROOT/c["output_dir"]
    suite, state, ledger = [inputs.json(directory/name) for name in ("suite_summary.json", "queue_state.json", "budget_ledger.json")]
    inputs.track(directory/"suite_lock.json")
    proof = inputs.json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
    if (not suite["complete"] or suite["completed_runs"] != 9 or suite["smoke_only"] or suite["test_loaded"]
            or state["state"] != "complete" or ledger["active"] or not proof["passed"]
            or not proof["fresh_process_repeat_exact_all_arms"] or not proof["interrupted_resume_exact_all_arms"]):
        raise ValueError("Complete nine-run suite and all technical gates required")
    bundles = {f: inputs.json(ROOT/c["data_dir"]/f/"bundle.json") for f in ("phobert", "xlmr")}
    rows = bundles["phobert"]["splits"]["dev"]["rows"]
    if bundles["xlmr"]["splits"]["dev"]["rows"] != rows:
        raise ValueError("Backbones differ in dev cohort")
    reference = {r["row_id"]: (r["main_label"], r["group_id"]) for r in rows}
    if len(reference) != 2120:
        raise ValueError("Unexpected native dev support")
    ordered_ids = sorted(reference)
    runs, scores, predictions, probabilities = {}, {}, {}, {}
    seed_rows, epoch_rows, arm_rows = [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            folder = run_folder(c, arm, seed)
            validated = validate_run(c, arm, seed)
            result, meta, history = [inputs.json(folder/name) for name in ("result.json", "metadata.json", "history.json")]
            inputs.track(folder/f'selected_epoch{result["best_epoch"]}.pt', result["selected_model_sha256"])
            path = inputs.track(folder/"dev_predictions.jsonl", result["dev_predictions_sha256"])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _, gold, pred, probs = prediction_arrays(records, reference)
            score = metrics(gold, pred)
            verify_score(score, result["primary_dev"])
            if validated != suite["summary"][arm]["by_seed"][str(seed)]:
                raise ValueError("Saved summary differs from verified run")
            curve = dict(curve_summary(history, result), **learning_diagnostics(history))
            runs[arm, seed] = {"result": result, "metadata": meta, "curve": curve, "calibration": validated["calibration"]}
            scores[arm, seed], predictions[arm, seed], probabilities[arm, seed] = score, pred, probs
            seed_rows.append(dict(arm=arm, seed=seed, macro_f1=score["macro_f1"], accuracy=score["accuracy"],
                clean_f1=score["f1"][0], off_f1=score["f1"][1], hate_f1=score["f1"][2],
                off_recall=score["recall"][1], hate_recall=score["recall"][2], clean_fpr=1-score["recall"][0],
                best_epoch=result["best_epoch"], trainer_hours=result["elapsed_seconds"]/3600,
                peak_allocated_gib=result["peak_cuda_allocated_gib"], parameters=meta["parameters"],
                resume_count=result["resume_count"], **validated["calibration"]))
            for h in history:
                epoch_rows.append(dict(arm=arm, seed=seed, epoch=h["epoch"], macro_f1=h["primary_dev"]["macro_f1"],
                    off_f1=h["primary_dev"]["per_class"][1]["f1"], hate_f1=h["primary_dev"]["per_class"][2]["f1"],
                    clean_fpr=1-h["primary_dev"]["per_class"][0]["recall"],
                    drw_active=h["drw_active"], elapsed_hours=h["elapsed_seconds"]/3600))
            print(f"Verified {arm}/{seed}", flush=True)
    summaries = {a: aggregate_arm(scores, runs, a) for a in ARMS}
    for arm, s in summaries.items():
        close(s["macro_f1"]["mean"], suite["summary"][arm]["mean_macro_f1"])
        close(s["macro_f1"]["sample_sd"], suite["summary"][arm]["sample_sd"])
        s["parameters"] = runs[arm, 42]["metadata"]["parameters"]
        s["mean_peak_allocated_gib"] = statistics.mean(runs[arm, t]["result"]["peak_cuda_allocated_gib"] for t in SEEDS)
        s["trainer_time_ratio_vs_linear"] = s["mean_trainer_hours"]/summaries[ARMS[0]]["mean_trainer_hours"]
        arm_rows.append(dict(arm=arm, macro_f1=s["macro_f1"]["mean"], sample_sd=s["macro_f1"]["sample_sd"],
            clean_f1=s["classes"]["CLEAN"]["f1"]["mean"], off_f1=s["classes"]["OFFENSIVE"]["f1"]["mean"],
            hate_f1=s["classes"]["HATE"]["f1"]["mean"], off_recall=s["classes"]["OFFENSIVE"]["recall"]["mean"],
            hate_recall=s["classes"]["HATE"]["recall"]["mean"], clean_fpr=s["clean_fpr"]["mean"],
            trainer_hours=s["mean_trainer_hours"], time_ratio=s["trainer_time_ratio_vs_linear"],
            peak_gib=s["mean_peak_allocated_gib"], parameters=s["parameters"], best_epochs=s["best_epochs"],
            **{k:v["mean"] for k,v in s["calibration"].items()}))
    # Preserve connected near/equal-input components for both tokenizers.
    cluster_rows = [dict(r) for r in rows]
    lengths = {}
    for family, bundle in bundles.items():
        entry = bundle["splits"]["dev"]
        path = inputs.track(ROOT/entry["path"], entry["sha256"])
        values = torch.load(path, map_location="cpu", weights_only=True)
        groups = input_groups(cluster_rows, values["input_ids"].tolist(), values["attention_mask"].tolist())
        cluster_rows = [dict(r, group_id=g) for r, g in zip(cluster_rows, groups)]
        lengths[family] = dict(zip([r["row_id"] for r in rows], values["attention_mask"].sum(1).tolist()))
    group_lookup = {r["row_id"]: r["group_id"] for r in cluster_rows}
    groups = [group_lookup[k] for k in ordered_ids]
    contrasts = {}
    contrast_rows = []
    for arm in ARMS[1:]:
        report = compare(gold, predictions, arm, ARMS[0], scores)
        saved = suite["contrasts_vs_phobert_linear"][arm]
        close(report["macro_delta"]["mean"], saved["mean_delta"])
        if report["screen_passed"] != saved["passed"]:
            raise ValueError("Declared practical screen differs")
        adapted = {(a,s): predictions[b,s] for a,b in (("m0",ARMS[0]),("ms",arm)) for s in SEEDS}
        report["conditional_dev_bootstrap"] = cluster_bootstrap(gold, groups, adapted, 5000, 8112026)
        report["complementarity"] = {str(s): complementarity(gold, predictions[ARMS[0],s], predictions[arm,s]) for s in SEEDS}
        report["stable_rescues_all_three"] = int(((np.stack([predictions[ARMS[0],s] for s in SEEDS]) != gold).all(0)
            & (np.stack([predictions[arm,s] for s in SEEDS]) == gold).all(0)).sum())
        report["stable_regressions_all_three"] = int(((np.stack([predictions[ARMS[0],s] for s in SEEDS]) == gold).all(0)
            & (np.stack([predictions[arm,s] for s in SEEDS]) != gold).all(0)).sum())
        contrasts[arm] = report
        contrast_rows.append(dict(candidate=arm, mean_delta=report["macro_delta"]["mean"], wins=report["wins"],
            off_recall_delta=report["off_recall_delta"], hate_recall_delta=report["hate_recall_delta"],
            clean_fpr_delta=report["clean_fpr_delta"], passed=report["screen_passed"],
            conditional_95_interval=report["conditional_dev_bootstrap"]["mean_over_fixed_seeds"]["macro_f1"],
            by_seed=report["by_seed"]))
    prior = inputs.json("audits/severity_analysis_20261105/analysis.json")
    older = inputs.json("audits/journal_synthesis_20261029/analysis.json")
    historical_paths = []
    for suite_name, (corpus, arms) in SUITES.items():
        if corpus == "ViCorpReviews":
            historical_paths.extend(f"experiments/{suite_name}/{pattern.format(seed=s)}/dev_predictions.jsonl"
                                    for _,pattern in arms for s in SEEDS)
    historical_paths += [f"experiments/reference_calibration_v1/{a}_seed{s}/dev_predictions.jsonl"
                         for a in ("a0","a1","a2") for s in SEEDS]
    historical_paths += [f"experiments/severity_v1/{a}_seed{s}/dev_predictions.jsonl"
                         for a in ("flat_ce","corn") for s in SEEDS]
    expected = {str((ROOT/p).resolve()):h for p,h in prior["input_sha256"].items()}
    historical = []
    for relative in historical_paths:
        path = inputs.track(relative, expected[str((ROOT/relative).resolve())])
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        _, old_gold, pred, _ = prediction_arrays(records, reference)
        if not np.array_equal(old_gold, gold):
            raise ValueError("Historical gold/cohort differs")
        historical.append(pred)
    if len(historical) != 51:
        raise ValueError("Expected 51 historical native prediction files")
    old_errors, old_wrong = error_cohort(gold, historical)
    if old_errors != prior["persistent_all51_native"]:
        raise ValueError("Historical persistent-error cohort changed")
    new = [predictions[a,s] for a in ARMS for s in SEEDS]
    new_errors, _ = error_cohort(gold, new)
    combined_errors, combined_wrong = error_cohort(gold, historical+new)
    rescued = {a:persistent_rescues(gold, old_wrong, [predictions[a,s] for s in SEEDS]) for a in ARMS}
    active = np.array([lengths["phobert"][k] for k in ordered_ids])
    cohorts = {name:cohort_metrics(gold,predictions,mask) for name,mask in {
        "phobert_active_le32":active<=32, "phobert_active_33_64":(active>32)&(active<=64),
        "phobert_active_65_128":(active>64)&(active<=128),
        "phobert_active_129_255":(active>128)&(active<256), "phobert_at_capacity256":active==256}.items()}
    cases = [dict(row_id=k, group_id=reference[k][1], gold=LABELS[gold[i]],
        old51_wrong_all=bool(old_wrong[i]), all60_wrong_all=bool(combined_wrong[i]),
        phobert_active_tokens=lengths["phobert"][k], xlmr_active_tokens=lengths["xlmr"][k],
        **{f"{a}_{s}":LABELS[predictions[a,s][i]] for a in ARMS for s in SEEDS}) for i,k in enumerate(ordered_ids)]
    verify_lock(c)
    inputs.verify_unchanged()
    payload = {"date":"2026-11-08", "verified_new_runs":9, "historical_native_predictions_verified":51,
        "total_supervised_journal_runs":84, "native_runs":60, "vihsd_runs":24, "mlm_jobs_separate":3,
        "test_loaded":False, "new_training":False, "new_model_inference":False, "native_labels_modified":False,
        "checkpoint_scope":"Selected new models byte-hashed, not deserialized for inference; dev input tensors CPU-only",
        "summary":summaries, "contrasts_vs_linear":contrasts, "old51_common_errors":old_errors,
        "new9_common_errors":new_errors, "all60_common_errors":combined_errors, "old109_rescues":rescued,
        "old109_rescues_by_run":{f"{a}/{s}":int((old_wrong&(predictions[a,s]==gold)).sum()) for a in ARMS for s in SEEDS},
        "length_cohorts_exploratory":cohorts, "historical_arms_context_only":older["arms"],
        "selected_trainer_hours_sum":sum(v["result"]["elapsed_seconds"] for v in runs.values())/3600,
        "worker_budget_charged_hours":ledger["charged_seconds"]/3600,
        "completed_at_utc":state["updated_at"], "input_sha256":inputs.hashes,
        "locked_source_and_clone_sha256":lock["input_sha256"],
        "decision":"Close fixed-recipe benchmark; retain simple reference; no automatic model/loss/epoch/ensemble sweep",
        "limitations":["Repeated adaptive DEV reuse and DEV-selected checkpoints; no independent confirmation",
            "Three paired training seeds, not 6360 independent comments",
            "Bootstrap holds training seeds fixed; no selection or multiple-comparison correction",
            "Backbone changes tokenization, capacity, pretraining and microbatch, not a pure capacity effect",
            "Weighted effective-group recipe differs from historical G1; do not mix seed scores",
            "Fixed recipe and five epochs do not establish optimally tuned backbone performance or convergence",
            "Common errors are neither automatically label errors nor a dataset performance ceiling",
            "Oracle correctness is a gold-informed diagnostic, not an achievable evaluated system",
            "Native ViCorp and ViHSD labels differ; no naive class-name mapping or zero-shot claim"]}
    destination = OUT/"analysis.json"
    if destination.exists() and read_json(destination) != payload:
        raise ValueError("Analysis inputs/code changed: use a new version rather than overwrite")
    write_json(destination, payload)
    tables = {"arms":arm_rows, "seeds":seed_rows, "learning_curves":epoch_rows,
              "paired_contrasts":contrast_rows, "old109_rescues":[dict(arm=a,**v) for a,v in rescued.items()],
              "dev_cases_no_raw_text":cases, "historical_context_only":older["arms"]}
    for name, table in tables.items():
        # Historical rows can have optional fields; preserve their full schema.
        fields = list(dict.fromkeys(k for row in table for k in row))
        normalized = [{k:r.get(k) for k in fields} for r in table]
        tables[name] = normalized
        write_csv(OUT/f"{name}.csv", normalized, fields)
    workbook(tables)
    figures(payload)
    inputs.verify_unchanged()
    print(json.dumps({"verified":9,"sources_unchanged":True,"summary":arm_rows,
        "contrasts":contrast_rows,"persistent_all60":combined_errors,"old109_rescues":rescued,
        "trainer_hours":payload["selected_trainer_hours_sum"],"output":str(OUT)},indent=2))


if __name__ == "__main__":
    main()
