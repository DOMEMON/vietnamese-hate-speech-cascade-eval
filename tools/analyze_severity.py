"""CPU-only closure of G2, including native persistent-error accounting."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.severity import MASTER, master_config, run_folder, verify_lock
from tools.analyze_aux_ablation import LABELS, SEEDS, metrics
from tools.analyze_reference_calibration import compare, curve_summary
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.run_severity import validate_run
from tools.synthesize_journal_20261029 import Inputs, SUITES, close, describe, error_cohort, prediction_arrays, verify_score

OUT=ROOT/"audits/severity_analysis_20261105"
ARMS=("flat_ce","corn")


def threshold_diagnostics(gold,probs):
    a=probs[:,1:].sum(axis=1)
    b=np.divide(probs[:,2],a,out=np.full_like(a,np.nan),where=a>1e-12)
    harmful=gold>0
    supported=harmful & np.isfinite(b)
    return {"mean_p_harmful_by_gold":{name:float(a[gold==i].mean()) for i,name in enumerate(LABELS)},
        "mean_conditional_p_hate_on_supported_gold_harmful":float(b[supported].mean()) if supported.any() else None,
        "unsupported_conditional_gold_harmful_rows":int((harmful & ~supported).sum()),
        "gold_off_pred_clean":int(((gold==1)&(probs.argmax(1)==0)).sum()),
        "gold_off_pred_hate":int(((gold==1)&(probs.argmax(1)==2)).sum()),
        "note":"Post-hoc distribution diagnostics only; no alternate decoder or threshold search"}


def aggregate_arm(scores,runs,arm):
    values=[scores[arm,s] for s in SEEDS]
    return {"macro_f1":describe(v["macro_f1"] for v in values),
        "accuracy":describe(v["accuracy"] for v in values),
        "classes":{name:{k:describe(v[k][i] for v in values) for k in ("f1","precision","recall")}
                   for i,name in enumerate(LABELS)},
        "clean_fpr":describe(1-v["recall"][0] for v in values),
        "mean_confusion_matrix":np.mean([v["confusion_matrix"] for v in values],axis=0).tolist(),
        "best_epochs":[runs[arm,s]["result"]["best_epoch"] for s in SEEDS],
        "by_seed":{str(s):scores[arm,s]["macro_f1"] for s in SEEDS},
        "curves":{str(s):runs[arm,s]["curve"] for s in SEEDS},
        "mean_trainer_hours":statistics.mean(runs[arm,s]["result"]["elapsed_seconds"] for s in SEEDS)/3600,
        "calibration":{k:describe(runs[arm,s]["calibration"][k] for s in SEEDS) for k in runs[arm,42]["calibration"]}}


def write_workbook(tables):
    book=Workbook()
    book.remove(book.active)
    for name,rows in tables.items():
        sheet=book.create_sheet(name)
        sheet.append(list(rows[0]))
        for row in rows:
            sheet.append([json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for v in row.values()])
        sheet.freeze_panes="A2"
        sheet.auto_filter.ref=sheet.dimensions
        for cell in sheet[1]:
            cell.font=Font(bold=True,color="FFFFFF")
            cell.fill=PatternFill("solid",fgColor="193C55")
            sheet.column_dimensions[cell.column_letter].width=min(38,max(14,len(str(cell.value))+2))
    book.save(OUT/"G2_Evidence_20261105.xlsx")


def main():
    c=master_config()
    lock=verify_lock(c)
    inputs=Inputs()
    for p in (Path(__file__),ROOT/"tests/test_severity_analysis.py",MASTER):
        inputs.track(p)
    directory=ROOT/c["output_dir"]
    suite=inputs.json(directory/"suite_summary.json")
    state=inputs.json(directory/"queue_state.json")
    ledger=inputs.json(directory/"budget_ledger.json")
    inputs.track(directory/"suite_lock.json")
    proof=inputs.json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
    if (not suite["complete"] or suite["completed_runs"]!=6 or suite["smoke_only"] or suite["test_loaded"]
            or state["state"]!="complete" or ledger["active"] or not proof["fresh_process_repeat_exact_both_arms"]
            or not proof["interrupted_resume_exact_both_arms"]):
        raise ValueError("Complete six-run G2 and exact technical gates required")
    bundle=inputs.json(ROOT/c["data_dir"]/"bundle.json")
    reference={r["row_id"]:(r["main_label"],r["group_id"]) for r in bundle["splits"]["dev"]["rows"]}
    runs,scores,predictions,probabilities={},{},{},{}
    seed_rows,epoch_rows=[],[]
    for arm in ARMS:
        for seed in SEEDS:
            folder=run_folder(c,arm,seed)
            validated=validate_run(c,arm,seed)
            result=inputs.json(folder/"result.json")
            meta=inputs.json(folder/"metadata.json")
            history=inputs.json(folder/"history.json")
            inputs.track(folder/f'selected_epoch{result["best_epoch"]}.pt',result["selected_model_sha256"])
            path=inputs.track(folder/"dev_predictions.jsonl",result["dev_predictions_sha256"])
            records=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _,gold,pred,probs=prediction_arrays(records,reference)
            score=metrics(gold,pred)
            verify_score(score,result["primary_dev"])
            curve=curve_summary(history,result)
            if validated!=suite["summary"][arm]["by_seed"][str(seed)]:
                raise ValueError("Suite summary run changed")
            runs[arm,seed]={"result":result,"metadata":meta,"curve":curve,"calibration":validated["calibration"]}
            scores[arm,seed],predictions[arm,seed],probabilities[arm,seed]=score,pred,probs
            seed_rows.append(dict(arm=arm,seed=seed,macro_f1=score["macro_f1"],accuracy=score["accuracy"],
                clean_f1=score["f1"][0],off_f1=score["f1"][1],hate_f1=score["f1"][2],off_recall=score["recall"][1],
                hate_recall=score["recall"][2],clean_fpr=1-score["recall"][0],best_epoch=result["best_epoch"],
                trainer_hours=result["elapsed_seconds"]/3600,resumes=result["resume_count"],**validated["calibration"]))
            for h in history:
                epoch_rows.append(dict(arm=arm,seed=seed,epoch=h["epoch"],macro_f1=h["primary_dev"]["macro_f1"],
                    training_loss=h["mean_training_loss"],off_f1=h["primary_dev"]["per_class"][1]["f1"],
                    hate_recall=h["primary_dev"]["per_class"][2]["recall"]))
            print(f"Verified {arm}/{seed}",flush=True)
    summaries={a:aggregate_arm(scores,runs,a) for a in ARMS}
    for arm in ARMS:
        close(summaries[arm]["macro_f1"]["mean"],suite["summary"][arm]["mean_macro_f1"])
        close(summaries[arm]["macro_f1"]["sample_sd"],suite["summary"][arm]["sample_sd"])
    contrast=compare(gold,predictions,"corn","flat_ce",scores)
    close(contrast["macro_delta"]["mean"],suite["corn_minus_flat"]["mean_delta"])
    if contrast["screen_passed"]!=suite["corn_minus_flat"]["passed"]:
        raise ValueError("Preregistered screen mismatch")

    prior=inputs.json("audits/reference_calibration_analysis_20261104/analysis.json")
    older=inputs.json("audits/journal_synthesis_20261029/analysis.json")
    prior_hashes={str((ROOT/p).resolve()):h for p,h in prior["input_sha256"].items()}
    older_hashes={str((ROOT/p).resolve()):h for p,h in older["input_sha256"].items()}
    historical=[]
    for suite_name,(corpus,arms) in SUITES.items():
        if corpus!="ViCorpReviews":
            continue
        for arm,pattern in arms:
            for seed in SEEDS:
                path=ROOT/"experiments"/suite_name/pattern.format(seed=seed)/"dev_predictions.jsonl"
                inputs.track(path,older_hashes[str(path.resolve())])
                records=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                _,old_gold,pred,_=prediction_arrays(records,reference)
                if not np.array_equal(old_gold,gold):
                    raise ValueError("Historical native gold differs")
                historical.append(pred)
    for arm in ("a0","a1","a2"):
        for seed in SEEDS:
            path=ROOT/f"experiments/reference_calibration_v1/{arm}_seed{seed}/dev_predictions.jsonl"
            inputs.track(path,prior_hashes[str(path.resolve())])
            records=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _,_,pred,_=prediction_arrays(records,reference)
            historical.append(pred)
    if len(historical)!=45:
        raise ValueError("Expected 45 historical native runs")
    old_errors,old_wrong=error_cohort(gold,historical)
    if old_errors!=prior["persistent_all45_native"]:
        raise ValueError("Historical common-error cohort changed")
    new=[predictions[a,s] for a in ARMS for s in SEEDS]
    new_errors,new_wrong=error_cohort(gold,new)
    combined,combined_wrong=error_cohort(gold,historical+new)
    arm_rows=[]
    for arm in ARMS:
        s=summaries[arm]
        arm_rows.append(dict(arm=arm,macro_f1=s["macro_f1"]["mean"],sample_sd=s["macro_f1"]["sample_sd"],
            clean_f1=s["classes"]["CLEAN"]["f1"]["mean"],off_f1=s["classes"]["OFFENSIVE"]["f1"]["mean"],
            hate_f1=s["classes"]["HATE"]["f1"]["mean"],off_recall=s["classes"]["OFFENSIVE"]["recall"]["mean"],
            hate_recall=s["classes"]["HATE"]["recall"]["mean"],clean_fpr=s["clean_fpr"]["mean"],
            mean_trainer_hours=s["mean_trainer_hours"],best_epochs=s["best_epochs"],
            **{k:v["mean"] for k,v in s["calibration"].items()}))
    cases=[dict(row_id=ident,group_id=reference[ident][1],gold=LABELS[gold[i]],old45_wrong_all=bool(old_wrong[i]),
        g2_wrong_all=bool(new_wrong[i]),all51_wrong_all=bool(combined_wrong[i]),
        **{f"{a}_{s}":LABELS[predictions[a,s][i]] for a in ARMS for s in SEEDS}) for i,ident in enumerate(sorted(reference))]
    verify_lock(c)
    inputs.verify_unchanged()
    payload={"date":"2026-11-05","verified_g2_runs":6,"native_history_runs":45,"total_supervised_runs_to_date":75,
        "native_runs_to_date":51,"vihsd_runs_to_date":24,"seeds":list(SEEDS),"test_loaded":False,"new_training":False,
        "native_labels_modified":False,"checkpoint_scope":"Selected model files hashed, never deserialized for inference",
        "summary":summaries,"corn_minus_flat":contrast,"g1_a0_context_only":suite["g1_a0_context_only"],
        "persistent_old45":old_errors,"persistent_g2_six":new_errors,"persistent_all51_native":combined,
        "old110_ever_correct_g2":int((old_wrong&~new_wrong).sum()),
        "old110_rescued_by_run":{f"{a}/{s}":int((old_wrong&(predictions[a,s]==gold)).sum()) for a in ARMS for s in SEEDS},
        "conditional_diagnostics":{str(s):threshold_diagnostics(gold,probabilities["corn",s]) for s in SEEDS},
        "selected_trainer_hours_sum":sum(r["result"]["elapsed_seconds"] for r in runs.values())/3600,
        "worker_budget_charged_hours":ledger["charged_seconds"]/3600,"completed_at_utc":state["updated_at"],
        "input_sha256":inputs.hashes,"locked_source_and_clone_sha256":lock["input_sha256"],
        "decision":"Close this fixed CORN-based joint-argmax recipe; do not promote or auto-sweep",
        "limitations":["DEV reused and checkpoints selected on it; no independent confirmation",
            "Three paired seeds; same seed is not an independent new replicate across packages",
            "G1 comparison differs in runtime/head initialization/recipe, not loss-only causal effect",
            "Persistent errors are not automatically label noise or a dataset ceiling",
            "Failure does not rule out other ordinal recipes; those are not authorized follow-on sweeps"]}
    destination=OUT/"analysis.json"
    if destination.exists() and read_json(destination)!=payload:
        raise ValueError("Existing analysis changed; use a new audit version")
    write_json(destination,payload)
    contrast_rows=[dict(contrast="corn_minus_flat",mean_delta=contrast["macro_delta"]["mean"],wins=contrast["wins"],
        off_recall_delta=contrast["off_recall_delta"],hate_recall_delta=contrast["hate_recall_delta"],
        clean_fpr_delta=contrast["clean_fpr_delta"],passed=contrast["screen_passed"],**contrast["by_seed"])]
    tables={"arms":arm_rows,"seeds":seed_rows,"learning_curves":epoch_rows,"paired_contrast":contrast_rows,
        "g1_context_only":[suite["g1_a0_context_only"]],"dev_cases_no_raw_text":cases}
    for name,rows in tables.items():
        write_csv(OUT/f"{name}.csv",rows,list(rows[0]))
    write_workbook(tables)
    inputs.verify_unchanged()
    print(json.dumps({"verified_runs":6,"sources_unchanged":True,"summary":arm_rows,"contrast":contrast,
        "persistent_all51":combined,"old110_ever_correct_g2":payload["old110_ever_correct_g2"],"output":str(OUT)},indent=2))


if __name__=="__main__":
    main()
