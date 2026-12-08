"""CPU-only synthesis of saved development predictions and histories."""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_csv, read_json, sha256, write_csv, write_json
from tools.analyze_aux_ablation import LABELS, SEEDS, metrics, transitions

OUT = ROOT / "audits/journal_synthesis_20261029"
SUITES = {
    "full_dev_v1": ("ViHSD", [(a, f"{a}_seed{{seed}}") for a in ("pac", "multitask", "target_attention")]),
    "aux_ablation_v1": ("ViHSD", [(a, f"{a}/multitask_seed{{seed}}") for a in ("m0", "mt", "ms")]),
    "content_controls_v1": ("ViHSD", [(a, f"{a}/multitask_seed{{seed}}") for a in ("tperm", "srand")]),
    "vicorpreviews_native_v1": ("ViCorpReviews", [(a, f"{a}/multitask_seed{{seed}}") for a in ("m0", "ms")]),
    "native_span_weight_v1": ("ViCorpReviews", [("ms_w1", "ms_w1/multitask_seed{seed}")]),
    "native_baselines_v1": ("ViCorpReviews", [(a, f"{a}/mean_linear_seed{{seed}}") for a in ("phobert_linear", "visobert_linear")]),
    "linear_span_v1": ("ViCorpReviews", [(a, f"{a}/mean_span_seed{{seed}}") for a in ("l0", "ls")]),
    "boundary_contrast_v1": ("ViCorpReviews", [(a, f"{a}/seed{{seed}}") for a in ("r0", "r1", "r2")]),
    "tapt_v1": ("ViCorpReviews", [(a, f"classifier_{a}_seed{{seed}}") for a in ("control", "tapt")]),
}
PAIRS = [
    ("ViHSD target loss", "aux_ablation_v1/mt", "aux_ablation_v1/m0"),
    ("ViHSD span loss", "aux_ablation_v1/ms", "aux_ablation_v1/m0"),
    ("ViHSD target+span", "full_dev_v1/multitask", "aux_ablation_v1/m0"),
    ("ViHSD target content", "full_dev_v1/multitask", "content_controls_v1/tperm"),
    ("ViHSD span content", "full_dev_v1/multitask", "content_controls_v1/srand"),
    ("Native complex head + span", "vicorpreviews_native_v1/ms", "vicorpreviews_native_v1/m0"),
    ("Native span positive weight 1 vs 10", "native_span_weight_v1/ms_w1", "vicorpreviews_native_v1/ms"),
    ("Native linear + span", "linear_span_v1/ls", "linear_span_v1/l0"),
    ("Native random contrast", "boundary_contrast_v1/r1", "boundary_contrast_v1/r0"),
    ("Native hard contrast", "boundary_contrast_v1/r2", "boundary_contrast_v1/r0"),
    ("Native hard vs random contrast", "boundary_contrast_v1/r2", "boundary_contrast_v1/r1"),
    ("Native TAPT", "tapt_v1/tapt", "tapt_v1/control"),
]


def describe(values):
    values = [float(v) for v in values]
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def close(actual, expected):
    if not np.allclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError(f"Metric mismatch: {actual} != {expected}")


def verify_score(actual, saved):
    for key in ("macro_f1", "accuracy", "confusion_matrix"):
        close(actual[key], saved[key])
    for c, item in enumerate(saved["per_class"]):
        if item["label"] != c or item["support"] != actual["support"][c]:
            raise ValueError("Class identity/support mismatch")
        for key in ("precision", "recall", "f1"):
            close(actual[key][c], item[key])


def prediction_arrays(entries, reference=None):
    lookup = {v["row_id"]: v for v in entries}
    if not entries or len(entries) != len(lookup):
        raise ValueError("Empty or duplicate prediction IDs")
    if reference is None:
        reference = {k: (v["gold"], v["group_id"]) for k, v in lookup.items()}
    if set(reference) != set(lookup):
        raise ValueError("Prediction cohort changed")
    ordered = [lookup[k] for k in sorted(reference)]
    for row in ordered:
        if (row["gold"], row["group_id"]) != reference[row["row_id"]]:
            raise ValueError("Native gold/group changed")
        if type(row["prediction"]) is not int or row["prediction"] not in range(3):
            raise ValueError("Invalid prediction")
    probs = np.asarray([v["probabilities"] for v in ordered], dtype=float)
    pred = np.asarray([v["prediction"] for v in ordered])
    if (probs.shape != (len(entries), 3) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(1), 1, atol=1e-5, rtol=0)
            or not np.array_equal(probs.argmax(1), pred)):
        raise ValueError("Invalid probabilities or argmax")
    gold = np.asarray([reference[k][0] for k in sorted(reference)])
    return reference, gold, pred, probs


def curve_stats(history, result):
    if [v["epoch"] for v in history] != list(range(1, 6)):
        raise ValueError("Expected five completed epochs")
    curve = [v["primary_dev"]["macro_f1"] for v in history]
    best = int(np.argmax(curve)) + 1
    if result["best_epoch"] != best:
        raise ValueError("Selected epoch is not earliest best dev epoch")
    close(curve[best - 1], result["primary_dev"]["macro_f1"])
    return {"macro_f1": curve, "best_epoch": best,
            "epoch5_minus_epoch4": curve[4] - curve[3],
            "epoch5_minus_best": curve[4] - max(curve),
            "mean_training_losses": [v.get("mean_training_loss") for v in history],
            "drw_active": [v.get("drw_active") for v in history]}


def paired(gold, candidate, control):
    delta = [metrics(gold, candidate[s])["macro_f1"] - metrics(gold, control[s])["macro_f1"] for s in SEEDS]
    return {"macro_f1_delta": describe(delta), "by_seed": dict(zip(map(str, SEEDS), delta)),
            "wins": sum(v > 0 for v in delta),
            "transitions": {str(s): transitions(gold, control[s], candidate[s]) for s in SEEDS},
            "stable_rescues_all_three": int(((np.stack(list(control.values())) != gold).all(0)
                                              & (np.stack(list(candidate.values())) == gold).all(0)).sum()),
            "stable_regressions_all_three": int(((np.stack(list(control.values())) == gold).all(0)
                                                 & (np.stack(list(candidate.values())) != gold).all(0)).sum())}


def error_cohort(gold, predictions, mask=None):
    matrix = np.stack(predictions)
    wrong = (matrix != gold).all(0)
    if mask is not None:
        wrong &= mask
    stable = wrong & (matrix == matrix[0]).all(0)
    return {"wrong_all": int(wrong.sum()),
            "by_class": {name: int((wrong & (gold == c)).sum()) for c, name in enumerate(LABELS)},
            "same_wrong_label": int(stable.sum()),
            "stable_boundaries": {f"{LABELS[c]}->{LABELS[p]}": int((stable & (gold == c) & (matrix[0] == p)).sum())
                                  for c in range(3) for p in range(3) if c != p}}, wrong


class Inputs:
    def __init__(self):
        self.hashes = {}

    def track(self, relative, expected=None):
        path = (ROOT / relative).resolve()
        test_payload = path.suffix != ".py" and "test" in path.stem.lower().split("_")
        if not path.is_relative_to(ROOT.resolve()) or test_payload:
            raise ValueError(f"Outside synthesis scope: {path}")
        digest = sha256(path)
        if expected is not None and digest.upper() != expected.upper():
            raise ValueError(f"Artifact hash changed: {path}")
        self.hashes[str(path.relative_to(ROOT))] = digest
        return path

    def json(self, relative):
        return read_json(self.track(relative))

    def verify_unchanged(self):
        for name, digest in self.hashes.items():
            if sha256(ROOT / name) != digest:
                raise ValueError(f"Input changed during synthesis: {name}")


def saved_macro(suite, arm):
    summary = suite["summary"]
    if isinstance(summary, list):
        item = next(v for v in summary if v.get("arm", v.get("variant")) == arm)
        return item.get("metrics", item.get("development_metrics"))["macro_f1"]
    item = summary[arm]
    if "mean_macro_f1" in item:
        return {"mean": item["mean_macro_f1"], "sample_sd": item["sample_sd"]}
    return item.get("macro_f1", item)


def main():
    inputs, cohorts, runs, summaries = Inputs(), {}, {}, {}
    arm_rows, seed_rows, epoch_rows = [], [], []
    for suite_name, (corpus, arms) in SUITES.items():
        suite = inputs.json(f"experiments/{suite_name}/suite_summary.json")
        if suite.get("test_loaded") is not False or suite.get("smoke_only") is not False or suite.get("complete", True) is not True:
            raise ValueError(f"Incomplete or non-development suite: {suite_name}")
        summaries[suite_name] = suite
        for arm, pattern in arms:
            arm_id = f"{suite_name}/{arm}"
            scores, curves = [], []
            for seed in SEEDS:
                folder = f"experiments/{suite_name}/{pattern.format(seed=seed)}"
                result = inputs.json(folder + "/result.json")
                history = inputs.json(folder + "/history.json")
                inputs.track(folder + "/metadata.json")
                if result["seed"] != seed or result.get("test_loaded") is not False or result.get("smoke_only") is not False:
                    raise ValueError("Incorrect run identity")
                path = inputs.track(folder + "/dev_predictions.jsonl", result["dev_predictions_sha256"])
                entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                ref, gold, pred, probs = prediction_arrays(entries, cohorts.get(corpus))
                cohorts[corpus] = ref
                score = metrics(gold, pred)
                verify_score(score, result["primary_dev"])
                curve = curve_stats(history, result)
                if (corpus == "ViHSD" and len(gold) != 2390) or (corpus == "ViCorpReviews" and len(gold) != 2120):
                    raise ValueError("Unexpected dev cohort size")
                scores.append(score)
                curves.append(curve)
                runs[arm_id, seed] = dict(corpus=corpus, gold=gold, pred=pred, probs=probs, result=result, curve=curve)
                seed_rows.append(dict(corpus=corpus, arm=arm_id, seed=seed, macro_f1=score["macro_f1"],
                                      accuracy=score["accuracy"], best_epoch=curve["best_epoch"],
                                      epoch5_minus_epoch4=curve["epoch5_minus_epoch4"],
                                      off_recall=score["recall"][1], hate_recall=score["recall"][2],
                                      clean_fpr=1 - score["recall"][0], **{f"{name.lower()}_f1": score["f1"][c] for c, name in enumerate(LABELS)}))
                for epoch, row in enumerate(history, 1):
                    epoch_rows.append(dict(corpus=corpus, arm=arm_id, seed=seed, epoch=epoch,
                                           macro_f1=row["primary_dev"]["macro_f1"],
                                           off_recall=row["primary_dev"]["per_class"][1]["recall"],
                                           hate_recall=row["primary_dev"]["per_class"][2]["recall"],
                                           drw_active=row.get("drw_active")))
            stats = describe(v["macro_f1"] for v in scores)
            expected = saved_macro(suite, arm)
            close(stats["mean"], expected["mean"])
            close(stats["sample_sd"], expected["sample_sd"])
            classes = {name: {k: describe(v[k][c] for v in scores) for k in ("f1", "precision", "recall")}
                       for c, name in enumerate(LABELS)}
            arm_rows.append(dict(corpus=corpus, arm=arm_id, macro_f1=stats["mean"], sample_sd=stats["sample_sd"],
                                 clean_f1=classes["CLEAN"]["f1"]["mean"], off_f1=classes["OFFENSIVE"]["f1"]["mean"],
                                 hate_f1=classes["HATE"]["f1"]["mean"], off_recall=classes["OFFENSIVE"]["recall"]["mean"],
                                 hate_recall=classes["HATE"]["recall"]["mean"],
                                 clean_fpr=1 - classes["CLEAN"]["recall"]["mean"],
                                 best_epochs="/".join(str(v["best_epoch"]) for v in curves),
                                 final_epoch_selected=sum(v["best_epoch"] == 5 for v in curves),
                                 mean_epoch5_minus_epoch4=statistics.mean(v["epoch5_minus_epoch4"] for v in curves)))
    if len(runs) != 60 or Counter(v["corpus"] for v in runs.values()) != {"ViHSD": 24, "ViCorpReviews": 36}:
        raise ValueError("Run accounting mismatch; reused references must not be counted again")

    # Verify that summaries referring to earlier runs do not create new evidence.
    for suite, aliases in [("aux_ablation_v1", {"mts": "full_dev_v1/multitask"}),
                            ("content_controls_v1", {"m0": "aux_ablation_v1/m0", "mt": "aux_ablation_v1/mt", "ms": "aux_ablation_v1/ms", "mts": "full_dev_v1/multitask"})]:
        for alias, source in aliases.items():
            close(saved_macro(summaries[suite], alias)["mean"], statistics.mean(runs[source, s]["result"]["primary_dev"]["macro_f1"] for s in SEEDS))

    contrasts, pair_rows = {}, []
    for name, candidate, control in PAIRS:
        values = paired(runs[candidate, 42]["gold"], {s: runs[candidate, s]["pred"] for s in SEEDS},
                        {s: runs[control, s]["pred"] for s in SEEDS})
        for field in ("off_recall", "hate_recall", "clean_fpr"):
            a, b = [next(v for v in arm_rows if v["arm"] == k) for k in (candidate, control)]
            values[field + "_delta"] = a[field] - b[field]
        contrasts[name] = values | {"candidate": candidate, "control": control}
        pair_rows.append(dict(contrast=name, mean_delta=values["macro_f1_delta"]["mean"],
                              sample_sd_delta=values["macro_f1_delta"]["sample_sd"], wins=values["wins"],
                              **{f"delta_{s}": values["by_seed"][str(s)] for s in SEEDS},
                              off_recall_delta=values["off_recall_delta"], hate_recall_delta=values["hate_recall_delta"],
                              clean_fpr_delta=values["clean_fpr_delta"],
                              stable_rescues=values["stable_rescues_all_three"], stable_regressions=values["stable_regressions_all_three"]))

    native = [(key, v) for key, v in runs.items() if v["corpus"] == "ViCorpReviews"]
    gold = native[0][1]["gold"]
    historical = [(key, v) for key, v in native if key[0].split("/")[0] not in ("boundary_contrast_v1", "tapt_v1")]
    old_stats, old_mask = error_cohort(gold, [v["pred"] for _, v in historical])
    all_stats, all_mask = error_cohort(gold, [v["pred"] for _, v in native])
    if len(historical) != 21 or old_stats["wrong_all"] != 129:
        raise ValueError("The original persistent129 cohort does not reproduce")
    subset = {name: error_cohort(gold, [runs[arm, s]["pred"] for s in SEEDS], old_mask)[0]
              for name, arm in (("hard_contrast", "boundary_contrast_v1/r2"), ("tapt", "tapt_v1/tapt"))}
    ids = sorted(cohorts["ViCorpReviews"])
    _, feature_rows = read_csv(inputs.track("audits/linear_span_analysis_v1/dev_cases_no_raw_text.csv"))
    feature_lookup = {v["row_id"]: v for v in feature_rows}
    if set(feature_lookup) != set(ids):
        raise ValueError("Case feature IDs changed")
    cases = []
    for i, row_id in enumerate(ids):
        probs = np.stack([v["probs"][i] for _, v in native])
        cases.append(dict(row_id=row_id, group_id=cohorts["ViCorpReviews"][row_id][1], native_gold=LABELS[gold[i]],
                          wrong_runs=int(sum(v["pred"][i] != gold[i] for _, v in native)),
                          historical21_persistent=bool(old_mask[i]), all36_persistent=bool(all_mask[i]),
                          truncated=feature_lookup[row_id]["truncated"],
                          mean_max_confidence=float(probs.max(1).mean()),
                          wrong_with_confidence_ge_09=int(sum(v["pred"][i] != gold[i] and v["probs"][i].max() >= .9 for _, v in native))))

    review = inputs.json("audits/persistent_review_comparison_20261028/comparison.json")
    for source in review["source_files"].values():
        inputs.track(source["path"], source["sha256"])
    adjudication = inputs.json("audits/user_panel_adjudication_20261028/adjudication.json")
    private_key = inputs.json("audits/persistent_errors_20261024/private_review_key.json")
    key_lookup = {v["case_id"]: v for v in private_key}
    case_lookup = {v["row_id"]: v for v in cases}
    panel = []
    for record in adjudication["records"]:
        key = key_lookup[record["case_id"]]
        case = case_lookup[key["row_id"]]
        if key["native_gold"] != LABELS.index(case["native_gold"]):
            raise ValueError("Panel native gold mismatch")
        panel.append({k: record[k] for k in ("panel_row", "case_id", "A", "B", "review_label", "status")} |
                     {k: case[k] for k in ("row_id", "native_gold", "historical21_persistent", "all36_persistent", "wrong_runs")} |
                     {"sampling_stratum": key["sampling_stratum"]})

    mlm = []
    for seed in SEEDS:
        result = inputs.json(f"experiments/tapt_v1/mlm_tapt_seed{seed}/result.json")
        history = inputs.json(f"experiments/tapt_v1/mlm_tapt_seed{seed}/history.json")
        if result["test_loaded"] or result["smoke_only"] or result["epochs_completed"] != 3 or len(history) != 3 or "primary_dev" in result:
            raise ValueError("Unexpected MLM stage")
        mlm.append({k: result[k] for k in ("seed", "elapsed_seconds", "epochs_completed", "updates_completed")})
    probe = inputs.json("experiments/frozen_evidence_probe_v1/suite_summary.json")
    if not probe["complete"] or probe["completed_head_probes"] != 9 or probe["test_loaded"]:
        raise ValueError("Incomplete frozen readouts")
    previous = {name: inputs.json(path) for name, path in {
        "linear_span": "audits/linear_span_analysis_v1/analysis.json",
        "span_consistency": "audits/linear_span_analysis_v1/consistency_analysis.json",
        "early_synthesis": "audits/journal_synthesis_20261017/facts.json",
        "persistent": "audits/persistent_errors_20261024/analysis.json",
    }.items()}
    inputs.track("docs/research/19_EXPERIMENT_DECISION_REGISTER_20261013.csv")
    inputs.track(Path(__file__).relative_to(ROOT))
    inputs.track("tests/test_journal_synthesis_20261029.py")
    result = dict(date="2026-10-29", analysis="Saved DEV artifacts only; no model inference, optimizer, tensor/checkpoint or test loading",
                  test_loaded=False, new_training=False, native_labels_modified=False,
                  verified_supervised_full_runs=len(runs), corpus_run_counts=dict(Counter(v["corpus"] for v in runs.values())),
                  distinct_training_seeds=list(SEEDS), pilots_separate=6, frozen_readouts_separate=9, mlm_jobs_separate=mlm,
                  arms=arm_rows, paired_contrasts=contrasts, persistent_original21=old_stats, persistent_all36=all_stats,
                  previous_persistent129_by_candidate=subset,
                  all36_persistent_truncated=sum(v["all36_persistent"] and v["truncated"] == "True" for v in cases),
                  human_review=dict(n=review["n"], agreement=review["agreement_fraction"], kappa=review["cohen_kappa"],
                                    adjudication_counts=adjudication["counts"], statuses=adjudication["status_counts"],
                                    panel_native_disagreements=sum(v["review_label"] != "uncertain" and v["review_label"] != v["native_gold"] for v in panel),
                                    caution="Purposive panel, proposal/adjudication labels are NOT replacement gold or independent test"),
                  frozen_readouts=probe["summary"], reused_evidence_paths=list(previous),
                  verification_limits=["Recomputed all60 classification results from prediction files and checked prediction hashes, five-epoch histories and suite summaries.",
                                       "Model weight/tensor hashes and training were NOT rerun in this CPU-only synthesis; use prior per-suite audits for those checks.",
                                       "No new inferential test; all checkpoint choices use repeatedly inspected dev. Lower observed seed SD is descriptive only.",
                                       "Same seed across different graphs/packages does not create a new controlled intervention. Use listed within-protocol contrasts.",
                                       "36 native runs use only3 seeds across12 arms; they are not36 independent seeds or corpora."],
                  decision="Freeze simple PhoBERT-linear as research reference, retain LS as diagnostic; no journal-method promotion or automatic new training",
                  input_sha256=inputs.hashes)
    inputs.verify_unchanged()
    if (OUT / "analysis.json").exists() and read_json(OUT / "analysis.json") != result:
        raise ValueError("Synthesis differs; use a new dated version rather than overwriting")
    write_json(OUT / "analysis.json", result)
    tables = [("arms", arm_rows), ("seeds", seed_rows), ("paired_contrasts", pair_rows),
              ("learning_curves", epoch_rows), ("dev_cases_no_raw_text", cases), ("panel_crosswalk_no_raw_text", panel)]
    for name, rows in tables:
        write_csv(OUT / f"{name}.csv", rows, list(rows[0]))
    export_workbook(tables)
    print(json.dumps({k: result[k] for k in ("verified_supervised_full_runs", "corpus_run_counts", "persistent_original21", "persistent_all36", "previous_persistent129_by_candidate", "all36_persistent_truncated", "human_review")}, ensure_ascii=True))
    print(json.dumps({"inputs_verified_unchanged": len(inputs.hashes), "output": str(OUT), "test_loaded": False}))


def export_workbook(tables):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in tables:
        sheet = wb.create_sheet(name[:31])
        columns = list(rows[0])
        sheet.append(columns)
        for row in rows:
            sheet.append([row[k] for k in columns])
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="183653")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[1].height = 36
        for i, column in enumerate(columns, 1):
            sheet.column_dimensions[get_column_letter(i)].width = 52 if column in ("arm", "contrast") else (34 if "id" in column else 19)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000"
    wb.save(OUT / "Journal_Evidence_20261029.xlsx")


if __name__ == "__main__":
    main()
