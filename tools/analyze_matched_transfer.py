"""Four DEV cells, paired comparisons and class-specific confusions. No TEST path."""
import statistics

import numpy as np
import torch

from src import full_data_benchmark as p16, review_extension as review
from src.matched_transfer import (OUT, PAC, load_inputs, resolved, run_folder, selected,
                                  verify_lock, workplace)
from src.train import evaluate
from tools.audit_common import ROOT, read_json, sha256, write_json

LABELS = ("clean","offensive","hate")


def metrics(matrix):
    cm = np.asarray(matrix)
    if cm.shape != (3,3) or (cm < 0).any() or not np.issubdtype(cm.dtype,np.integer) or (cm.sum(1)==0).any():
        raise ValueError("Need a count matrix with support for all three classes")
    support, predicted = cm.sum(1), cm.sum(0)
    f1 = 2*cm.diagonal()/(support+predicted)
    out = {"macro_f1":float(f1.mean()), "accuracy":float(cm.trace()/cm.sum())}
    harmful = cm[1:,1:].sum()
    out["binary_macro_f1"] = float((f1[0]+2*harmful/(support[1:].sum()+predicted[1:].sum()))/2)
    for i,name in enumerate(LABELS):
        out[name+"_precision"] = float(cm[i,i]/max(1,predicted[i]))
        out[name+"_recall"] = float(cm[i,i]/support[i])
        out[name+"_f1"] = float(f1[i])
        for j,target in enumerate(LABELS):
            out[name+"_to_"+target] = float(cm[i,j]/support[i])
    return out


def summarize(rows):
    return {k:dict(mean=statistics.mean(row[k] for row in rows),
                   sample_sd=statistics.stdev(row[k] for row in rows)) for k in rows[0]}


def aggregate(matrices):
    result, contrasts = {}, {}
    for dst in ("social","work"):
        src = "social" if dst=="work" else "work"
        native, cross = dst+"_to_"+dst, src+"_to_"+dst
        supports = {tuple(np.asarray(cm).sum(1)) for k in (native,cross) for cm in matrices[k].values()}
        if len(supports) != 1:
            raise ValueError("Destination supports do not match")
        for key in (native,cross):
            if set(matrices[key]) != set(review.SEEDS):
                raise ValueError("Incomplete seed panel")
            scores = {s:metrics(matrices[key][s]) for s in review.SEEDS}
            result[key] = dict(support=list(map(int,next(iter(supports)))), matrices=matrices[key],
                               by_seed=scores, summary=summarize(list(scores.values())))
        diffs = {}
        for s in review.SEEDS:
            a,b = result[cross]["by_seed"][s], result[native]["by_seed"][s]
            diffs[s] = {k:a[k]-b[k] for k in a}
        contrasts[dst] = dict(by_seed=diffs, summary=summarize(list(diffs.values())))
    return dict(cells=result,cross_minus_native=contrasts)


def analyze(c):
    from tools.run_reference_calibration import active_workers, resources
    if (active_workers() or read_json(OUT/"queue_state.json")["state"] != "complete"
            or (OUT/"STOP_REQUESTED").exists()):
        raise RuntimeError("All five fits must finish first")
    resources(c)
    lock = verify_lock(c)
    cfg = resolved(c,PAC)
    dev = {"social":load_inputs(c,PAC)[1]["dev"],
           "work":review.load_inputs(review.master_config(),PAC)[1]["dev"]}
    frozen = {}
    for s in review.SEEDS:
        for src,folder in (("social",run_folder(c,PAC,s)),("work",workplace(s))):
            res = read_json(folder/"result.json")
            path = selected(folder)
            if (res["seed"] != s or res["arm"] != PAC or res["epochs_completed"] != 5
                    or res["test_loaded"] or res["smoke_only"] or sha256(path) != res["selected_model_sha256"]):
                raise ValueError("Unexpected fit")
            if src=="work" and (lock["work_sha256"][str(path)] != res["selected_model_sha256"]
                    or sha256(folder/"result.json") != lock["work_sha256"][str(folder/"result.json")]):
                raise ValueError("Workplace model changed")
            if src=="social" and res["lock_sha256"] != sha256(OUT/"suite_lock.json"):
                raise ValueError("Social model changed")
            frozen[f"{src}_{s}"] = {"model_sha256":res["selected_model_sha256"],"epoch":res["best_epoch"]}
    manifest = OUT/"selection.json"
    if manifest.exists() and read_json(manifest) != frozen:
        raise ValueError("Frozen panel changed")
    if not manifest.exists():
        write_json(manifest,frozen)
    matrices = {src+"_to_"+dst:{} for src in dev for dst in dev}
    device = torch.device("cuda")
    for s in review.SEEDS:
        for src,folder in (("social",run_folder(c,PAC,s)),("work",workplace(s))):
            if (OUT/"STOP_REQUESTED").exists():
                return
            p16.configure_runtime(s)
            model = p16.build_model(cfg,PAC,s)
            model.load_state_dict(torch.load(selected(folder),map_location="cpu",weights_only=True))
            model.to(device).eval()
            for dst,dataset in dev.items():
                cm = evaluate(model,dataset,cfg,device)["confusion_matrix"]
                if dst==src and cm != read_json(folder/"result.json")["primary_dev"]["confusion_matrix"]:
                    raise ValueError("Source DEV replay mismatch")
                matrices[src+"_to_"+dst][s] = cm
            del model
            torch.cuda.empty_cache()
            print(f"Replayed {src}, seed {s}",flush=True)
    report = dict(split="DEV",test_loaded=False,classes=list(LABELS),orientation="rows=gold columns=prediction",
                  scope="Source DEV selected, descriptive only; not evidence of causality",
                  selection_sha256=sha256(manifest), **aggregate(matrices))
    dest = ROOT/"audits/matched_pac_v1/dev_analysis.json"
    if dest.exists():
        raise FileExistsError("DEV analysis already saved")
    write_json(dest,report)
