"""Recheck the completed P21/22 and P25 DEV panels. No training or TEST input."""
import csv
import io
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from src import matched_transfer as p25
from tools.analyze_review_dev import (
    LINEAR, LARGE, PAC, apply_controlled_online_cascade, entropy_aurc, extended_metrics,
    read_predictions, shannon_entropy, temp_scale, transitions,
)
from tools.audit_common import ROOT, read_json, sha256, text_id, text_key, store_immutable
from tools.review_bootstrap import paired_cluster_bootstrap_4metrics

OUT = ROOT/"audits/review_readiness_20261216"
TRANSFER = ROOT/"audits/matched_pac_v1/dev_analysis.json"
REVIEW = ROOT/"audits/review_dev_5seeds_20261214/analysis.json"
SEEDS = [42, 2024, 3407, 1234, 5678]
SOFT = LINEAR+"_20_soft"
HARD = LINEAR+"_20_replace"
RANDOM = "bernoulli_20_soft"
NBOOT, RNG = 5000, 202611233


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)


def check_runs(a, b):
    p25.verify_lock(p25.master_config(), inputs=False)
    manifest = p25.OUT/"selection.json"
    check(sha256(manifest) == a["selection_sha256"], "selection digest")
    panel = read_json(manifest)
    check(not a["test_loaded"] and not b["test_loaded"] and b["seeds"] == SEEDS
          and a["split"] == "DEV" and a["classes"] == [k.lower() for k in b["label_order"]],
          "scope or label order")
    paths = {ROOT/k: v for k,v in b["prediction_sha256"].items()}
    for s in SEEDS:
        paths[p25.run_folder(p25.master_config(), PAC, s)/"dev_predictions.jsonl"] = None
    check(len(paths) == 25, "panel size")
    runs = {}
    for path, old in paths.items():
        f = path.parent
        r = read_json(f/"result.json")
        arm, seed = r["arm"], r["seed"]
        src = "social" if f.parent == p25.OUT else "work"
        history = read_json(f/"history.json")
        check([h["epoch"] for h in history] == list(range(1,6)) and r["epochs_completed"] == 5
              and not r["test_loaded"] and not r["smoke_only"] and seed in SEEDS, f)
        best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
        check(best["epoch"] == r["best_epoch"] and best["primary_dev"]["confusion_matrix"]
              == r["primary_dev"]["confusion_matrix"], f)
        digest = sha256(path)
        check(digest == r["dev_predictions_sha256"] and (old is None or old == digest), path)
        if arm == PAC:
            check(panel[f"{src}_{seed}"] == {"model_sha256":r["selected_model_sha256"],
                  "epoch":best["epoch"]} and a["cells"][src+"_to_"+src]["matrices"][str(seed)]
                  == r["primary_dev"]["confusion_matrix"], f)
        key = f"{src}_{arm}_{seed}"
        check(key not in runs, key)
        runs[key] = dict(epoch=best["epoch"], model_sha256=r["selected_model_sha256"],
                         predictions_sha256=digest, result_sha256=sha256(f/"result.json"))
    print("Validated 25 selection histories and DEV digests", flush=True)
    return runs


def transfer(a):
    t = io.StringIO(newline="")
    writer = csv.writer(t)
    writer.writerow(["source","destination","seed","gold","support","pred_clean","pred_offensive","pred_hate"])
    err, output = {}, {}
    for key, cell in a["cells"].items():
        source, target = key.split("_to_")
        err[key] = []
        for s in SEEDS:
            cm = np.asarray(cell["matrices"][str(s)])
            check(cm.shape == (3,3) and cm.sum(1).tolist() == cell["support"], key)
            for name, row in zip(a["classes"], cm):
                writer.writerow([source,target,s,name,row.sum(),*row])
            y, yp = np.repeat(np.indices((3,3)).reshape(2,9), cm.ravel(), axis=1)
            pr, rc, f1, _ = precision_recall_fscore_support(y,yp,zero_division=0)
            stats = cell["by_seed"][str(s)]
            close([f1.mean(), f1_score(y>0,yp>0,average="macro"), (y==yp).mean()],
                  [stats[k] for k in ("macro_f1","binary_macro_f1","accuracy")])
            for i,name in enumerate(a["classes"]):
                close([pr[i],rc[i],f1[i]],[stats[name+"_"+m] for m in ("precision","recall","f1")])
                close(cm[i]/cm[i].sum(), [stats[name+"_to_"+other] for other in a["classes"]])
            parts = [cm[0,1:].sum(),cm[1:,0].sum(),cm[1,2]+cm[2,1]]
            check(sum(parts) == (y!=yp).sum(), "error total")
            err[key].append([*parts,sum(parts)])
        for metric, val in cell["summary"].items():
            x = np.array([cell["by_seed"][str(s)][metric] for s in SEEDS])
            close([x.mean(),x.std(ddof=1)], [val["mean"], val["sample_sd"]])
    for target,src in [("social","work"),("work","social")]:
        native, cross = target+"_to_"+target, src+"_to_"+target
        check(a["cells"][native]["support"] == a["cells"][cross]["support"], "unpaired")
        d = np.subtract(err[cross], err[native])
        gaps = {}
        for metric,vals in a["cross_minus_native"][target]["summary"].items():
            delta = np.array([a["cells"][cross]["by_seed"][str(s)][metric] -
                              a["cells"][native]["by_seed"][str(s)][metric] for s in SEEDS])
            close([delta.mean(),delta.std(ddof=1)],[vals["mean"],vals["sample_sd"]])
            gaps[metric] = dict(min=delta.min(),max=delta.max(),negative=int((delta<0).sum()))
        output[target] = dict(native_mean=np.mean(err[native],axis=0).tolist(),
                              cross_mean=np.mean(err[cross],axis=0).tolist(),
                              delta_mean=d.mean(axis=0).tolist(),delta_by_seed=d.tolist(),gaps=gaps)
        print(target, output[target]["delta_mean"], gaps["macro_f1"],flush=True)
    return output, t.getvalue()


def contrasts(b):
    f = ROOT/"data/processed/full_data_benchmark_v1/views/dev.jsonl"
    rows = sorted((json.loads(l) for l in f.read_text(encoding="utf8").splitlines()),key=lambda r:r["row_id"])
    cohort = [(r["row_id"],r["group_id"],r["main_label"]) for r in rows]
    check(len(set(t[0] for t in cohort)) == len(rows) == 2120, "cohort")
    gold = np.array([t[2] for t in cohort])
    groups = [text_id(text_key(r["text"],"nfc_lower")) for r in rows]
    raw = {s:{} for s in SEEDS}
    for rel,digest in b["prediction_sha256"].items():
        path = ROOT/rel
        r = read_json(path.parent/"result.json")
        arr = read_predictions(path,digest,cohort)
        close(confusion_matrix(gold,arr.argmax(1)), r["primary_dev"]["confusion_matrix"])
        raw[r["seed"]][r["arm"]] = arr

    arms, random_scores, decisions = {}, {}, {}
    for s in SEEDS:
        ref = b["by_seed"][str(s)]
        temps = ref["temperatures"]
        probs = {k:temp_scale(p, temps[k]) for k,p in raw[s].items()}
        probs["full_fusion"] = .5*(probs[LINEAR]+probs[LARGE])
        for gate,budget in [(LINEAR,10),(LINEAR,20),(LINEAR,30),(PAC,20)]:
            k = f"{gate}_{budget}"
            tau = ref["thresholds"][k]
            mask = shannon_entropy(raw[s][gate]) >= tau
            for method in (["soft","replace"] if budget==20 else ["soft"]):
                name = k+"_"+method
                out = probs[gate].copy()
                out[mask] = (probs[LARGE][mask] if method == "replace" else
                             .5*(probs[gate][mask]+probs[LARGE][mask]))
                probs[name] = out
                check(transitions(gold,probs[gate],out,mask) == ref["changes"][name], name)
        probs[RANDOM], rate = apply_controlled_online_cascade(
            raw[s][LINEAR],raw[s][LARGE],"bernoulli",.2,"soft_allcal",
            temps[LINEAR],temps[LARGE],random_seed=20000+s)
        check(set(probs) == set(ref["scores"]) | {RANDOM}, "arms")
        for name,p in probs.items():
            scores = dict(extended_metrics(gold,p),entropy_aurc=entropy_aurc(gold,p))
            if name == RANDOM:
                random_scores[s] = dict(scores,rate=rate)
            else:
                for m,v in scores.items():
                    close(v,ref["scores"][name][m])
            arms.setdefault(name,{})[s] = p
        decisions[s] = {}
        for name in [PAC,LINEAR,HARD,LARGE]:
            before = probs[name].argmax(1) == gold
            after = probs[SOFT].argmax(1) == gold
            decisions[s][name] = dict(fixed=int((~before & after).sum()),harmed=int((before & ~after).sum()),
                net_by_class=[int(((after & (gold==i)).sum()-(before & (gold==i)).sum())) for i in range(3)])
    contrasts = {}
    for name in [PAC, LINEAR, HARD, LARGE, RANDOM, "full_fusion", PAC+"_20_soft"]:
        t = paired_cluster_bootstrap_4metrics(gold,groups,arms[SOFT],arms[name],NBOOT,RNG)
        contrasts[name] = t
        print(name, t["mean_delta_macro_f1"],t["ci95_macro_f1"],flush=True)
    return dict(n_groups=len(set(groups)), dev_sha256=sha256(f), rng_seed=RNG, replicates=NBOOT,
                candidate=SOFT, random_control=random_scores, versus=contrasts, paired_changes=decisions)


def main():
    a,b = read_json(TRANSFER), read_json(REVIEW)
    runs = check_runs(a,b)
    analysis, csv_text = transfer(a)
    with threadpool_limits(limits=1):
        pairs = contrasts(b)
    result = dict(scope="DEV only. Conditional on fixed fits, temperatures and routing; no selection correction.",
                  source_sha256={p.name:sha256(p) for p in [Path(__file__), TRANSFER, REVIEW,
                  ROOT/"tools/review_bootstrap.py"]},seeds=SEEDS,runs=runs,
                  error_order=["clean_false_alarm","harmful_as_clean","off_hate_swap","total"],
                  transfer=analysis, cascade=pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    store_immutable(OUT/"confusion_by_seed.csv",csv_text.encode("utf-8-sig"))
    store_immutable(OUT/"audit.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
