"""P23: batch-one DEV latency for the fully calibrated systems, after all fits."""
import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
from pyvi import ViTokenizer
from transformers import AutoTokenizer

from src import full_data_benchmark as p16
from src import review_extension as ext
from tools.analyze_review_dev import LINEAR, PAC, LARGE
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    apply_controlled_online_cascade, shannon_entropy, temp_scale,
)
from tools.run_reference_calibration import active_workers, live_guard, resources

# (first model, 0 for single / 100 for full ensemble / DEV budget, decision)
SYSTEMS = {a: (a, 0, "single") for a in ext.ARMS}
SYSTEMS.update({f"{LINEAR}_{b}_soft": (LINEAR, b, "soft") for b in (10, 20, 30)})
SYSTEMS.update({f"{LINEAR}_20_replace": (LINEAR, 20, "replace"),
                f"{PAC}_20_soft": (PAC, 20, "soft"), "full_fusion": (LINEAR, 100, "soft")})
N, WARMUP, PASSES = 512, 16, 3


def online(predict, text, spec, fit):
    first, budget, rule = spec
    p = predict(first, text)
    escalate = budget == 100 or (budget != 0 and
        shannon_entropy(p)[0] >= fit["thresholds"][f"{first}_{budget}"])
    c1 = temp_scale(p, fit["temperatures"][first])
    if not escalate:
        return c1, False
    c2 = temp_scale(predict(LARGE, text), fit["temperatures"][LARGE])
    return (c2 if rule == "replace" else .5*(c1+c2)), True


def oracle(raw, spec, fit):
    first, budget, rule = spec
    p, t = raw[first], fit["temperatures"]
    if not budget:
        return temp_scale(p, t[first]), np.zeros(len(p), dtype=bool)
    cutoff = -1 if budget == 100 else fit["thresholds"][f"{first}_{budget}"]
    out, _ = apply_controlled_online_cascade(p, raw[LARGE], "entropy", cutoff,
                                             rule+"_allcal", t[first], t[LARGE])
    return out, shannon_entropy(p) >= cutoff


def load_models(c, old, seed, lock, report):
    models, tokenizers, digests, batched = {}, {}, {}, {}
    for arm in ext.ARMS:
        base = ext.resolved(c, arm)
        fresh = (arm, seed) in ext.PLAN
        folder = ext.run_folder(c, arm, seed) if fresh else p16.run_folder(old, arm, seed)
        run = read_json(folder/"result.json")
        weights = folder/f'selected_epoch{run["best_epoch"]}.pt'
        predictions = folder/"dev_predictions.jsonl"
        expected = run["selected_model_sha256"] if fresh else lock["prior_artifact_sha256"][str(weights.relative_to(ROOT))]
        digests[arm] = sha256(weights)
        if (digests[arm] != expected or run["test_loaded"] or run["smoke_only"]
                or run["seed"] != seed or run["arm"] != arm or run["epochs_completed"] != 5
                or sha256(predictions) != report["prediction_sha256"][str(predictions.relative_to(ROOT))]
                or (fresh and run["lock_sha256"] != report["lock_sha256"])):
            raise ValueError("Changed model or DEV probabilities")
        records = [json.loads(l) for l in predictions.read_text(encoding="utf-8").splitlines()]
        batched[arm] = {r["row_id"]:r["probabilities"] for r in records}
        model = p16.build_model(base, arm, seed)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        models[arm] = model.eval().to("cuda")
        tokenizers[arm] = AutoTokenizer.from_pretrained(
            base["model_name"], revision=base["model_revision"], local_files_only=True,
            use_fast=arm == LARGE, trust_remote_code=False)
    return models, tokenizers, digests, batched


def summary(ms):
    return {"mean_ms":float(np.mean(ms)), "median_ms":float(np.median(ms)),
            "p95_ms":float(np.percentile(ms,95)), "p99_ms":float(np.percentile(ms,99)),
            "serial_rows_per_second":float(1000/np.mean(ms))}


@torch.inference_mode()
def benchmark(c, old, rows, seed, lock, report):
    p16.configure_runtime(seed)
    models, toks, hashes, batched = load_models(c, old, seed, lock, report)
    fit = report["by_seed"][str(seed)]
    params = {a:sum(p.numel() for p in m.parameters()) for a,m in models.items()}

    def predict(arm, text):
        model_text = ViTokenizer.tokenize(text) if arm in (LINEAR,PAC) else text
        enc = toks[arm](model_text, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = models[arm](enc["input_ids"].cuda(), enc["attention_mask"].cuda())["main"]
        return y.float().softmax(-1).cpu().numpy().astype(np.float64)

    # Untimed batch-one oracle: never use these outputs inside the timed path.
    texts = [r["text"] for r in rows[WARMUP:]]
    raw = {a:np.vstack([predict(a,t) for t in texts]) for a in models}
    cached = {a:np.asarray([batched[a][r["row_id"]] for r in rows[WARMUP:]]) for a in models}
    target, parity, peak = {}, {}, defaultdict(int)
    for name,spec in SYSTEMS.items():
        target[name] = oracle(raw,spec,fit)
        out, calls = target[name]
        ref, ref_calls = oracle(cached,spec,fit)
        # Report batch-size drift separately from actual online decision parity.
        parity[name] = {"vs_saved_batch_decision_differences":int((out.argmax(1)!=ref.argmax(1)).sum()),
                        "vs_saved_batch_route_differences":int((calls!=ref_calls).sum()),
                        "max_abs_probability_drift":float(np.max(np.abs(out-ref)))}
        for row in rows[:WARMUP]:
            online(predict,row["text"],spec,fit)
    times = {k: np.empty((PASSES,N)) for k in SYSTEMS}
    names = list(SYSTEMS)
    for repeat in range(PASSES):
        for i,t in enumerate(texts):
            start_at = (i+repeat+ext.SEEDS.index(seed)) % len(names)
            for name in names[start_at:]+names[:start_at]:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter_ns()
                p, invoked = online(predict,t,SYSTEMS[name],fit)
                decision = p.argmax(1)[0]
                torch.cuda.synchronize()
                times[name][repeat,i] = (time.perf_counter_ns()-started)/1e6
                peak[name] = max(peak[name],torch.cuda.max_memory_allocated())
                expected, mask = target[name]
                if (invoked != mask[i] or decision != expected[i].argmax()
                        or not np.allclose(p[0],expected[i],atol=1e-6,rtol=0)):
                    raise ValueError(f"Online/oracle parity failed: {name}, seed {seed}, row index {i}")
    systems = {}
    for name,ms in times.items():
        first,budget,_ = SYSTEMS[name]
        mask = target[name][1]
        systems[name] = {**summary(ms), **parity[name], "online_oracle_mismatches":0,
                         "stage2_call_rate":float(mask.mean()),
                         "pass_mean_ms":ms.mean(axis=1).tolist(),
                         "stage2_called_ms":summary(ms[:,mask]) if mask.any() else None,
                         "no_stage2_ms":summary(ms[:,~mask]) if (~mask).any() else None,
                         "system_parameters":params[first]+(params[LARGE] if budget else 0),
                         "peak_allocated_bytes_all_four_models_resident":peak[name]}
    return {"systems":systems,"hashes":hashes,"runtime":p16.runtime_manifest(models[LINEAR])}


def main():
    c,old = ext.master_config(),p16.master_config()
    folder = ROOT/c["output_dir"]
    if live_guard(folder/"active_queue.lock") or active_workers():
        raise RuntimeError("Latency measurement requires an idle GPU; do not run during training")
    if not (folder/"queue_state.json").exists() or read_json(folder/"queue_state.json")["state"] != "complete":
        raise RuntimeError("Await all five paired seeds")
    resources(c)
    lock = ext.verify_lock(c)
    path = ROOT/"audits/review_dev_5seeds_20261214/analysis.json"
    report = read_json(path)
    if (report["seeds"] != ext.SEEDS or report["test_loaded"] or report["lock_sha256"] != sha256(folder/"suite_lock.json")
            or report["source_sha256"] != sha256(ROOT/"tools/analyze_review_dev.py")):
        raise ValueError("Run five-seed DEV analysis first")
    dev = ROOT/old["data_dir"]/"views/dev.jsonl"
    pinned = read_json(ROOT/old["output_dir"]/"suite_lock.json")["input_sha256"][str(dev)]
    if sha256(dev) != pinned:
        raise ValueError("Unexpected raw DEV source")
    rows = [json.loads(l) for l in dev.read_text(encoding="utf-8").splitlines()]
    rows.sort(key=lambda r: hashlib.sha256(r["row_id"].encode()).digest())
    if len(rows) != 2120 or len({r["row_id"] for r in rows}) != 2120:
        raise ValueError("Unexpected raw DEV cohort")
    out = ROOT/"audits/review_latency_20261214"
    for seed in ext.SEEDS:
        dst = out/f"seed{seed}.json"
        identity = dict(seed=seed,dev_sha256=pinned,selection="SHA256(row_id), first warmup then measured",
                        report_sha256=sha256(path),source_sha256=sha256(ROOT/"tools/benchmark_review_latency.py"),
                        rows=N,warmup=WARMUP,repeats=PASSES,padding=256,batch=1,test_loaded=False)
        if dst.exists():
            if read_json(dst)["identity"] != identity:
                raise ValueError("Existing timing differs")
            continue
        data = benchmark(c,old,rows[:N+WARMUP],seed,lock,report)
        write_json(dst,dict(identity=identity,**data))
        torch.cuda.empty_cache()
        print(f"Completed DEV timings for seed {seed}",flush=True)


if __name__ == "__main__":
    os.environ.update(p16.offline_env())
    main()
