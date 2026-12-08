"""Nine-run full-data benchmark: immutable preparation and gated supervision."""
from __future__ import annotations

import argparse
import ctypes
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reference_calibration import master_config as g1_master, verify_lock as g1_lock
from src.full_data_benchmark import (MASTER, code_hashes, environment, load_inputs, master_config, offline_env,
    resolved, run_folder, verify_lock)
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, clone_file, read_json, sha256, write_json
from src.train_full import atomic_save
from src.vicorpreviews_data import read_native_views
from transformers import AutoTokenizer
from tools.run_reference_calibration import active_workers, live_guard, nested_equal, now, probability_diagnostics, resources


def input_key(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def encode_rows(rows, tokenizer):
    texts = [r["text"] for r in rows]
    full = tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
    lengths = [len(v) for v in full]
    encoded = tokenizer(texts, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
    values = {k: encoded[k].long() for k in ("input_ids", "attention_mask")}
    values["main_labels"] = torch.tensor([r["main_label"] for r in rows], dtype=torch.long)
    keys = {input_key(ids[mask.bool()].tolist()) for ids, mask in zip(values["input_ids"], values["attention_mask"])}
    census = {"rows": len(rows), "mean_full_token_length": statistics.mean(lengths),
              "max_full_token_length": max(lengths), "truncated_rows": sum(n > 256 for n in lengths),
              "mean_retained_token_ratio": statistics.mean(min(n,256)/max(n,1) for n in lengths),
              "duplicate_input_rows": len(rows)-len(keys)}
    return values, keys, census


def prepare(c):
    out, data = ROOT/c["output_dir"], ROOT/c["data_dir"]
    if (out/"suite_lock.json").exists():
        verify_lock(c)
        print("Existing benchmark lock verified")
        return
    if data.exists():
        raise FileExistsError("Partial preparation exists; inspect rather than overwrite")
    available = resources(c)
    old_lock = g1_lock(g1_master())
    source_path = ROOT/c["source_bundle"]
    original = read_json(source_path)
    if original["test_loaded"] or set(original["splits"]) != {"train","dev"}:
        raise ValueError("Only guarded train/dev permitted")
    inputs = dict(old_lock["input_sha256"])
    base = read_json(ROOT/c["reference_config"])
    native_config = read_json(ROOT/base["reference_config"])
    views, _, _ = read_native_views(native_config)
    entries = {}
    for split, entry in original["splits"].items():
        expected = [{k:r[k] for k in ("row_id","group_id","main_label")} for r in views[split]]
        if expected != entry["rows"]:
            raise ValueError("Native rows differ from reference cohort")
        source = ROOT/entry["path"]
        if sha256(source) != entry["sha256"]:
            raise ValueError("Source tensor changed")
        clone = clone_file(source, data/"phobert"/f"{split}.pt", ROOT)
        entries[split] = {"path":clone["path"],"sha256":clone["sha256"],"rows":entry["rows"]}
        inputs[str(source)] = entry["sha256"]
        inputs[str(ROOT/clone["path"])] = clone["sha256"]
        source_view = ROOT/native_config["data_dir"]/f"{split}.jsonl"
        copied = clone_file(source_view, data/"views"/f"{split}.jsonl", ROOT)
        inputs[str(source_view)] = copied["sha256"]
        inputs[str(ROOT/copied["path"])] = copied["sha256"]
    phobert_bundle = data/"phobert"/"bundle.json"
    write_json(phobert_bundle, {"splits":entries,"test_loaded":False,"source_bundle_sha256":sha256(source_path)})
    for arm in ("phobert_linear","phobert_pac"):
        v, ds = load_inputs(c,arm)
        if ([len(v[s]) for s in ("train","dev")] != [16913,2120]
                or torch.bincount(ds["train"].values["main_labels"],minlength=3).tolist() != [10326,3331,3256]):
            raise ValueError("Changed class/cohort counts")
    model_dir = ROOT/c["model_dir"]
    for name in ("config.json","model.safetensors","tokenizer.json","tokenizer_config.json","sentencepiece.bpe.model","README.md"):
        inputs[str(model_dir/name)] = sha256(model_dir/name)
    tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True,trust_remote_code=False)
    tensors, keys, census = {}, {}, {}
    for split, rows in views.items():
        print(f"Encoding XLM-R {split}: {len(rows)}",flush=True)
        values, keys[split], census[split] = encode_rows(rows,tokenizer)
        path = data/"xlmr"/f"{split}.pt"
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic_save(values,path)
        tensors[split] = {"path":str(path.relative_to(ROOT)),"sha256":sha256(path),"rows":entries[split]["rows"]}
        inputs[str(path)] = sha256(path)
    # The only protected-test access: text hashes, no label parsing or inference.
    receipt_path = ROOT/"audits/vicorpreviews_20261011/source_manifest.json"
    receipt = read_json(receipt_path)
    test_entry = receipt["files"]["test"]
    test_path = ROOT/test_entry["path"]
    if sha256(test_path) != test_entry["sha256"]:
        raise ValueError("Protected snapshot identity changed")
    protected, n = set(), 0
    with test_path.open(encoding="utf-8-sig",newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header.count("review") != 1:
            raise ValueError("Missing unique protected text field")
        column = header.index("review")
        for cells in reader:
            protected.add(input_key(tokenizer.encode(cells[column],max_length=256,truncation=True)))
            n += 1
    overlaps = {"train_dev":len(keys["train"] & keys["dev"]),
                "train_test":len(keys["train"] & protected),"dev_test":len(keys["dev"] & protected)}
    audit = {"census":census,"tokenized_input_overlap":overlaps,
             "test_text_hashing_only":True,"test_labels_used":False,"test_model_inference":False,
             "protected_rows_hashed":n,"test_loaded":False,
             "tokenizer_class":type(tokenizer).__name__,"rows_identical_across_arms":True}
    write_json(out/"preparation.json",audit)
    if overlaps["train_dev"] or overlaps["train_test"]:
        raise ValueError("New tokenizer protected collision: suite BLOCKED, no silent row filtering")
    xlmr_bundle = data/"xlmr"/"bundle.json"
    write_json(xlmr_bundle,{"splits":tensors,"test_loaded":False,"audit":audit})
    load_inputs(c,"xlmr_large_linear")
    for p in (MASTER,ROOT/c["protocol"],ROOT/c["reference_config"],source_path,
              phobert_bundle,xlmr_bundle,receipt_path,test_path,out/"preparation.json",
              ROOT/"experiments/reference_calibration_v1/suite_lock.json"):
        inputs[str(p)] = sha256(p)
    runtime = {"gpu":torch.cuda.get_device_name(),"driver":subprocess.check_output(
        ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip()}
    write_json(out/"suite_lock.json",{"master":c,"input_sha256":inputs,"code_sha256":code_hashes(),
        "environment":environment(),"runtime_at_preparation":runtime,"resources":available,
        "created_at":now(),"test_loaded":False,"test_text_hashing_only":True})
    verify_lock(c)
    print(json.dumps({"prepared":True,"rows":[16913,2120],"resources":available,"audit":audit}),flush=True)


def validate_run(c, arm, seed, smoke=False, probe="primary"):
    folder = run_folder(c, arm, seed, smoke, probe)
    result, meta = read_json(folder/"result.json"), read_json(folder/"metadata.json")
    expected = {"master_sha256": sha256(MASTER), "lock_sha256": sha256(ROOT/c["output_dir"]/"suite_lock.json"),
        "code_sha256": code_hashes(), "arm": arm, "seed": seed, "smoke_only": smoke, "probe": probe, "test_loaded": False}
    if any(result.get(k) != v or meta.get(k) != v for k, v in expected.items()):
        raise ValueError("benchmark run identity differs")
    base = resolved(c, arm, smoke)
    rt = meta["runtime"]
    if (meta["config"] != base or meta["environment"] != environment() or meta["auxiliary_supervision_used"]
            or rt["attention_implementation"] != "eager" or not rt["strict_deterministic"] or rt["warn_only"]
            or rt["matmul_tf32"] or rt["cudnn_tf32"] or rt["cudnn_benchmark"]
            or rt["cublas_workspace"] != ":4096:8" or meta["decoder"] != "argmax"):
        raise ValueError("Run recipe/runtime differs")
    history = read_json(folder/"history.json")
    if ([h["epoch"] for h in history] != list(range(1, base["epochs"]+1))
            or result["epochs_completed"] != base["epochs"]
            or result["updates_completed"] != base["epochs"]*meta["updates_per_epoch"]):
        raise ValueError("Run epoch budget incomplete")
    best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
    if best["epoch"] != result["best_epoch"] or best["primary_dev"] != result["primary_dev"]:
        raise ValueError("Earliest-best selection differs")
    for p, key in ((folder/f'selected_epoch{result["best_epoch"]}.pt', "selected_model_sha256"),
                   (folder/"dev_predictions.jsonl", "dev_predictions_sha256")):
        if sha256(p) != result[key]:
            raise ValueError("Selected benchmark artifact changed")
    records = [json.loads(line) for line in (folder/"dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    calibration = probability_diagnostics(records)
    views, _ = load_inputs(c, arm, smoke)
    pred = align_predictions(records, views["dev"])
    score = metrics([r["main_label"] for r in views["dev"]], pred)
    if score["confusion_matrix"] != result["primary_dev"]["confusion_matrix"] or abs(score["macro_f1"]-result["primary_dev"]["macro_f1"]) > 1e-12:
        raise ValueError("Saved metrics do not reproduce")
    if arm == "phobert_pac":
        flat = read_json(run_folder(c, "phobert_linear", seed, smoke)/"metadata.json")
        for key in ("initial_encoder_sha256", "initial_rng_sha256", "first64_train_order_sha256", "rows", "runtime", "class_counts_train_only"):
            if meta[key] != flat[key]:
                raise ValueError(f"Paired benchmark initialization/runtime differs: {key}")
    return dict(result, calibration=calibration)


def exact_probe(c, arm, other):
    left = run_folder(c, arm, 42, True)
    right = run_folder(c, arm, 42, True, other)
    a = torch.load(left/"last_checkpoint.pt", map_location="cpu", weights_only=True)
    b = torch.load(right/"last_checkpoint.pt", map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "update", "epoch", "next_batch", "best", "best_epoch", "losses"):
        nested_equal(a[key], b[key])
    if len(a["history"]) != len(b["history"]):
        raise ValueError("Probe history length differs")
    for x, y in zip(a["history"], b["history"]):
        nested_equal({k: v for k, v in x.items() if k != "elapsed_seconds"}, {k: v for k, v in y.items() if k != "elapsed_seconds"})
    if (left/"dev_predictions.jsonl").read_bytes() != (right/"dev_predictions.jsonl").read_bytes():
        raise ValueError("Fresh/recovered predictions differ")
    if read_json(left/"result.json")["selected_model_state_sha256"] != read_json(right/"result.json")["selected_model_state_sha256"]:
        raise ValueError("Fresh/recovered selected model differs")


def summarize(c, results, smoke):
    summary = {}
    for arm in c["arms"]:
        selected = [r for r in results if r["arm"] == arm]
        values = [r["primary_dev"]["macro_f1"] for r in selected]
        summary[arm] = {"n": len(values), "mean_macro_f1": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values)>1 else None,
            "by_seed": {str(r["seed"]): r for r in selected}}
    total = 3 if smoke else 9
    data = {"complete": len(results)==total, "completed_runs": len(results), "total_runs": total,
        "smoke_only": smoke, "test_loaded": False, "summary": summary, "updated_at": now(),
        "interpretation": "Dev only; adapted PAC head control and fixed-recipe backbone system comparison; historical G1 unmatched"}
    if not smoke and data["complete"]:
        data["contrasts_vs_phobert_linear"] = {}
        for arm in c["arms"][1:]:
            deltas, recalls = [], [[],[],[]]
            for seed in c["seeds"]:
                a,b = [summary[k]["by_seed"][str(seed)]["primary_dev"] for k in (arm,"phobert_linear")]
                deltas.append(a["macro_f1"]-b["macro_f1"])
                for i in range(3):
                    recalls[i].append(a["per_class"][i]["recall"]-b["per_class"][i]["recall"])
            checks = {"macro_gain":statistics.mean(deltas)>=.005,"wins":sum(v>0 for v in deltas)>=2,
                      "off_recall":statistics.mean(recalls[1])>=-.01,
                      "hate_recall":statistics.mean(recalls[2])>=-.01,
                      "clean_fpr":-statistics.mean(recalls[0])<=.005}
            data["contrasts_vs_phobert_linear"][arm] = {"by_seed":dict(zip(map(str,c["seeds"]),deltas)),
                "mean_delta":statistics.mean(deltas),"checks":checks,"passed":all(checks.values()),
                "not_significance":True}
    write_json(ROOT/c["smoke_output_dir" if smoke else "output_dir"]/"suite_summary.json", data)


def queue(c, smoke=False):
    verify_lock(c)
    out, dest = ROOT/c["output_dir"], ROOT/c["smoke_output_dir" if smoke else "output_dir"]
    if not smoke:
        proof = read_json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes() or proof["lock_sha256"] != sha256(out/"suite_lock.json"):
            raise ValueError("Matching fresh-process/recovery smoke required")
    guard = out/"active_queue.lock"
    if live_guard(guard) or active_workers():
        raise RuntimeError("Another journal worker/queue is active")
    guard.unlink(missing_ok=True)
    with guard.open("x") as f:
        json.dump({"pid": os.getpid(), "create_time": psutil.Process().create_time()}, f)
    ledger_path = out/"budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"charged_seconds": 0., "smoke_seconds": 0., "slots": [], "attempts": [], "active": None}
    if ledger["active"]:
        charged = ledger["active"]["seconds"]+30
        ledger["charged_seconds"] += charged
        if ledger["active"]["smoke"]:
            ledger["smoke_seconds"] += charged
        ledger["attempts"].append(dict(ledger["active"], state="interrupted"))
        ledger["active"] = None
        write_json(ledger_path, ledger)
    state, child, awake, results = {"state": "starting", "pid": os.getpid(), "smoke_only": smoke, "test_loaded": False}, None, False, []

    def update(**values):
        state.update(values, updated_at=now())
        write_json(dest/"queue_state.json", state)

    def worker(arm, seed, probe="primary", stop=False):
        nonlocal child
        verify_lock(c)
        if (out/"STOP_REQUESTED").exists():
            return 75
        resources(c)
        remaining = min(c["max_attempt_seconds"], c["max_worker_seconds"]-ledger["charged_seconds"])
        if smoke:
            remaining = min(remaining, c["max_smoke_worker_seconds"]-ledger["smoke_seconds"])
        if remaining <= 0:
            raise RuntimeError("benchmark cumulative worker budget exhausted")
        slot = f"{arm}:{seed}"
        if not smoke and slot not in ledger["slots"]:
            if len(ledger["slots"]) >= c["max_full_runs"]:
                raise RuntimeError("Nine full slots exhausted")
            ledger["slots"].append(slot)
        folder = run_folder(c, arm, seed, smoke, probe)
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "src.train_full_data_benchmark", "--arm", arm, "--seed", str(seed),
               "--probe", probe, "--max-seconds", str(remaining)]
        if smoke:
            cmd.append("--smoke")
        if stop:
            cmd.extend(["--stop-after-update", "1"])
        ledger["active"] = {"slot": slot, "smoke": smoke, "probe": probe, "seconds": 0., "started_at": now()}
        write_json(ledger_path, ledger)
        start = time.monotonic()
        with (folder/"console.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            update(state="running", current={"arm":arm,"seed":seed,"probe":probe}, child_pid=child.pid)
            while child.poll() is None:
                ledger["active"]["seconds"] = time.monotonic()-start
                write_json(ledger_path, ledger)
                if ledger["active"]["seconds"] > remaining+180:
                    raise RuntimeError("benchmark worker exceeded checkpoint grace period")
                time.sleep(5)
            code, child = child.returncode, None
        spent = time.monotonic()-start
        ledger["charged_seconds"] += spent
        if smoke:
            ledger["smoke_seconds"] += spent
        ledger["attempts"].append(dict(ledger["active"], seconds=spent, returncode=code))
        ledger["active"] = None
        write_json(ledger_path, ledger)
        if code not in (0,75):
            raise RuntimeError(f"benchmark worker failed ({code}): {folder/'console.log'}")
        return code

    try:
        if os.name=="nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Cannot inhibit sleep during benchmark")
        summarize(c, results, smoke)
        for seed in ([42] if smoke else c["seeds"]):
            for arm in c["arms"]:
                update(state="validating_inputs", current={"arm":arm,"seed":seed,"probe":"primary"}, child_pid=None)
                if not (run_folder(c,arm,seed,smoke)/"result.json").exists() and worker(arm,seed)==75:
                    update(state="paused", child_pid=None)
                    return
                result = validate_run(c,arm,seed,smoke)
                results.append(result)
                summarize(c,results,smoke)
                if smoke:
                    for probe in ("repeat","recovery"):
                        folder = run_folder(c,arm,seed,True,probe)
                        if not (folder/"result.json").exists():
                            if probe=="recovery" and not (folder/"last_checkpoint.pt").exists():
                                if worker(arm,seed,probe,True)!=75:
                                    raise ValueError("Recovery did not checkpoint-pause")
                            if worker(arm,seed,probe)==75:
                                update(state="paused",child_pid=None)
                                return
                        validate_run(c,arm,seed,True,probe)
                        exact_probe(c,arm,probe)
                update(completed_runs=len(results),child_pid=None)
        verify_lock(c)
        if smoke:
            if ledger["smoke_seconds"] > c["max_smoke_worker_seconds"]:
                raise RuntimeError("Smoke budget exceeded; do not launch full queue")
            write_json(dest/"verified_smoke.json", {"passed":True,"code_sha256":code_hashes(),
                "lock_sha256":sha256(out/"suite_lock.json"),"fresh_process_repeat_exact_all_arms":True,
                "interrupted_resume_exact_all_arms":True,"smoke_worker_seconds":ledger["smoke_seconds"],
                "peak_cuda_allocated_gib":max(r["peak_cuda_allocated_gib"] for r in results),
                "primary_run_seconds":{r["arm"]:r["elapsed_seconds"] for r in results},"test_loaded":False,"created_at":now()})
        update(state="complete",current=None,child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            (out/"STOP_REQUESTED").touch()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process=psutil.Process(child.pid)
                for sub in process.children(recursive=True):
                    sub.terminate()
                process.terminate()
                child.wait(timeout=30)
        if ledger["active"]:
            spent=ledger["active"]["seconds"]
            ledger["charged_seconds"]+=spent
            if smoke:
                ledger["smoke_seconds"]+=spent
            ledger["attempts"].append(dict(ledger["active"],state="failed",error=str(error)))
            ledger["active"]=None
            write_json(ledger_path,ledger)
        update(state="failed",error=str(error),child_pid=None)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","smoke","full","launch","resume","pause","status"])
    a=p.parse_args()
    c=master_config()
    out=ROOT/c["output_dir"]
    if a.action=="prepare":
        prepare(c)
    elif a.action=="pause":
        (out/"STOP_REQUESTED").touch()
        print("Pause requested; wait for state=paused before shutdown")
    elif a.action=="status":
        state=read_json(out/"queue_state.json") if (out/"queue_state.json").exists() else {"state":"not_started"}
        state["supervisor_alive"]=live_guard(out/"active_queue.lock")
        if state.get("current"):
            v=state["current"]
            path=run_folder(c,v["arm"],v["seed"])/"progress.json"
            if path.exists():
                state["progress"]=read_json(path)
        if (out/"suite_summary.json").exists():
            s=read_json(out/"suite_summary.json")
            state.update(completed_runs=s["completed_runs"],total_runs=s["total_runs"])
        print(json.dumps(state,indent=2))
    elif a.action in ("launch","resume"):
        verify_lock(c)
        if live_guard(out/"active_queue.lock") or active_workers():
            raise RuntimeError("Another queue/worker is active")
        proof=read_json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"]!=code_hashes():
            raise ValueError("Matching benchmark smoke required")
        if a.action=="resume":
            (out/"STOP_REQUESTED").unlink(missing_ok=True)
        if (out/"STOP_REQUESTED").exists():
            raise RuntimeError("Paused; explicit resume required")
        with (out/"supervisor.log").open("a",encoding="utf-8") as log:
            child=subprocess.Popen([sys.executable,"-u","-m","tools.run_full_data_benchmark","full"],cwd=ROOT,env=offline_env(),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        write_json(out/"launcher.json",{"pid":child.pid,"created_at":now()})
        print(json.dumps({"launched_pid":child.pid,"log":str(out/"supervisor.log")}))
    else:
        queue(c,a.action=="smoke")


if __name__=="__main__":
    main()
