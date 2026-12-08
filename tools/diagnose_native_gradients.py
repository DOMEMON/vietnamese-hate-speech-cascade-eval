"""Bounded, resumable train-only gradient diagnostics; never updates model weights."""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import JournalPAC, masked_ce, symmetric_kl
from src.train import autocast
from src.train_vicorpreviews import model_fingerprint
from src.vicorpreviews_data import select_tensors, validate_config
from tools.audit_common import ROOT, read_json, sha256, within, write_json
from tools.prepare_content_controls import immutable_json

CONFIG = ROOT / "configs/native_gradient_probe_v1.json"
TERMS = ("main", "main_cb", "span_w1", "span_w10", "rdrop")
PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "psutil")


def now():
    return datetime.now(timezone.utc).isoformat()


def rank(value, seed):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def availability(labels):
    if labels.eq(1).any():
        return "positive"
    return "empty" if labels.eq(0).any() else "unavailable"


def make_panels(rows, spans, size, seed):
    if len(rows) != len(spans) or any(r["source_split"] != "train" for r in rows):
        raise ValueError("Panels require aligned training rows only")
    if len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate row IDs")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["group_id"]].append(i)
    representatives = {g: min(ids, key=lambda i: rank(rows[i]["row_id"], seed))
                       for g, ids in groups.items()}
    ordered = sorted(groups, key=lambda g: rank(g, seed))
    first_groups = set(ordered[:size])
    distribution = [representatives[g] for g in ordered[:size]]
    strata = defaultdict(list)
    for group in ordered[size:]:
        i = representatives[group]
        strata[f'{rows[i]["main_label"]}/{availability(spans[i])}'].append(i)
    diagnostic = []
    for j in range(max(map(len, strata.values()), default=0)):
        for key in sorted(strata):
            if j < len(strata[key]) and len(diagnostic) < size:
                diagnostic.append(strata[key][j])
        if len(diagnostic) == size:
            break
    if not distribution or not diagnostic or first_groups & {rows[i]["group_id"] for i in diagnostic}:
        raise ValueError("Insufficient group-disjoint training panels")
    return {"distribution": distribution, "diagnostic": diagnostic}


def train_inputs(config):
    folder = within(ROOT, ROOT / config["data_dir"])
    manifest = read_json(folder / "manifest.json")
    bundle = read_json(folder / "bundle.json")
    if manifest["test_loaded"] or bundle["test_loaded"] or set(manifest["files"]) != {"train", "dev"}:
        raise ValueError("Unexpected native preparation scope")
    paths = {"rows": folder / "train.jsonl", "tensors": folder / "tensors/train.pt"}
    for kind, entry in (("rows", manifest["files"]["train"]), ("tensors", bundle["tensors"]["train"])):
        if ((ROOT / entry["path"]).resolve() != paths[kind].resolve()
                or sha256(paths[kind]) != entry["sha256"]):
            raise ValueError("Frozen training file changed or redirected")
    rows = [json.loads(line) for line in paths["rows"].read_text(encoding="utf-8").splitlines()]
    if len(rows) != 16913 or any(r["source_split"] != "train" for r in rows):
        raise ValueError("Unexpected native training membership")
    full = torch.load(paths["tensors"], map_location="cpu", weights_only=True)
    values = select_tensors(full, bundle["row_ids"]["train"], rows)
    return rows, values, [*paths.values(), folder / "manifest.json", folder / "bundle.json"]


def panel_stats(indices, rows, values):
    lengths = values["attention_mask"][indices].sum(1).tolist()
    return {"rows": len(indices), "groups": len({rows[i]["group_id"] for i in indices}),
            "class_counts": dict(Counter(str(rows[i]["main_label"]) for i in indices)),
            "class_availability": dict(Counter(f'{rows[i]["main_label"]}/{availability(values["span_labels"][i])}' for i in indices)),
            "length_min": min(lengths), "length_mean": statistics.mean(lengths), "length_max": max(lengths)}


def prepare():
    config = read_json(CONFIG)
    if (config["test_evaluation_allowed"] or config["optimizer_steps_allowed"] != 0
            or config["arms"] != ["m0", "ms"] or config["seeds"] != [42, 2024, 3407]
            or config["rows_per_panel"] > 128 or config["batch_size"] != 2
            or config["accumulation_steps"] != 8 or config["max_gpu_seconds_including_smoke"] > 14400):
        raise ValueError("Probe exceeds declared scope")
    rows, values, files = train_inputs(config)
    panels = make_panels(rows, values["span_labels"], config["rows_per_panel"], config["panel_seed"])
    history = within(ROOT, ROOT / config["historical_dir"])
    runs = []
    for seed in config["seeds"]:
        for arm in config["arms"]:
            folder = history / arm / f"multitask_seed{seed}"
            cfg_path = history / "resolved_configs" / f"{arm}.json"
            cfg = read_json(cfg_path)
            validate_config(cfg)
            meta, result = read_json(folder / "metadata.json"), read_json(folder / "result.json")
            if (meta["config_sha256"] != sha256(cfg_path) or meta["test_loaded"] or result["test_loaded"]
                    or result["smoke_only"] or meta["seed"] != seed or result["seed"] != seed
                    or result["native_arm"] != arm or meta["config"] != cfg
                    or meta["data_manifest_sha256"] != sha256(ROOT / cfg["data_dir"] / "manifest.json")
                    or meta["native_bundle_sha256"] != sha256(ROOT / cfg["native_bundle"])):
                raise ValueError("Historical metadata contract changed")
            for name, digest in meta["code_sha256"].items():
                if sha256(ROOT / name) != digest:
                    raise ValueError(f"Frozen code changed: {name}")
                files.append(ROOT / name)
            weights = folder / "best_model.pt"
            if sha256(weights) != result["selected_model_sha256"]:
                raise ValueError("Historical checkpoint changed")
            files.extend([weights, cfg_path, folder / "metadata.json", folder / "result.json"])
            runs.append({"arm": arm, "seed": seed, "folder": str(folder.relative_to(ROOT)),
                         "config": str(cfg_path.relative_to(ROOT)), "best_epoch": result["best_epoch"],
                         "drw_reached": result["best_epoch"] >= cfg["drw_start_epoch"]})
    files.extend([CONFIG, ROOT / config["protocol"], Path(__file__), ROOT / "tests/test_native_gradient_probe.py"])
    environment = {name: importlib.metadata.version(name) for name in PACKAGES}
    counts = torch.bincount(values["main_labels"], minlength=3).tolist()
    lock = {"config": config, "input_sha256": {str(p.resolve()): sha256(p) for p in sorted(set(files))},
            "environment": environment, "runs": runs, "class_counts_train_only": counts,
            "panels": {name: [{"row_id": rows[i]["row_id"], "group_id": rows[i]["group_id"],
                                "class": rows[i]["main_label"], "availability": availability(values["span_labels"][i]),
                                "tokens": int(values["attention_mask"][i].sum()),
                                "positive_span_tokens": int(values["span_labels"][i].eq(1).sum()),
                                "valid_span_tokens": int(values["span_labels"][i].ne(-100).sum())}
                               for i in indices] for name, indices in panels.items()},
            "population": panel_stats(list(range(len(rows))), rows, values),
            "panel_stats": {name: panel_stats(ids, rows, values) for name, ids in panels.items()},
            "test_loaded": False, "dev_examples_loaded": False, "optimizer_steps": 0}
    out = within(ROOT, ROOT / config["output_dir"])
    immutable_json(out / "probe_lock.json", lock)
    print(json.dumps({"prepared": True, "checkpoints": len(runs), "panels": lock["panel_stats"]}), flush=True)


def verify_lock(lock):
    if {name: importlib.metadata.version(name) for name in PACKAGES} != lock["environment"]:
        raise ValueError("Probe environment changed")
    for name, digest in lock["input_sha256"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Locked input changed: {name}")


def loss_terms(first, second, batch, cb_weights):
    def pair(task, gold, weights=None):
        return 0.5 * (masked_ce(first[task], batch[gold], weights)
                      + masked_ce(second[task], batch[gold], weights))
    return {"main": pair("main", "main_labels"),
            "main_cb": pair("main", "main_labels", cb_weights),
            "span_w1": pair("spans", "span_labels"),
            "span_w10": pair("spans", "span_labels", cb_weights.new_tensor([1.0, 10.0])),
            "rdrop": symmetric_kl(first["main"], second["main"])}


def gradient_vectors(losses, parameters):
    vectors, missing = {}, {}
    for i, name in enumerate(TERMS):
        gradients = torch.autograd.grad(losses[name], parameters, retain_graph=i < len(TERMS) - 1, allow_unused=True)
        missing[name] = sum(g is None for g in gradients)
        vectors[name] = torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().reshape(-1)
                                   for p, g in zip(parameters, gradients)])
        if not torch.isfinite(vectors[name]).all():
            raise FloatingPointError(f"Nonfinite gradient: {name}")
    return vectors, missing


def vector_stats(vectors):
    norms = {k: float(v.norm()) for k, v in vectors.items()}

    def cosine(a, b):
        denominator = a.norm() * b.norm()
        return None if float(denominator) == 0 else float((torch.dot(a, b) / denominator).clamp(-1, 1))

    cosines, ratios = {}, {}
    for main in ("main", "main_cb"):
        for span in ("span_w1", "span_w10"):
            key = f"{main}:{span}"
            cosines[key] = cosine(vectors[main], vectors[span])
            ratios[key] = None if norms[main] == 0 else 0.1 * norms[span] / norms[main]
            cosines[f"{main}+rdrop:{span}"] = cosine(vectors[main] + vectors["rdrop"], vectors[span])
        cosines[f"{main}:rdrop"] = cosine(vectors[main], vectors["rdrop"])
    return {"norms": norms, "span_norms_after_coefficient_0_1": {k: 0.1 * norms[k] for k in ("span_w1", "span_w10")},
            "cosines": cosines, "weighted_span_to_main_norm_ratio": ratios}


def accumulate(acc, vectors, scale):
    for name, vector in vectors.items():
        if name not in acc:
            acc[name] = vector.clone().mul_(scale)
        else:
            acc[name].add_(vector, alpha=scale)


def prediction_rows(first, batch, rows):
    predicted = first["spans"].argmax(-1).detach().cpu()
    gold = batch["span_labels"].cpu()
    classes = first["main"].argmax(-1).detach().cpu().tolist()
    records = []
    for i, row in enumerate(rows):
        valid = gold[i].ne(-100)
        p, g = predicted[i][valid].eq(1), gold[i][valid].eq(1)
        tp, npred, ngold = int((p & g).sum()), int(p.sum()), int(g.sum())
        known = bool(valid.any())
        records.append({"row_id": row["row_id"], "gold_class": row["main_label"], "predicted_class": classes[i],
                        "availability": availability(gold[i]), "valid_span_tokens": int(valid.sum()),
                        "predicted_positive_tokens": npred if known else None,
                        "gold_positive_tokens": ngold if known else None,
                        "span_precision": tp / npred if known and npred else None,
                        "span_recall": tp / ngold if known and ngold else None,
                        "span_f1": 2 * tp / (npred + ngold) if known and npred + ngold else None})
    return records


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker(smoke):
    config = read_json(CONFIG)
    out = ROOT / config["output_dir"]
    lock = read_json(out / "probe_lock.json")
    verify_lock(lock)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] / 1024**3 < config["min_free_gpu_gib"]:
        raise RuntimeError("CUDA/free memory gate failed")
    if shutil.disk_usage(ROOT).free / 1024**3 < config["min_free_disk_gib"]:
        raise RuntimeError("Disk gate failed")
    rows, values, _ = train_inputs(config)
    row_lookup = {r["row_id"]: i for i, r in enumerate(rows)}
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    destination = out / ("smoke" if smoke else "full")
    destination.mkdir(parents=True, exist_ok=True)
    runs = [r for r in lock["runs"] if not smoke or (r["arm"] == config["smoke_arm"] and r["seed"] == config["smoke_seed"])]
    lock_hash = sha256(out / "probe_lock.json")
    completed = 0
    total = len(runs) * len(config["modes"]) * sum(math.ceil(min(len(p), config["smoke_rows_per_panel"] if smoke else len(p)) /
                (config["batch_size"] * config["accumulation_steps"])) for p in lock["panels"].values())
    torch.cuda.reset_peak_memory_stats()
    for run in runs:
        cfg = read_json(ROOT / run["config"])
        set_seed(run["seed"])
        model = JournalPAC(cfg, "multitask")
        weights = ROOT / run["folder"] / "best_model.pt"
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        before = model_fingerprint(model)
        model.to(device)
        named_parameters = [(name, p) for name, p in model.encoder.named_parameters() if p.requires_grad]
        parameters = [p for _, p in named_parameters]
        parameter_schema = [{"name": name, "shape": list(p.shape), "dtype": str(p.dtype)} for name, p in named_parameters]
        counts = torch.tensor(lock["class_counts_train_only"], device=device, dtype=torch.float32)
        beta = cfg["cb_beta"]
        cb_weights = (1 - beta) / (1 - beta ** counts.clamp_min(1))
        cb_weights = cb_weights / cb_weights.mean()
        for mode in config["modes"]:
            model.train(mode == "dropout")
            for panel, members in lock["panels"].items():
                selected = members[:config["smoke_rows_per_panel"]] if smoke else members
                indices = [row_lookup[r["row_id"]] for r in selected]
                width = config["batch_size"] * config["accumulation_steps"]
                for start in range(0, len(indices), width):
                    window = start // width
                    path = destination / "windows" / f'{run["arm"]}_{run["seed"]}_{mode}_{panel}_{window:03}.json'
                    rng_seed = int(rank(f"{mode}/{panel}/{window}", config["panel_seed"])[:8], 16)
                    identity = {"lock_sha256": lock_hash, "arm": run["arm"], "seed": run["seed"], "mode": mode,
                                "panel": panel, "window": window, "rng_seed": rng_seed, "smoke_only": smoke}
                    if path.exists():
                        previous = read_json(path)
                        if previous["identity"] != identity or not previous["complete"]:
                            raise ValueError("Cannot resume a mismatched diagnostic window")
                        completed += 1
                        continue
                    set_seed(rng_seed)
                    ids = indices[start:start + width]
                    n_batches = math.ceil(len(ids) / config["batch_size"])
                    acc, micro = {}, []
                    started = time.monotonic()
                    for offset in range(0, len(ids), config["batch_size"]):
                        sample = ids[offset:offset + config["batch_size"]]
                        batch = {k: v[sample].to(device) for k, v in values.items()}
                        with autocast(cfg, device):
                            first = model(batch["input_ids"], batch["attention_mask"])
                            second = model(batch["input_ids"], batch["attention_mask"])
                            losses = loss_terms(first, second, batch, cb_weights)
                        if any(not torch.isfinite(loss) for loss in losses.values()):
                            raise FloatingPointError("Nonfinite diagnostic loss")
                        if mode == "eval" and (not torch.equal(first["main"], second["main"])
                                                or not torch.equal(first["spans"], second["spans"])
                                                or abs(float(losses["rdrop"].detach())) > 1e-5):
                            raise ValueError("Eval/dropout consistency gate failed")
                        predictions = prediction_rows(first, batch, [rows[i] for i in sample])
                        scalars = {k: float(v.detach()) for k, v in losses.items()}
                        vectors, missing = gradient_vectors(losses, parameters)
                        micro.append({"row_ids": [rows[i]["row_id"] for i in sample], "losses": scalars,
                                      "gradients": vector_stats(vectors), "missing_gradient_parameters": missing,
                                      "predictions": predictions})
                        accumulate(acc, vectors, 1.0 / n_batches)
                        del vectors, first, second, losses, batch
                    record = {"identity": identity, "checkpoint": run, "complete": True,
                              "microbatches": micro, "accumulated_gradients": vector_stats(acc),
                              "encoder_parameters": sum(p.numel() for p in parameters),
                              "elapsed_seconds": time.monotonic() - started,
                              "optimizer_steps": 0, "test_loaded": False, "dev_examples_loaded": False}
                    write_json(path, record)
                    del acc
                    completed += 1
                    progress = {"phase": "probing", "current": identity, "completed_windows": completed,
                                "total_windows": total, "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                                "last_window_seconds": record["elapsed_seconds"], "updated_at": now(),
                                "optimizer_steps": 0, "test_loaded": False}
                    write_json(out / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
                    if (out / "STOP_REQUESTED").exists():
                        raise RuntimeError("Stop requested; completed windows retained")
        if any(p.grad is not None for p in model.parameters()) or model_fingerprint(model) != before:
            raise ValueError("Read-only model invariant violated")
        write_json(destination / f'{run["arm"]}_{run["seed"]}_invariants.json',
                   {"lock_sha256": lock_hash, "model_state_sha256": before, "unchanged": True,
                    "parameter_grads_unset": True, "checkpoint": run, "encoder_parameter_order": parameter_schema})
        del model, parameters, named_parameters
        gc.collect()
        torch.cuda.empty_cache()
    verify_lock(lock)
    write_json(destination / "result.json", {"complete": True, "smoke_only": smoke, "lock_sha256": lock_hash,
               "completed_windows": completed, "total_windows": total, "checkpoints": len(runs),
               "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
               "test_loaded": False, "optimizer_steps": 0, "inputs_unchanged": True})


def summarize(out):
    folder = out / "full"
    groups = defaultdict(list)
    samples = defaultdict(list)
    micro_losses = defaultdict(list)
    for path in sorted((folder / "windows").glob("*.json")):
        record = read_json(path)
        ident = record["identity"]
        key = f'{ident["arm"]}/seed{ident["seed"]}/{ident["mode"]}/{ident["panel"]}'
        groups[key].append(record["accumulated_gradients"])
        for micro in record["microbatches"]:
            samples[key].extend(micro["predictions"])
            micro_losses[key].append(micro["losses"])
    summary = {}
    for key, records in groups.items():
        flat = defaultdict(list)
        for record in records:
            for category in ("norms", "cosines", "weighted_span_to_main_norm_ratio"):
                for metric, value in record[category].items():
                    if value is not None:
                        flat[f"{category}/{metric}"].append(value)
        summary[key] = {"windows": len(records), "metrics": {name: {
            "defined_windows": len(vals), "mean": statistics.mean(vals), "median": statistics.median(vals),
            "negative_fraction": sum(v < 0 for v in vals) / len(vals) if name.startswith("cosines/") else None}
            for name, vals in flat.items()}}
        summary[key]["mean_microbatch_losses"] = {name: statistics.mean(v[name] for v in micro_losses[key]) for name in TERMS}
        by_stratum = defaultdict(list)
        for row in samples[key]:
            by_stratum[f'{row["gold_class"]}/{row["availability"]}'].append(row)
        summary[key]["prediction_strata"] = {name: {
            "rows": len(items), "predicted_class_counts": dict(Counter(str(r["predicted_class"]) for r in items)),
            "known_span_rows": sum(r["predicted_positive_tokens"] is not None for r in items),
            "rows_predicting_span": sum((r["predicted_positive_tokens"] or 0) > 0 for r in items),
            "predicted_positive_tokens": sum(r["predicted_positive_tokens"] or 0 for r in items),
            "gold_positive_tokens": sum(r["gold_positive_tokens"] or 0 for r in items)} for name, items in by_stratum.items()}
    complete = (folder / "result.json").exists() and read_json(folder / "result.json")["complete"]
    write_json(out / "summary.json", {"complete": complete, "groups": summary, "test_loaded": False,
               "optimizer_steps": 0, "human_review": "pending", "interpretation": "Descriptive train-only probes, not causal evidence"})
    lines = ["# Native Gradient Probe", "", f"Complete: {complete}. Human review: pending.", "",
             "Accumulated gradients only; raw microbatch records remain in full/windows.",
             "Undefined cosines are excluded with denominators recorded in summary.json.",
             "M0 span gradients are counterfactual; no span supervision was used for M0.", "",
             "| Checkpoint / mode / panel | Windows | Main/span10 cosine | Span10*0.1 / main norm |",
             "|---|---:|---:|---:|"]
    for name, entry in summary.items():
        def mean(metric):
            item = entry["metrics"].get(metric)
            return f'{item["mean"]:.5f}' if item else "undefined"
        lines.append(f'| {name} | {entry["windows"]} | {mean("cosines/main:span_w10")} | {mean("weighted_span_to_main_norm_ratio/main:span_w10")} |')
    lines.extend(["", "No architecture decision or new training is triggered by this report.",
                  "Do not interpret positive/negative gradients as proof of semantic error causes."])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def supervise(smoke):
    config = read_json(CONFIG)
    out = ROOT / config["output_dir"]
    lock = read_json(out / "probe_lock.json")
    verify_lock(lock)
    lock_hash = sha256(out / "probe_lock.json")
    if not smoke:
        result = read_json(out / "smoke/result.json")
        if not result["complete"] or result["lock_sha256"] != lock_hash or not result["inputs_unchanged"]:
            raise ValueError("Matching real smoke is required")
    phase = "smoke" if smoke else "full"
    if (out / phase / "result.json").exists():
        result = read_json(out / phase / "result.json")
        if result["complete"] and result["lock_sha256"] == lock_hash:
            print(f"{phase} already complete; no repeat", flush=True)
            return
    guard = out / "active.lock"
    if guard.exists():
        if psutil.pid_exists(read_json(guard)["pid"]):
            raise RuntimeError("Probe supervisor already active or PID reused")
        state_path = out / "queue_state.json"
        old_child = read_json(state_path).get("child_pid") if state_path.exists() else None
        if old_child and psutil.pid_exists(old_child):
            raise RuntimeError("Previous probe worker still active or PID reused")
        guard.unlink()
    with guard.open("x") as stream:
        json.dump({"pid": os.getpid()}, stream)
    child, awake, entry = None, False, None
    ledger_path = out / "budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"attempts": []}
    state = {"state": "starting", "phase": phase, "pid": os.getpid(), "test_loaded": False, "optimizer_steps": 0}
    try:
        for old in ledger["attempts"]:
            if old.get("elapsed_seconds") is None:
                old["elapsed_seconds"] = max(0, time.time() - old["started_epoch"])
                old["status"] = "interrupted_conservative_wall_time_charge"
        used = sum(e["elapsed_seconds"] for e in ledger["attempts"])
        remaining = config["max_gpu_seconds_including_smoke"] - used
        if remaining <= 0:
            state["state"] = "partial_budget_exhausted"
            raise RuntimeError("Probe budget exhausted; no extra attempt permitted")
        if (out / "STOP_REQUESTED").exists():
            raise RuntimeError("Remove STOP_REQUESTED explicitly before resuming")
        if os.name == "nt" and config["prevent_sleep_while_running"]:
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Could not prevent idle sleep")
        entry = {"phase": phase, "started_epoch": time.time(), "started_at": now(), "elapsed_seconds": None,
                 "status": "running", "remaining_seconds_at_start": remaining, "lock_sha256": lock_hash}
        ledger["attempts"].append(entry)
        write_json(ledger_path, ledger)
        args = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker"]
        if smoke:
            args.append("--smoke")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1")
        with (out / f"{phase}_worker.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state.update(state="running", child_pid=child.pid, preventing_system_sleep=awake,
                         remaining_seconds_at_start=remaining, updated_at=now())
            write_json(out / "queue_state.json", state)
            try:
                code = child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait()
                state["state"] = "partial_budget_exhausted"
                raise RuntimeError("Four-hour cumulative deadline reached; partial windows retained")
            if code:
                raise RuntimeError(f"Probe worker failed ({code}); see {phase}_worker.log")
        entry["status"] = "complete"
        state["state"] = "complete"
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        if state["state"] != "partial_budget_exhausted":
            state["state"] = "failed"
        state["error"] = str(error)
        if entry is not None:
            entry["status"] = state["state"]
        raise
    finally:
        if entry is not None:
            entry["elapsed_seconds"] = max(0, time.time() - entry["started_epoch"])
        write_json(ledger_path, ledger)
        state.update(updated_at=now(), budget_seconds_used=sum(e["elapsed_seconds"] for e in ledger["attempts"]))
        write_json(out / "queue_state.json", state)
        summarize(out)
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--prepare", action="store_true")
    phases.add_argument("--worker", action="store_true")
    phases.add_argument("--report", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.worker:
        worker(args.smoke)
    elif args.report:
        summarize(ROOT / read_json(CONFIG)["output_dir"])
    else:
        supervise(args.smoke)


if __name__ == "__main__":
    main()
