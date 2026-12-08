"""One-shot recovery of a damaged runtime ledger; frozen training code is untouched."""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

from src.tapt import MASTER, code_hashes
from tools.audit_common import ROOT, read_json
from tools.run_tapt_v1 import validate_run, verify_lock


def durable_json(path, value):
    temporary = path.with_suffix(path.suffix + ".repair.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def conservative_charge(receipt_seconds, start_unix, last_activity_unix):
    if receipt_seconds < 0 or last_activity_unix < start_unix:
        raise ValueError("Invalid recovery time range")
    # Includes downtime between attempts, plus a safety margin for unsaved work.
    return math.ceil(max(receipt_seconds, last_activity_unix - start_unix) + 1800)


def assert_no_workers():
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            command = " ".join(process.info["cmdline"] or [])
            if ("python" in (process.info["name"] or "").lower()
                    and any(marker in command for marker in ("src.train_tapt", "tools.run_tapt_v1 --full"))):
                raise RuntimeError("Cannot repair the ledger while a TAPT worker is active")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def main():
    config = read_json(MASTER)
    lock = verify_lock(config)
    assert_no_workers()
    out = ROOT / config["output_dir"]
    ledger_path = out / "budget_ledger.json"
    original = ledger_path.read_bytes()
    try:
        json.loads(original.decode("utf-8-sig"))
    except (ValueError, UnicodeError):
        pass
    else:
        raise ValueError("Ledger is valid; refusing to replace it")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    audit = ROOT / "audits" / f"tapt_budget_recovery_{timestamp}"
    audit.mkdir(parents=True, exist_ok=False)
    with (audit / "budget_ledger.original.bin").open("xb") as stream:
        stream.write(original)
        stream.flush()
        os.fsync(stream.fileno())
    slots, checked, receipts, activity = [], [], 0., []
    for smoke in (True, False):
        root = ROOT / config["smoke_output_dir" if smoke else "output_dir"]
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or not (folder / "metadata.json").exists():
                continue
            meta = read_json(folder / "metadata.json")
            if meta["code_sha256"] != code_hashes() or meta["smoke_only"] != smoke:
                raise ValueError(f"Unexpected training metadata: {folder}")
            if not smoke:
                slots.append(f'{meta["stage"]}:{meta["arm"]}:{meta["seed"]}')
            if (folder / "result.json").exists():
                result = validate_run(config, meta["stage"], meta["arm"], meta["seed"], smoke, meta["recovery"])
                receipts += result["elapsed_seconds"]
                checked.append({"folder": str(folder.relative_to(ROOT)), "complete": True,
                                "updates": result["updates_completed"]})
            else:
                path = folder / "last_checkpoint.pt"
                state = torch.load(path, map_location="cpu", weights_only=True)
                if any(state["identity"].get(k) != meta.get(k) for k in state["identity"]):
                    raise ValueError("Incomplete run checkpoint does not match its metadata")
                if not state["model"] or not state["optimizer"]["state"] or not state["rng"]["cuda"]:
                    raise ValueError("Incomplete optimizer/model/RNG recovery state")
                if state["update"] < 1:
                    raise ValueError("Checkpoint has no completed update")
                for group in state["optimizer"]["param_groups"]:
                    if not group["params"]:
                        raise ValueError("Checkpoint optimizer groups are invalid")
                receipts += state["elapsed_seconds"]
                checked.append({"folder": str(folder.relative_to(ROOT)), "complete": False,
                                "checkpoint_update": state["update"], "epoch": state["epoch"],
                                "next_batch": state["next_batch"], "elapsed_seconds": state["elapsed_seconds"]})
                del state
            for name in ("console.log", "metadata.json", "result.json", "progress.json", "last_checkpoint.pt"):
                path = folder / name
                if path.exists():
                    activity.append(path.stat().st_mtime)
    start = datetime.fromisoformat(lock["created_at"]).timestamp()
    charged = conservative_charge(receipts, start, max(activity))
    if len(set(slots)) > config["max_full_jobs"] or charged >= config["max_worker_seconds"]:
        raise ValueError("Recovered conservative charge exhausts the declared budget")
    ledger = {"charged_seconds": charged, "slots": sorted(set(slots)), "active": None,
              "attempts": [{"state": "recovered_conservative_charge", "seconds": charged,
                            "actual_elapsed_unknown": True, "audit": str(audit.relative_to(ROOT))}]}
    report = {"created_at": timestamp, "corrupt_ledger_sha256": hashlib.sha256(original).hexdigest(),
              "corrupt_ledger_bytes": len(original), "nul_bytes": original.count(b"\x00"),
              "verified_runs": checked, "receipt_seconds_lower_bound": receipts,
              "conservative_charged_seconds": charged, "remaining_budget_seconds": config["max_worker_seconds"] - charged,
              "policy": "Charge max(receipts, wall interval through last worker activity) plus 30 minutes; not measured compute time",
              "training_code_changed": False, "dataset_changed": False, "test_loaded": False}
    durable_json(audit / "recovery.json", report)
    assert_no_workers()
    if ledger_path.read_bytes() != original:
        raise ValueError("Ledger changed during recovery")
    durable_json(ledger_path, ledger)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
