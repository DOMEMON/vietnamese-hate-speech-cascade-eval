"""Lightweight one-shot handoff from P21/22 to P25. No GPU imports."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from tools.audit_common import ROOT, read_json, sha256, write_json

PRIOR = ROOT/"experiments/review_extension_v1"
OUT = ROOT/"experiments/matched_pac_v1"
REPORT = ROOT/"audits/matched_pac_v1/dev_analysis.json"


def decision(state, alive, stop):
    if stop or state["state"] in ("failed","paused"):
        return "blocked"
    if state["state"] == "complete" and not alive:
        return "ready" if state.get("completed_runs")==11 and not state["test_loaded"] else "blocked"
    return "waiting" if alive else "blocked"


def live():
    try:
        guard = read_json(PRIOR/"active_queue.lock")
        return psutil.Process(guard["pid"]).create_time()==guard["create_time"]
    except (FileNotFoundError,psutil.NoSuchProcess):
        return False


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    lock = OUT/"handoff.lock"
    with lock.open("x") as f:
        json.dump({"pid":os.getpid(),"created":psutil.Process().create_time()},f)
    def status(phase,**kw):
        write_json(OUT/"followup.json",dict(state=phase,pid=os.getpid(),updated_unix=time.time(),
            test_loaded=False,**kw))
    try:
        if REPORT.exists() or (OUT/"suite_lock.json").exists():
            raise ValueError("Do not schedule a second panel; inspect status")
        plan_path = OUT/"pending_inputs.json"
        digest = sha256(plan_path)
        deadline = time.monotonic()+36*3600
        while True:
            state = read_json(PRIOR/"queue_state.json")
            action = decision(state,live(), any((path/"STOP_REQUESTED").exists() for path in (PRIOR,OUT)))
            if action=="blocked" or time.monotonic() >= deadline:
                status("blocked",prior_state=state["state"])
                return
            if action=="ready":
                break
            status("waiting",prior_done=state.get("completed_runs",0),pending_inputs_sha256=digest)
            time.sleep(60)
        if digest != sha256(plan_path):
            raise ValueError("Pending plan changed")
        for p,h in read_json(plan_path).items():
            if sha256(Path(p)) != h:
                raise ValueError(f"Changed before handoff: {p}")
        status("starting")
        with (OUT/"supervisor.log").open("a",encoding="utf-8") as log:
            result = subprocess.run([sys.executable,"-u","-m","tools.run_matched_transfer","run"],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        status("failed" if result.returncode else "complete" if REPORT.exists() else "paused",
               returncode=result.returncode)
    except BaseException as error:
        status("failed",error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
