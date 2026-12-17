"""P21/22: new, finite TRAIN/DEV-only identities using the locked P16 recipe."""
from pathlib import Path
import subprocess

import torch

from src import full_data_benchmark as p16
from tools.audit_common import ROOT, clone_file, read_json, sha256, within, write_json

MASTER = ROOT / "configs/review_extension_v1.json"
VISO = "visobert_linear"
ARMS = [VISO, *p16.ARMS]
SEEDS = [42, 2024, 3407, 1234, 5678]
FAMILIES = dict(zip(ARMS, ("visobert", "phobert", "phobert", "xlmr")))
PLAN = [(VISO, s) for s in SEEDS] + [(a, s) for s in SEEDS[3:] for a in p16.ARMS]
VISO_REV = "196a62afad9cbe4f52a54aabad828b13f0eec59a"
VISO_BUNDLE = "1A620684ECB621A16DF89D19327D2308405045B494712C9A749CAD22B647ACAF"


def master_config():
    c = read_json(MASTER)
    expected = p16.master_config()
    expected.pop("source_bundle")
    expected.update(protocol_id="review_extension_v1_20261214",
                    protocol="protocols/21_review_extension_v1_20261214.md",
                    data_dir="data/processed/review_extension_v1",
                    output_dir="experiments/review_extension_v1",
                    smoke_output_dir="experiments/review_extension_smoke_v1",
                    arms=ARMS, seeds=SEEDS, max_full_runs=len(PLAN), visobert_revision=VISO_REV,
                    checkpoint_every_updates=200, protected_test_text_hashing_only=False)
    if c != expected:
        raise ValueError("Outside P21/22 scope")
    return c


def code_hashes():
    own = ("src/review_extension.py", "src/train_review_extension.py",
           "tools/run_review_extension.py", "tests/test_review_extension.py")
    return {**p16.code_hashes(), **{p: sha256(ROOT / p) for p in own}}


def run_folder(c, arm, seed, smoke=False, probe="primary"):
    if smoke:
        if (arm not in ARMS or seed != 42 or probe not in ("primary", "repeat", "recovery")
                or (probe != "primary" and arm != VISO)):
            raise ValueError("Unknown smoke probe")
    elif (arm, seed) not in PLAN or probe != "primary":
        raise ValueError("Outside the eleven new identities")
    root = ROOT / c["smoke_output_dir" if smoke else "output_dir"]
    return within(root, root / f"{arm}_seed{seed}{'' if probe == 'primary' else '_' + probe}")


def resolved(c, arm, smoke=False):
    b = p16.resolved(c, "phobert_linear" if arm == VISO else arm, smoke)
    if arm == VISO:
        b.update(model_name="uitnlp/visobert", model_revision=VISO_REV, text_field="text")
    b.update(baseline_arm=arm, experiment_id=c["protocol_id"]+"_"+arm,
             seeds=SEEDS, checkpoint_every_updates=c["checkpoint_every_updates"],
             min_free_gpu_gib=c["min_free_gpu_gib"])
    return b


def load_inputs(c, arm, smoke=False):
    return p16.read_clone(dict(c, data_dir=c["data_dir"]+"/"+FAMILIES[arm]), smoke)


def verify_lock(c, inputs=True):
    lock = read_json(ROOT/c["output_dir"]/"suite_lock.json")
    if (lock["master"] != c or lock["code_sha256"] != code_hashes()
            or lock["environment"] != p16.environment() or lock["test_loaded"]):
        raise ValueError("Review lock mismatch")
    if inputs:
        for path, digest in lock["input_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Frozen input changed: {path}")
    return lock


def verify_prior_models(old):
    manifest = ROOT/"audits/calibration_controlled_cascade_v3_20261123/analysis.json"
    pinned = {Path(p): h for p, h in read_json(manifest)["input_sha256"].items()}
    artifacts = {}
    for arm in p16.ARMS:
        for seed in old["seeds"]:
            folder = p16.run_folder(old, arm, seed)
            result = read_json(folder/"result.json")
            if (result["arm"], result["seed"], result["epochs_completed"], result["test_loaded"]) != (arm, seed, 5, False):
                raise ValueError("Unexpected P16 run")
            for name, field in [(f'selected_epoch{result["best_epoch"]}.pt', "selected_model_sha256"),
                                ("dev_predictions.jsonl", "dev_predictions_sha256")]:
                path = folder/name
                digest = pinned[path.relative_to(ROOT)]
                if sha256(path) != digest or result[field] != digest:
                    raise ValueError(f"P16/P20 artifact mismatch: {path}")
                artifacts[str(path.relative_to(ROOT))] = digest
    return artifacts


def prepare(c, resources):
    out, data = ROOT/c["output_dir"], ROOT/c["data_dir"]
    if (out/"suite_lock.json").exists():
        verify_lock(c)
        return
    old = p16.master_config()
    old_path = ROOT/old["output_dir"]/"suite_lock.json"
    hist = read_json(old_path)
    smoke = read_json(ROOT/old["smoke_output_dir"]/"verified_smoke.json")
    runtime = {"gpu": torch.cuda.get_device_name(), "driver": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()}
    if (hist["master"] != old or hist["code_sha256"] != p16.code_hashes()
            or hist["environment"] != p16.environment() or hist["runtime_at_preparation"] != runtime
            or smoke["lock_sha256"] != sha256(old_path) or not smoke["passed"]
            or not smoke["interrupted_resume_exact_all_arms"] or not smoke["fresh_process_repeat_exact_all_arms"]):
        raise ValueError("P16 recipe, smoke, environment or GPU mismatch")
    print("Verifying 9 prior models and DEV predictions against P20", flush=True)
    prior = verify_prior_models(old)
    frozen = hist["input_sha256"]
    inputs = {str(p): sha256(p) for p in (MASTER, ROOT/c["protocol"], old_path)}
    inputs[str(ROOT/c["reference_config"])] = frozen[str(ROOT/c["reference_config"])]
    for p, h in frozen.items():
        if "models--vinai--phobert-base" in p or Path(p).parent == ROOT/c["model_dir"]:
            inputs[p] = h
    viso_path = ROOT/"data/processed/native_baselines_v1/visobert_linear/bundle.json"
    viso = read_json(viso_path)
    if (sha256(viso_path) != VISO_BUNDLE or viso["test_loaded"] or viso["test_labels_used"]
            or set(viso["tensors"]) != {"train", "dev"} or any(viso["audit"]["tokenized_input_overlap"].values())
            or not viso["audit"]["train_dev_groups_disjoint"]
            or any(VISO_REV not in p for p in viso["resources"])):
        raise ValueError("ViSoBERT bundle or previous collision check mismatch")
    inputs.update(viso["resources"])
    inputs[str(viso_path)] = VISO_BUNDLE
    for path, digest in inputs.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Resource changed: {path}")
    views, _ = p16.load_inputs(old, "phobert_linear")
    counts = [sum(r["main_label"] == i for r in views["train"]) for i in range(3)]
    if [len(views[s]) for s in ("train","dev")] != [16913,2120] or counts != [10326,3331,3256]:
        raise ValueError("Unexpected cohort")
    for arm in ("phobert_linear", "xlmr_large_linear", VISO):
        family = FAMILIES[arm]
        src = viso_path if arm == VISO else ROOT/old["data_dir"]/family/"bundle.json"
        if arm != VISO and sha256(src) != frozen[str(src)]:
            raise ValueError("Unverified P16 bundle")
        inputs[str(src)] = sha256(src)
        bundle = read_json(src)
        entries = {}
        for split in ("train","dev"):
            rows = views[split]
            if arm == VISO:
                entry = bundle["tensors"][split]
                if bundle["row_ids"][split] != [r["row_id"] for r in rows]:
                    raise ValueError("ViSoBERT ID order differs")
            else:
                entry = bundle["splits"][split]
                if entry["rows"] != rows:
                    raise ValueError("P16 row alignment differs")
            origin = within(src.parent, ROOT/entry["path"])
            if origin.name != split+".pt" or sha256(origin) != entry["sha256"]:
                raise ValueError("Unexpected TRAIN/DEV tensor")
            copy = clone_file(origin, data/family/(split+".pt"), src.parent)
            inputs[str(ROOT/copy["path"])] = copy["sha256"]
            entries[split] = dict(path=copy["path"], sha256=copy["sha256"], rows=rows, source=copy["source"])
        path = data/family/"bundle.json"
        write_json(path, dict(splits=entries, test_loaded=False, source_bundle_sha256=sha256(src)))
        inputs[str(path)] = sha256(path)
        if load_inputs(c, arm)[0] != views:
            raise ValueError("Cloned row alignment differs")
    write_json(out/"suite_lock.json", dict(master=c, code_sha256=code_hashes(), input_sha256=inputs,
               prior_artifact_sha256=prior, environment=p16.environment(), runtime_at_preparation=runtime,
               resources=resources, train_counts=counts, test_loaded=False, test_text_read=False))
    verify_lock(c)
    print("Verified 9 prior models. Frozen TRAIN=16913 DEV=2120.", flush=True)


def reclaim(folder, best_epoch, smoke=False):
    # Only caller-owned transient files after selection and validation.
    for name in ["last_checkpoint.pt", *(f"selected_epoch{i}.pt" for i in range(1,6)
                                         if smoke or i != best_epoch)]:
        within(folder, folder/name).unlink(missing_ok=True)
