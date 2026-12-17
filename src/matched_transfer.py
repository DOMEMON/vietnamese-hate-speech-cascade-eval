"""P25 scope and provenance. Only social TRAIN/DEV and already fitted workplace PAC."""
from pathlib import Path

from src import full_data_benchmark as p16
from src import review_extension as review
from tools.audit_common import ROOT, read_json, sha256, within, write_json
from tools.prepare_matched_transfer import DATA, WORK, PRIOR, checked

MASTER = ROOT/"configs/matched_pac_v1.json"
PAC = "phobert_pac"
ARMS = [PAC]
PLAN = [(PAC,s) for s in review.SEEDS]
OUT = ROOT/"experiments/matched_pac_v1"
BUNDLE_HASH = "82D176F63134484DB5B9DBFDC13862F8817D3488500771D7B089CCEF6531EEBC"
PRIOR_HASH = "BF199B45158248EEA1A4D78B3678FBB1E15BF32319870B8993AD2F1472E01C6A"


def master_config():
    c = read_json(MASTER)
    expected = review.master_config()
    for k in ("model_dir","xlmr_name","xlmr_revision","visobert_revision"):
        del expected[k]
    expected.update(protocol_id="matched_pac_v1_20261215",
        protocol="protocols/25_matched_bidirectional_pac_20261215.md",
        data_dir="data/processed/matched_pac_v1",output_dir="experiments/matched_pac_v1",
        smoke_output_dir="experiments/matched_pac_smoke_v1",arms=ARMS,
        max_full_runs=5,max_worker_seconds=86400,max_attempt_seconds=21600)
    if c != expected:
        raise ValueError("P25 scope changed")
    return c


def code_hashes():
    paths = ("src/matched_transfer.py","src/train_matched_transfer.py","tools/prepare_matched_transfer.py",
             "tools/run_matched_transfer.py","tools/analyze_matched_transfer.py","tests/test_matched_transfer.py")
    return {**review.code_hashes(), **{p:sha256(ROOT/p) for p in paths}}


def resolved(c, arm, smoke=False):
    if arm != PAC:
        raise ValueError("Only PAC")
    return review.resolved(c,arm,smoke)


def run_folder(c, arm, seed, smoke=False, probe="primary"):
    if (arm != PAC or seed not in review.SEEDS or (smoke and seed != 42)
            or probe not in ("primary","repeat","recovery") or (not smoke and probe != "primary")):
        raise ValueError("Unknown P25 fit")
    root = ROOT/c["smoke_output_dir" if smoke else "output_dir"]
    return within(root,root/f"social_pac_seed{seed}{'' if probe == 'primary' else '_'+probe}")


def load_inputs(c, arm, smoke=False):
    if arm != PAC:
        raise ValueError("Only PAC")
    return p16.read_clone(c,smoke)


def workplace(seed):
    if seed in review.SEEDS[:3]:
        return p16.run_folder(p16.master_config(),PAC,seed)
    return review.run_folder(review.master_config(),PAC,seed)


def selected(folder):
    return folder/f'selected_epoch{read_json(folder/"result.json")["best_epoch"]}.pt'


def require_prior():
    status = read_json(PRIOR/"queue_state.json")
    summary = read_json(PRIOR/"suite_summary.json")
    if not (status["state"]=="complete" and status["completed_runs"]==11
            and summary["complete"] and summary["completed_runs"]==summary["total_runs"]==11
            and not summary["test_loaded"] and not summary["smoke_only"]):
        raise RuntimeError("Await all eleven earlier fits")


def verify_lock(c, inputs=True):
    require_prior()
    lock = read_json(OUT/"suite_lock.json")
    if (lock["master"] != c or lock["code_sha256"] != code_hashes()
            or lock["environment"] != p16.environment() or lock["test_loaded"]):
        raise ValueError("P25 lock mismatch")
    if inputs:
        for path,digest in lock["input_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Changed P25 input: {path}")
    return lock


def preflight(c):
    prior = checked(PRIOR/"suite_lock.json",PRIOR_HASH)
    if prior["environment"] != p16.environment() or prior["code_sha256"] != review.code_hashes():
        raise ValueError("P21 environment/code differs")
    bundle = checked(DATA/"bundle.json",BUNDLE_HASH)
    if (bundle["script_sha256"] != sha256(ROOT/"tools/prepare_matched_transfer.py")
            or bundle["prior_lock_sha256"] != PRIOR_HASH or any(bundle["overlaps"].values())
            or bundle["counts"] != {"train":[15105,788,1294],"dev":[2040,149,201]}):
        raise ValueError("P25 cohort changed")
    sources = {**bundle["input_sha256"], str(DATA/"bundle.json"):BUNDLE_HASH,
               str(PRIOR/"suite_lock.json"):PRIOR_HASH}
    for p,h in prior["input_sha256"].items():
        if ("models--vinai--phobert-base" in p or Path(p)==ROOT/c["reference_config"]
                or Path(p).parent == WORK):
            sources[p] = h
    for path, digest in sources.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Preflight input changed: {path}")
    for smoke in (False,True):
        views, _ = load_inputs(c,PAC,smoke)
        if [len(views[k]) for k in ("train","dev")] != ([32,12] if smoke else [17187,2390]):
            raise ValueError("Wrong P25 rows")
    return sources


def lock_after_review(c):
    require_prior()
    if (OUT/"suite_lock.json").exists():
        return verify_lock(c)
    from tools.run_full_data_benchmark import validate_run as validate_p16
    from tools.run_review_extension import validate_run as validate_p21
    sources = preflight(c)
    prior = read_json(PRIOR/"suite_lock.json")
    for path in (MASTER, ROOT/c["protocol"]):
        sources[str(path)] = sha256(path)
    work = {}
    for seed in review.SEEDS:
        folder = workplace(seed)
        if seed in review.SEEDS[:3]:
            validate_p16(p16.master_config(), PAC, seed)
        else:
            validate_p21(review.master_config(), PAC, seed)
        for path in (selected(folder),folder/"metadata.json",folder/"result.json",folder/"dev_predictions.jsonl"):
            work[str(path)] = sha256(path)
            if seed in review.SEEDS[:3] and path.name not in ("metadata.json","result.json"):
                if prior["prior_artifact_sha256"][str(path.relative_to(ROOT))] != work[str(path)]:
                    raise ValueError("P16 checkpoint or prediction changed")
    write_json(OUT/"suite_lock.json",dict(master=c,code_sha256=code_hashes(),input_sha256=sources,
        work_sha256=work,environment=p16.environment(),runtime_at_preparation=prior["runtime_at_preparation"],
        test_loaded=False))
    return verify_lock(c)
