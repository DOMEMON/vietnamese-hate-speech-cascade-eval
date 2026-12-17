"""CPU-only P25 cache. Uses frozen TRAIN/DEV artifacts, never raw TEST."""
import json
import os
from pathlib import Path

from tools.audit_common import ROOT, read_json, sha256, write_json, within

DATA = ROOT/"data/processed/matched_pac_v1"
SOCIAL = ROOT/"data/processed/pilot_v1"
WORK = ROOT/"data/processed/review_extension_v1/phobert"
PRIOR = ROOT/"experiments/review_extension_v1"
MANIFEST = "6EE12D15E55D2C2A410F623DED6847F3D2A1DBB02465CB63F6A09355B7924C70"


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Changed input: {path}")
    return read_json(path)


def keep_train_groups(rows, keys, protected):
    if len(rows) != len(keys):
        raise ValueError("Input/row mismatch")
    bad = {r["group_id"] for r,k in zip(rows,keys) if k in protected}
    return [i for i,r in enumerate(rows) if r["group_id"] not in bad], len(bad)


def prepare():
    from transformers import AutoTokenizer
    import torch
    from src.train import stable_subset
    from src.train_full import atomic_save
    from src.reference_calibration import validate_values
    from tools.run_full_data_benchmark import encode_rows, input_key

    torch.set_num_threads(2)
    manifest = checked(SOCIAL/"manifest.json", MANIFEST)
    prior = read_json(PRIOR/"suite_lock.json")
    work_bundle = checked(WORK/"bundle.json", prior["input_sha256"][str(WORK/"bundle.json")])
    if manifest["test_labels_used"] or manifest["train_test_group_overlap"] or work_bundle["test_loaded"]:
        raise ValueError("Unexpected input history")
    model = AutoTokenizer.from_pretrained("vinai/phobert-base",
        revision="c1e37c5c86f918761049cef6fa216b4779d0d01d", local_files_only=True,
        use_fast=False, trust_remote_code=False)
    inputs = {str(SOCIAL/"manifest.json"): MANIFEST}
    sets, splits, counts, groups = {}, {}, {}, {}
    cache = {}
    for split in ("dev","train"):
        src = SOCIAL/(split+".jsonl")
        digest = manifest["files"][split]["sha256"]
        if sha256(src) != digest:
            raise ValueError("Changed ViHSD view")
        inputs[str(src)] = digest
        rows = stable_subset([json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()], 0, 1709, True)
        print(f"Encoding {split}: {len(rows)}", flush=True)
        values, keys, census = encode_rows([{"text":r["model_text"],"main_label":r["main_label"]} for r in rows], model)
        slim = [{k:r[k] for k in ("row_id","group_id","main_label")} for r in rows]
        validate_values(values, slim)
        counts[split] = torch.bincount(values["main_labels"], minlength=3).tolist()
        groups[split] = {r["group_id"] for r in slim}
        sets["social_"+split] = keys
        cache[split] = values
        splits[split] = dict(rows=slim, census=census)
        entry = work_bundle["splits"][split]
        p = within(WORK, ROOT/entry["path"])
        if p != WORK/(split+".pt") or sha256(p) != entry["sha256"]:
            raise ValueError("Unexpected workplace input")
        inputs[str(p)] = entry["sha256"]
        work = torch.load(p, map_location="cpu", weights_only=True)
        validate_values(work, entry["rows"])
        sets["work_"+split] = {input_key(ids[m.bool()].tolist())
                                  for ids,m in zip(work["input_ids"],work["attention_mask"])}
    if counts != {"train":[15201,788,1294], "dev":[2040,149,201]} or groups["train"] & groups["dev"]:
        raise ValueError("ViHSD support or group change")
    overlaps = {a+"_vs_"+b:len(sets[a]&sets[b]) for a in ("social_train","work_train")
                for b in ("social_dev","work_dev")}
    if overlaps != {"social_train_vs_social_dev":9,"social_train_vs_work_dev":0,
                    "work_train_vs_social_dev":0,"work_train_vs_work_dev":0}:
        raise ValueError("Unanticipated collision pattern")
    train = cache["train"]
    keys = [input_key(ids[m.bool()].tolist()) for ids,m in zip(train["input_ids"],train["attention_mask"])]
    protected = sets["social_dev"] | sets["work_dev"]
    keep, n_bad = keep_train_groups(splits["train"]["rows"], keys, protected)
    before = dict(overlaps=overlaps, counts=dict(counts), excluded_groups=n_bad,
                  excluded_rows=len(keys)-len(keep), direct_train_hits=sum(k in protected for k in keys))
    cache["train"] = {k:v[keep] for k,v in train.items()}
    splits["train"]["rows"] = [splits["train"]["rows"][i] for i in keep]
    splits["train"]["census_before_filter"] = splits["train"].pop("census")
    validate_values(cache["train"], splits["train"]["rows"])
    counts["train"] = torch.bincount(cache["train"]["main_labels"], minlength=3).tolist()
    sets["social_train"] = {keys[i] for i in keep}
    overlaps = {a+"_vs_"+b:len(sets[a]&sets[b]) for a in ("social_train","work_train")
                for b in ("social_dev","work_dev")}
    print({"before":before, "supports":counts, "token_overlap":overlaps}, flush=True)
    if any(overlaps.values()):
        raise ValueError("Effective train/dev collision: review before proceeding")
    if (DATA/"bundle.json").exists():
        raise FileExistsError("P25 cache already prepared")
    DATA.mkdir(parents=True,exist_ok=True)
    for split, values in cache.items():
        path = DATA/(split+".pt")
        if path.exists():
            raise FileExistsError(path)
        atomic_save(values,path)
        splits[split].update(path=str(path.relative_to(ROOT)),sha256=sha256(path))
    write_json(DATA/"bundle.json",dict(splits=splits,counts=counts,overlaps=overlaps,test_loaded=False,before=before,
        input_sha256=inputs, script_sha256=sha256(Path(__file__)), prior_lock_sha256=sha256(PRIOR/"suite_lock.json")))


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    prepare()
