"""Read-only project/environment inventory. Optional: check two completed runs."""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def rows(path, task=None):
    result = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            seq, ap = row["sequence"], float(row["ap"])
            ok = bool(seq) and set(seq) <= set("ACDEFGHIKLMNPQRSTVWY") and math.isfinite(ap)
            if "label" in row:
                ok &= float(row["label"]) == int(ap > 1.5)
            if task == "classification":
                prob = float(row["prob_safp"])
                ok &= 0 <= prob <= 1 and float(row["predicted_label"]) == int(prob > .5)
                ok &= row["predicted_class"] == ("SAFP" if prob > .5 else "Non-SAFP")
            if task == "regression":
                ok &= math.isfinite(float(row["predicted_ap"]))
            if not ok:
                raise ValueError(f"{path.name} row {i}: invalid data or threshold")
            result.append((seq,ap))
    if not result or len(set(x[0] for x in result)) != len(result):
        raise ValueError(f"{path.name}: empty or duplicate sequences")
    return result

def check(path,task):
    cfg = read(path/"train_config.json")
    if cfg["task"] != task or cfg["class_threshold"] != 1.5:
        raise ValueError(f"Expected {task} with threshold 1.5")
    info = read(path/"experiment_info.json")
    if info["task"] != task or info["model_sha256"] != sha(path/"best_model/model.pt"):
        raise ValueError("Task/model hash mismatch")
    if not any(p.is_file() for p in (path/"best_model/tokenizer").glob("*")):
        raise ValueError("Missing tokenizer files")
    if read(path/"scalers.json")["fit_split"] != "train":
        raise ValueError("Check scaler fit split")
    read(path/"final_metrics.json")
    d = path/"data_splits"
    manifest = read(d/"data_manifest.json")["splits"]
    seen = set()
    fingerprints = {}
    for split in ["train","val","test"]:
        f = d/(split+".csv")
        part = rows(f)
        hashes = sha(f)
        if hashes != manifest[split]["sha256"] or len(part) != manifest[split]["n_samples"]:
            raise ValueError(f"{split}: hash/count mismatch")
        if any(x in seen for x,y in part):
            raise ValueError(f"{split}: sequence overlap")
        seen.update(x for x,y in part)
        fingerprints[split] = hashes
    if rows(path/"test_predictions.csv",task) != part:
        raise ValueError(f"{task}: test order, sequence or AP mismatch")
    m = cfg["model"]
    print(task, "layer",m["layer_index"], "seed",cfg["seed"],m["ablation_mode"],cfg.get("features",{}).get("mode","phys5"),"test",len(part))
    old = path/"source_snapshot/safp"
    if old.is_dir():
        files = {f.name for folder in (old,ROOT/"safp") for f in folder.glob("*.py")}
        delta = [name for name in sorted(files) if not all((folder/name).is_file() for folder in (old,ROOT/"safp")) or sha(old/name)!=sha(ROOT/"safp"/name)]
        print("safp source differences (review before reuse):",delta)
    else:
        print("No source snapshot: source version unverified")
    return fingerprints

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",nargs=2,type=Path,metavar=("CLASSIFICATION","REGRESSION"))
    args = parser.parse_args()
    print(platform.system(),platform.machine(),sys.version.split()[0])
    for name in "torch transformers peft accelerate biopython numpy pandas scipy scikit-learn matplotlib shap umap-learn seaborn".split():
        try:
            print(name,version(name))
        except PackageNotFoundError:
            print(name,"not installed")
    if not (ROOT/"safp/runner.py").is_file():
        raise ValueError("Missing project safp/runner.py")
    print("Local source present. This inventory does not load models.")
    if args.runs:
        if check(args.runs[0],"classification") != check(args.runs[1],"regression"):
            raise ValueError("Different train/val/test file hashes. Review before pairing.")
        print("Paired file checks passed. Model inference and graph clustering not tested.")
if __name__ == "__main__":
    main()
