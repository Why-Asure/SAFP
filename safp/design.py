"""Cached, strict independent classification/regression predictor for design.
The original joint-model path remains separate. Each run uses its own tokenizer,
scalers and weights, and regression scores are restored to original AP units.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_identity(run_dir):
    root = Path(run_dir).resolve()
    names = ["train_config.json", "scalers.json", "best_model/model.pt"]
    token_files = sorted((root / "best_model/tokenizer").glob("*"))
    if not any(p.is_file() for p in token_files):
        raise FileNotFoundError(f"Missing tokenizer in {root}")
    names += [str(p.relative_to(root)) for p in token_files if p.is_file()]
    return {name: file_hash(root / name) for name in names}


class DualSingleTaskPredictor:
    """Load each independent model once; score the same ordered sequences."""
    def __init__(self, classification_run, regression_run, device="cuda", batch_size=256):
        from .runner import load_run, resolve_device
        if int(batch_size) < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.device = resolve_device(device)
        self.models = {}
        self.provenance = {"route": "independent_single_tasks", "runs": {}}
        for task, path in [("classification", classification_run), ("regression", regression_run)]:
            model, tok, phys, ap, cfg = load_run(path, self.device)
            if cfg["task"] != task:
                raise ValueError(f"{path} is {cfg['task']}, expected {task}.")
            if cfg.get("features", {}).get("mode") == "phys5_external_ss3":
                raise ValueError("Novel sequences require their own external SS3 table; this workflow does not support that mode.")
            cfg["training"]["eval_batch_size"] = self.batch_size
            cfg["training"]["num_workers"] = 0
            self.models[task] = (model, tok, phys, ap, cfg)
            self.provenance["runs"][task] = run_identity(path)
        import torch
        torch.set_num_threads(int(self.models["classification"][-1]["training"]["cpu_threads"]))

    def predict(self, sequences):
        from .runner import _loader, _predict
        seqs = list(sequences)
        if not seqs or any(not isinstance(s, str) or not s or set(s) - AA20 for s in seqs):
            raise ValueError("Expected nonempty sequences of uppercase standard amino acids.")
        frame = pd.DataFrame({"sequence": seqs, "sample_id": np.arange(len(seqs)).astype(str)})
        values = {}
        for task, (model, tok, phys, ap, cfg) in self.models.items():
            loader = _loader(frame, phys, ap, tok, cfg)
            pred, _ = _predict(model, loader, frame, ap, cfg, self.device)
            if pred.sequence.tolist() != seqs or pred.sample_id.tolist() != frame.sample_id.tolist():
                raise ValueError("Model predictions do not align with input sequence order.")
            col = "prob_safp" if task == "classification" else "predicted_ap"
            x = pred[col].to_numpy(dtype=float)
            if x.shape != (len(seqs),) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {task} predictions.")
            if task == "classification" and ((x < 0) | (x > 1)).any():
                raise ValueError("Invalid class probabilities.")
            values["P_SA_mean" if task == "classification" else "AP_mean"] = x
        # Zero preserves the old CSV schema; it is NOT an uncertainty estimate.
        values.update(AP_std=np.zeros(len(seqs)), P_SA_std=np.zeros(len(seqs)))
        return values


def add_model_arguments(parser):
    parser.add_argument("--classification_run", "--classification-run")
    parser.add_argument("--regression_run", "--regression-run")
    parser.add_argument("--training_script", help="Legacy joint route only")
    parser.add_argument("--run_dirs", nargs="+", help="Legacy joint route only")
    parser.add_argument("--allow_unverified_saturation", action="store_true",
                        help="Legacy saturation without model fingerprints only; results remain unverified.")


def build_predictor(args, legacy_factory):
    dual = args.classification_run is not None or args.regression_run is not None
    if dual:
        if not (args.classification_run and args.regression_run) or args.training_script or args.run_dirs:
            raise ValueError("Provide both independent runs OR legacy --training_script and --run_dirs, not both.")
        return DualSingleTaskPredictor(args.classification_run, args.regression_run, args.device, args.batch_size)
    if not (args.training_script and args.run_dirs):
        raise ValueError("Provide both independent runs OR legacy --training_script and --run_dirs.")
    predictor = legacy_factory(args.training_script, args.run_dirs, args.device, args.batch_size)
    identities = []
    for run in args.run_dirs:
        root = Path(run)
        paths = [root / "scaler_info.json"]
        paths += [p for p in sorted((root / "best_model").iterdir()) if p.is_file()]
        if (root / "experiment_info.json").exists():
            paths.append(root / "experiment_info.json")
        identities.append({str(p.relative_to(root)): file_hash(p) for p in paths})
    predictor.provenance = {"route": "legacy_joint", "training_script": file_hash(args.training_script),
                            "runs": identities}
    return predictor


def validate_pairs(path, ks=None):
    pairs = pd.read_csv(path, keep_default_na=False, dtype={"pair_id": str, "role": str, "sequence": str})
    required = {"pair_id", "role", "sequence", "true_ap"}
    if not required.issubset(pairs.columns) or pairs.empty:
        raise ValueError(f"pairs CSV must contain {sorted(required)} and at least one pair")
    if pairs[list(required)].isna().any().any():
        raise ValueError("Missing pair values")
    if not np.isfinite(pd.to_numeric(pairs.true_ap, errors="raise")).all():
        raise ValueError("Non-finite AP")
    for pid, g in pairs.groupby("pair_id"):
        if not pid or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in pid):
            raise ValueError("Unsafe pair_id")
        if len(g) != 2 or set(g.role) != {"A", "B"}:
            raise ValueError(f"{pid}: need exactly one A and one B")
        seqs = g.sequence.tolist()
        if any(not s or set(s) - AA20 for s in seqs) or len(seqs[0]) != len(seqs[1]) or seqs[0] == seqs[1]:
            raise ValueError(f"{pid}: need different standard sequences of equal length")
        if ks is not None and any(k < 1 or k > len(seqs[0]) for k in ks):
            raise ValueError(f"{pid}: K must be between 1 and peptide length")
    return pairs


def validate_saturation(args, predictor):
    path = Path(args.saturation_dir) / "design_manifest.json"
    if not path.exists():
        if predictor.provenance["route"] == "legacy_joint" and args.allow_unverified_saturation:
            print("WARNING: saturation provenance unavailable; results are unverified", flush=True)
            return False
        raise ValueError("Saturation model manifest missing; rerun saturation with the same model(s) first.")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("model") != predictor.provenance or saved.get("pairs_sha256") != file_hash(args.pairs):
        raise ValueError("Saturation was produced with different model(s) or pairs. Rerun step 01.")
    return True


def write_manifest(out, args, predictor, verified_saturation=None):
    payload = {"model": predictor.provenance, "parameters": vars(args).copy(),
               "saturation_verified": verified_saturation,
               "std_note": "0 for one model per task is a placeholder, not an uncertainty estimate"}
    if getattr(args, "pairs", None):
        payload["pairs_sha256"] = file_hash(args.pairs)
    (Path(out) / "design_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def check_comparison_sources(exact_dir, ga_dir):
    """Verify matching model/pair fingerprints and cutoffs before GA comparisons."""
    docs = []
    for root in [exact_dir, ga_dir]:
        m = json.loads((Path(root) / "design_manifest.json").read_text(encoding="utf-8"))
        if not m.get("model") or not m.get("pairs_sha256") or m.get("saturation_verified") is not True:
            raise ValueError(f"Unverified saturation, model or pairs in {root}")
        docs.append((m["model"], m["pairs_sha256"], m["parameters"]["p_threshold"],
                     m["parameters"]["ap_threshold"]))
    if docs[0] != docs[1]:
        raise ValueError("Exact enumeration and GA must use identical models, pairs and cutoffs.")
