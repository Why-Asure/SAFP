# Historical experiments and reproducibility

## Distinct formats and claims

|Route|Inputs|Status treatment|
|---|---|---|
|New independent run|`train_config.json`, `scalers.json`, `best_model/model.pt` and `best_model/tokenizer/` from this training implementation|Strict state and SHA check; compare saved predictions and metrics first.|
|Historical single tasks|Original script, original base, historical checkpoint, training-only scaler or exact saved standardized vectors, tokenizer, split and prediction tables|Use legacy replay, do not replace the mathematical architecture with the new runner.|
|Historical joint design model|Original training script and `best_model/model.safetensors` or `pytorch_model.bin`, `scaler_info.json`, `experiment_info.json`, original base and tokenizer|Keep model identity separate, and record which checkpoint actually scored the candidate pool.|
|Five-fold/ensemble|Exact per-fold weights and per-fold scalers|Between-model spread requires multiple valid runs.|

The repository packages a previous historical replay implementation in
`workflows/legacy_replay/`. The expected digests are deliberately NOT public:
retrieve the two original JSON files from the privately saved historical
verification package. Verify their identity independently; do not regenerate
expected hashes from unknown weights and call this a match.

In the original server environment, from the repository root:
```bash
conda activate ESM2_lora
export SAFP_REPLAY_MANIFEST_DIR="$HOME/SAFP-Research/local/legacy_replay_tools"
python workflows/legacy_replay/verify_legacy_models.py --home "$HOME" \
  --base "$HOME/esm2_8m_local" --task classification --preflight-only \
  --out local/historical_cls_preflight
python workflows/legacy_replay/verify_legacy_models.py --home "$HOME" \
  --base "$HOME/esm2_8m_local" --task classification --mode smoke \
  --device cpu --out local/historical_cls_smoke
python workflows/legacy_replay/verify_legacy_models.py --home "$HOME" \
  --base "$HOME/esm2_8m_local" --task regression --mode smoke \
  --device cpu --out local/historical_reg_smoke
```
The manifest directory must contain the original expected_main_hashes.json and
expected_base_hashes.json. If names/locations differ, use actual paths.
The historical definitions intentionally preserve tensor names and the exact
layer/physical-feature computation used by the replay. For original data
layout, run --help and read RUNS in verify_legacy_models.py. Check
reload_report.json; `--mode full` only after the smoke passes. Do not load
untrusted pickles. Regression originally saved standardized feature vectors;
using them for existing test rows is not equivalent to resolving the scaler
needed to score novel peptides.

Historical classification sample replay agreed with archived predictions;
full-test comparison still needs the full replay report. Historical regression
candidate checkpoint loaded structurally, but sample predictions did not
reproduce the archived table. Therefore **historical regression and downstream
checkpoint identity remain unconfirmed**; do not cite mismatched metrics.
Historical space screening and mutation outputs are archived experiments, not
proof that the new independent model pair reproduces them. Do not assign a
checkpoint from its modification date. The previous server extraction
completed progress logging for the five explanation analyses; inspect actual
output report and tables before publication. Keep original extract/plot scripts
and their authenticated replay manifests under local/, not in the public repo.

### Legacy design scoring (only when original joint model is identified)

On a compatible environment, specify the actual original joint training script
and its matching run. For Python 3.9 legacy route, from root use
`export PYTHONPATH="$PWD:${PYTHONPATH:-}"` rather than installing the modern
Python>=3.10 package. Required original environment and paths are in
env/legacy-server-verified.txt and the original run. The two adapter copies
in workflows/search and workflows/ab implement the old joint checkpoint,
with strict loading and separate inverse AP scaling.
```bash
export SAFP_LEGACY_BASE="$HOME/esm2_8m_local"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python workflows/search/01_exhaustive_screen_fixed_length.py \
  --training_script workflows/legacy_train/esm_multiframework_save_splits.py \
  --run_dirs models/actual_legacy_joint_run --length 5 --max_sequences 1000 \
  --device cpu --out_dir outputs/legacy_pilot
```
Change script and run path to verified sources; this placeholder is not a
distributed trained model. The same argument pair is supported by the A/B
scoring steps. The original five-fold re-scoring entry remains legacy-only.
Never use a historical single-task checkpoint in a joint-model adapter.
For old saturation outputs lacking model manifests, prefer re-running step 01;
legacy-only `--allow_unverified_saturation` permits intentional archival
analysis, flagged unverified.

## What to preserve privately

- Original source ZIPs, original executed source, exact run config, Slurm scripts
  and logs, Git commit and file hashes.
- All original data, origin/license and data splitting records; per-task
  train/validation/test identities and any duplicate/AP conflict treatment.
- Base weights and tokenizer identity, complete trained weights, both scalers,
  training state, selected checkpoint/metric, environment and GPU information.
- Full per-sample prediction tables, evaluation metrics and source plot data.
- Search input generation range, filters, reference dataset, counts, model
  fingerprint, audited pool and all candidates; A/B selection/provenance,
  saturation effects, exact search, GA settings, per-seed histories, epistasis.
- Exact plotting parameters, extracted arrays and figure source code.

Use `tools/collect_server.py "$HOME/output" --out local/server.json` for a
read-only index. Save a separate private evidence archive. Do not Git-track
raw data, prediction tables, model weights, server manifests or absolute
paths. Record an approved release/DOI and hashes after actual reproduction.
