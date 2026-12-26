"""Recompute metrics for one single-task run without torch or model weights."""
import argparse
import json
import math
from pathlib import Path
import pandas as pd
from safp.metrics import evaluate_predictions
from tools.audit import rows

def verify(path):
    saved = json.loads((path / 'final_metrics.json').read_text(encoding='utf8'))
    task = saved['task']
    if task not in ('classification', 'regression'):
        raise ValueError('Use a single-task run.')
    csv_file = path/'test_predictions.csv'
    rows(csv_file, task)
    df = pd.read_csv(csv_file, keep_default_na=False, float_precision='round_trip')
    fields = ['label','prob_safp'] if task == 'classification' else ['ap','predicted_ap']
    metrics = evaluate_predictions(df[fields])[task]
    reference = saved['test'][task]
    for key, value in metrics.items():
        old = reference[key]
        if value is None or isinstance(value, str):
            matches = value == old
        else:
            matches = old is not None and math.isclose(float(value),float(old),abs_tol=1e-7,rel_tol=1e-5)
        if not matches:
            raise ValueError(f'{task} {key}: CSV={value}, JSON={old}')
    print(task, 'metrics agree:', metrics)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    verify(parser.parse_args().run_dir)
