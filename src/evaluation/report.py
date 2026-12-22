"""
Evaluation of phase predictions and aggregation over seeds, as reported in the paper.

    evaluate_predictions -> one run: classification metrics + temporal consistency
    aggregate_runs       -> mean and std (numpy, ddof=0) over runs, the format of
                            reports/<dataset>/<scenario>/logic_study/avg_metrics.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.evaluation.metrics import compute_metrics
from src.evaluation.temporal import temporal_consistency


def evaluate_predictions(y_true, y_pred, times=None, phase_starts=None) -> dict:
    """
    Metrics of one run.

    Args:
        y_true, y_pred: phase labels (0 = benign).
        times, phase_starts: see src.evaluation.temporal; if given, CVR/RVR are added.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(y_true)  # as eval_lstm of the original code
    cm = confusion_matrix(y_true, y_pred, labels=labels)  # rows: actual, columns: predicted
    classes = ["benign" if c == 0 else f"phase{c}" for c in labels.tolist()]

    metrics = compute_metrics(y_true, y_pred, cm, classes, layout="actual_pred")
    metrics["weighted_f1"] = float(f1_score(y_true, y_pred, labels=labels, average="weighted"))
    metrics["confusion_matrix"] = cm.tolist()

    if times is not None and phase_starts is not None:
        temporal = temporal_consistency(y_true, y_pred, times, phase_starts)
        metrics.update({k: v for k, v in temporal.items() if not k.endswith("_mask")})
    return metrics


REPORT_COLUMNS = [
    ("Macro F1", "macro_f1"),
    ("Weighted F1", "weighted_f1"),
    ("Accuracy", "accuracy"),
    ("Detection Rate", "detection_rate"),
    ("False Alarm Rate", "false_alarm_rate"),
    ("Causal Rate", "causal_rate"),
    ("Regression Rate", "regression_rate"),
]


def aggregate_runs(runs: dict[str, list[dict]]) -> pd.DataFrame:
    """
    Args:
        runs: model name -> list of metric dicts (one per seed).

    Returns:
        One row per model with "<Metric>" (mean) and "<Metric> Std" columns, sorted by macro F1.
    """
    rows = []
    for model, metric_list in runs.items():
        row = {"Model": model, "Runs": len(metric_list)}
        for column, key in REPORT_COLUMNS:
            values = [m[key] for m in metric_list if key in m]
            if not values:
                continue
            row[column] = float(np.mean(values))
            row[f"{column} Std"] = float(np.std(values))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
