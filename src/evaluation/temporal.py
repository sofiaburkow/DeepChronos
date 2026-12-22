"""
Temporal consistency metrics of the paper (notebooks/experiments/temporal_metrics.py).

For every wrong prediction of attack phase p at time t (the start time of the window's
last flow), with phase_start[k] the first time phase k occurs in the test scenario:

    causal violation:      p >= 2 and t < phase_start[p - 1]
                           (a phase is predicted before its predecessor ever happened)
    regression violation:  p >= 1, not causal, and t >= phase_start[p + 1]
                           (an earlier phase is predicted after the next one started)

CVR = #causal / #wrong and RVR = #regression / #wrong (rates over the wrong predictions).
"""

import numpy as np
import pandas as pd


def flow_start_times(meta: pd.DataFrame, dataset: str) -> pd.Series:
    """Start time of every flow as datetime, computed as in the original analysis notebooks."""
    if dataset == "darpa":
        # logic_study.ipynb: datetimes relative to the first flow
        sim_start = meta["start_time"].min()
        return pd.to_datetime(pd.to_datetime(meta["start_time"], unit="s", origin=sim_start), unit="s")
    if "start_time_dt" in meta.columns:
        return pd.to_datetime(meta["start_time_dt"], errors="coerce")
    return pd.to_datetime(meta["start_time"], unit="s")


def phase_start_times(phases: np.ndarray, times: pd.Series) -> dict[int, pd.Timestamp]:
    """First occurrence of every phase (including 0) in the scenario."""
    df = pd.DataFrame({"phase": np.asarray(phases), "t": times.to_numpy()})
    return df.groupby("phase")["t"].min().to_dict()


def temporal_consistency(
    y_true: np.ndarray, y_pred: np.ndarray, times: pd.Series, phase_starts: dict[int, pd.Timestamp]
) -> dict:
    """
    Args:
        y_true, y_pred: phase labels of the evaluated windows.
        times: start time of the last flow of each evaluated window.
        phase_starts: output of phase_start_times on the whole test scenario.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    t = pd.to_datetime(pd.Series(np.asarray(times))).to_numpy()
    never = np.datetime64("NaT")

    def start_of(phases):
        return np.array([phase_starts.get(int(p), never) for p in phases], dtype="datetime64[ns]")

    prev_start = start_of(y_pred - 1)
    next_start = start_of(y_pred + 1)
    # Comparisons with NaT are False, as the membership test of the original code
    causal = (y_pred >= 2) & (t < prev_start)
    regression = (y_pred >= 1) & (t >= next_start)

    wrong = y_true != y_pred
    num_wrong = int(wrong.sum())
    num_causal = int((wrong & causal).sum())
    num_regression = int((wrong & ~causal & regression).sum())
    return {
        "num_wrong": num_wrong,
        "num_causal": num_causal,
        "num_regression": num_regression,
        "error_rate": num_wrong / len(y_true) if len(y_true) else 0.0,
        "causal_rate": num_causal / num_wrong if num_wrong else 0.0,
        "regression_rate": num_regression / num_wrong if num_wrong else 0.0,
        "causal_mask": wrong & causal,
        "regression_mask": wrong & ~causal & regression,
    }
