"""Causal / regression violations as defined in the paper (notebooks/experiments/temporal_metrics.py)."""

import numpy as np
import pandas as pd

from src.evaluation.temporal import phase_start_times, temporal_consistency


def test_causal_and_regression_violations():
    # Scenario: phase 1 starts at t=10, phase 2 at t=20, phase 3 at t=30 (benign throughout)
    phases = np.array([0, 1, 2, 3])
    times = pd.Series(pd.to_datetime([0, 10, 20, 30], unit="s"))
    starts = phase_start_times(phases, times)

    t = pd.Series(pd.to_datetime([5, 15, 25, 35, 15, 40, 12], unit="s"))
    y_true = np.array([0, 1, 2, 3, 0, 3, 1])
    y_pred = np.array([3, 3, 1, 2, 0, 3, 1])
    # 0: phase 3 at t=5, before phase 2 started           -> causal
    # 1: phase 3 at t=15, before phase 2 started          -> causal
    # 2: phase 1 at t=25, after phase 2 started           -> regression
    # 3: phase 2 at t=35, after phase 3 started           -> regression
    # 4-6: correct predictions                            -> not counted
    result = temporal_consistency(y_true, y_pred, t, starts)
    assert result["num_wrong"] == 4
    assert result["num_causal"] == 2
    assert result["num_regression"] == 2
    assert result["causal_rate"] == 0.5 and result["regression_rate"] == 0.5


def test_last_phase_cannot_regress_and_first_cannot_violate_causality():
    phases = np.array([0, 1, 2])
    times = pd.Series(pd.to_datetime([0, 10, 20], unit="s"))
    starts = phase_start_times(phases, times)
    t = pd.Series(pd.to_datetime([1, 30], unit="s"))
    # phase 1 predicted before phase 1 starts: not causal (no predecessor);
    # phase 2 (last phase) predicted late: no next phase, not a regression
    result = temporal_consistency(np.array([0, 0]), np.array([1, 2]), t, starts)
    assert result["num_wrong"] == 2
    assert result["num_causal"] == 0 and result["num_regression"] == 0
