"""
Equivalence with the original (paper) runs of the LSTM baselines.

Uses the artifacts of the main-branch runs (gitignored, present only on machines that have
them): experiments/<dataset>/<scenario>/logic_study/baselines/{predictions,models,metrics}
and reports/<dataset>/<scenario>/logic_study/avg_metrics.csv.

    1. the rebuilt test split has the same windows and labels as the paper's runs;
    2. the paper's checkpoints reproduce their stored predictions on the rebuilt windows
       (so the network inputs are the same);
    3. the evaluation code reproduces the paper's averaged metrics from the stored predictions.

Run with: uv run pytest -m golden
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets import get_dataset_class
from src.evaluation.report import aggregate_runs, evaluate_predictions
from src.evaluation.temporal import flow_start_times, phase_start_times
from src.models.neural import build_lstm
from src.utils.variables import PATH_REPO


pytestmark = pytest.mark.golden

# (dataset, scenario, window, name of the dataset folder in the original experiments/)
CASES = [("darpa", "s1_inside", 10, "darpa2000"), ("ait", "santos", 100, "aitv2")]


def baseline_dir(case) -> Path:
    dataset, scenario, _, original_name = case
    return PATH_REPO / "experiments" / original_name / scenario / "logic_study" / "baselines"


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def case(request):
    if not (baseline_dir(request.param) / "predictions").exists():
        pytest.skip("original experiment artifacts not available")
    return request.param


@pytest.fixture(scope="module")
def test_set(case):
    dataset, scenario, window, _ = case
    return get_dataset_class(dataset)(scenario=scenario, split="test", window_size=window, data_mode="torch")


def stored_predictions(case):
    files = sorted((baseline_dir(case) / "predictions").glob("*.npz"))
    assert files, "no stored predictions"
    return {f.stem: np.load(f) for f in files}


def checkpoint_for(case, run_name: str):
    models = baseline_dir(case) / "models"
    for candidate in (models / f"{run_name}.pth", models / f"{run_name.removesuffix('_x_x')}.pth"):
        if candidate.exists():
            return candidate
    return None


def test_test_windows_match_paper(case, test_set):
    for name, ref in stored_predictions(case).items():
        np.testing.assert_array_equal(ref["flow_idx"], test_set.flow_idx, err_msg=f"{name}: window indices")
        np.testing.assert_array_equal(ref["y_true"], test_set.labels.numpy(), err_msg=f"{name}: labels")


def test_checkpoints_reproduce_predictions(case, test_set):
    checked = 0
    for name, ref in stored_predictions(case).items():
        ckpt = checkpoint_for(case, name)
        if ckpt is None:
            continue
        mode = "ensemble" if name.startswith("ensemble") else "multiclass"
        model = build_lstm(mode, input_dim=test_set.num_features, num_classes=test_set.num_classes)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(test_set), 4096):
                idx = np.arange(start, min(start + 4096, len(test_set)))
                preds.append(model(torch.from_numpy(test_set.materialize_windows(idx))).argmax(1))
        y_pred = torch.cat(preds).numpy()
        mismatches = int((y_pred != ref["y_pred"]).sum())
        assert mismatches == 0, f"{name}: {mismatches} predictions differ"
        checked += 1
    assert checked > 0, "no checkpoint found"


def test_metrics_reproduce_paper_report(case, test_set):
    dataset, scenario, _, original_name = case
    meta = pd.read_pickle(test_set.meta_path)
    times = flow_start_times(meta, dataset)
    phase_starts = phase_start_times(meta["phase"].to_numpy(), times)

    runs = {}
    for name, ref in stored_predictions(case).items():
        stored = json.loads((baseline_dir(case) / "metrics" / f"{name}.json").read_text())
        metrics = evaluate_predictions(
            ref["y_true"], ref["y_pred"], times=times.iloc[ref["flow_idx"]].reset_index(drop=True),
            phase_starts=phase_starts,
        )
        for key in ("macro_f1", "accuracy", "false_alarm_rate", "detection_rate"):
            assert metrics[key] == pytest.approx(stored[key], abs=1e-12), f"{name}: {key}"
        runs.setdefault("_".join(name.split("_")[:-2]), []).append(metrics)

    ours = aggregate_runs(runs).set_index("Model")
    paper = pd.read_csv(PATH_REPO / "reports" / original_name / scenario / "logic_study" / "avg_metrics.csv")
    paper = paper.set_index("Model").loc[ours.index]
    columns = [c for c in paper.columns if c in ours.columns]
    pd.testing.assert_frame_equal(ours[columns], paper[columns], check_exact=False, rtol=1e-9, atol=1e-12)
