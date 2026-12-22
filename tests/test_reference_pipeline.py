"""
The processed data equals the output of the original windowing code (main branch,
src/feature_engineering/windowing.py) run on the same behavioral flows.

The original code materialises every window in memory (float64), so this runs on the
w10 settings only (AIT w100 is covered by test_reference_lstm.py through the paper's
checkpoints and stored predictions).

The original windowing sorts by start_time with an unstable sort, whose order of equal start
times depends on the CPU (the paper's data was built on x86-64 with AVX2). The test runs the
original code with the sort of src/datasets at that step (stable, with the tie-order reference
of the scenario, if any), which gives the original order on any machine.

Run with: uv run pytest -m golden
"""

import numpy as np
import pytest

import src.feature_engineering.windowing as original_windowing
from src.datasets import get_dataset_class
from src.utils.variables import DEFAULT_DATASETS_FOLDER
from src.feature_engineering.windowing import process_data


pytestmark = pytest.mark.golden

CASES = [("darpa", "s1_inside", 10), ("ait", "santos", 10)]


@pytest.mark.parametrize("dataset,scenario,window", CASES, ids=lambda c: str(c))
def test_windows_equal_original_pipeline(dataset, scenario, window, tmp_path, monkeypatch):
    cls = get_dataset_class(dataset)
    behavioral = DEFAULT_DATASETS_FOLDER / cls.data_folder / scenario / "all_flows_behavioral.csv"
    if not behavioral.exists():  # before the dataset is created, which would download and build it
        pytest.skip("dataset not built")
    splits = {s: cls(scenario=scenario, split=s, window_size=window, data_mode="torch") for s in ("train", "test")}
    monkeypatch.setattr(original_windowing, "sort_by_time", lambda df: splits["train"]._sort_flows(df, "windows"))

    # Original pipeline: same input file, seed 123, ratio 0.7
    process_data(data_path=behavioral, out_dir=tmp_path, feature_group="base", window_size=window, split_ratio=0.7, seed=123)
    out = tmp_path / f"w{window}"

    for split, ds in splits.items():
        X_orig = np.load(out / f"X_{split}.npy", allow_pickle=True)
        np.testing.assert_array_equal(np.load(out / f"t_{split}.npy"), ds.t, err_msg=f"{split}: window starts")
        np.testing.assert_array_equal(np.load(out / f"y_{split}.npy"), ds.labels.numpy(), err_msg=f"{split}: labels")
        # The original loader casts windows to float32 before training
        np.testing.assert_array_equal(X_orig.astype(np.float32), ds.materialize_windows(), err_msg=f"{split}: windows")
        for key in ("src_ip", "dst_ip", "dport", "proto", "local_orig", "local_resp", "start_time", "orig_index"):
            orig = np.load(out / f"{key}_{split}.npy", allow_pickle=True)
            ours = ds.logic_features[key]
            assert (orig.astype(str) == ours.astype(str)).all(), f"{split}: logic feature {key}"
