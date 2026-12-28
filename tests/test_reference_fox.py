"""
AIT fox against the paper's generalizability study (window 10), whose artifacts are in experiments/
(gitignored, tag paper-original):

    1. every flow has the label, the protocol, the port and the history of the paper's build, in its order;
    2. the test split is the one of the paper;
    3. the paper's LSTM trained on santos gives its stored prediction for every window of fox;
    4. the paper's DeepChronos networks trained on fox give the class and the probability that
       DeepProbLog saved for every test flow;
    5. the paper's LSTM trained on fox gives its stored predictions, except for 244 test flows (0.2%).

The differences of 5 are not explained. They do not come from the data (3 and 4 are exact) nor from
rounding (float64, MPS and small changes of the weights give the same 244).

Run with: uv run pytest -m golden
"""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets.ait import AITDataset
from src.models.deepchronos import build_deepchronos
from src.models.neural import build_lstm
from src.utils.trainer import get_device
from src.utils.variables import DEFAULT_DATASETS_FOLDER, PATH_REPO
from tests.test_reference_deepchronos import check_attributes, check_saved_answers


pytestmark = pytest.mark.golden

STUDY = PATH_REPO / "experiments" / "aitv2"
WINDOW = 10


def artifact(scenario: str, pattern: str):
    files = sorted((STUDY / scenario / "generalizability_study").glob(pattern))
    if not files:
        pytest.skip("original experiment artifacts not available")
    return files[0]


@pytest.fixture(scope="module")
def fox():
    if not (DEFAULT_DATASETS_FOLDER / "ait/fox/all_flows_behavioral.csv").exists():
        pytest.skip("fox not built")
    return {s: AITDataset(scenario="fox", split=s, window_size=WINDOW, data_mode="deeplog") for s in ("train", "test")}


@pytest.fixture(scope="module")
def paper_flows():
    """The context of every flow of fox (from the 10th), as cached by the paper's code."""
    with open(artifact("santos_fox", "deepproblog/cache/ait_temp_context_w10_full_test.pkl"), "rb") as f:
        rows = pickle.load(f)
    df = pd.DataFrame(rows).set_index("orig_index")
    return df.assign(dport=df["dport"].astype(int))[["phase", "local_orig", "local_resp", "dport", "protocol"]]


def predictions(checkpoint, features, starts, classes):
    model = build_lstm("multiclass", input_dim=features.shape[1], num_classes=classes)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    out = []
    with torch.no_grad():
        for batch in np.array_split(starts, max(1, len(starts) // 8192)):
            out.append(model(torch.from_numpy(features[batch[:, None] + np.arange(WINDOW)])).argmax(1))
    return torch.cat(out).numpy()


def test_flows_equal_the_paper(fox, paper_flows):
    meta = pd.read_pickle(fox["test"].meta_path)
    assert len(meta) == 471234
    ours = pd.DataFrame({
        "phase": meta["phase"], "local_orig": (meta["local_orig"] == "T").astype(int),
        "local_resp": (meta["local_resp"] == "T").astype(int), "dport": meta["dport"].astype(int),
        "protocol": meta["proto"].map({"icmp": 1, "tcp": 6, "udp": 17}).fillna(0).astype(int),
    }).iloc[WINDOW - 1 :]
    pd.testing.assert_frame_equal(ours, paper_flows.sort_index(), check_dtype=False, check_names=False)


def test_split_equals_the_paper(fox):
    stored = np.load(artifact("fox", "baselines/predictions/multiclass_*.npz"))
    np.testing.assert_array_equal(stored["flow_idx"], fox["test"].flow_idx)
    np.testing.assert_array_equal(stored["y_true"], fox["test"].labels.numpy())


def test_santos_model_gives_its_predictions_on_fox(fox):
    santos = AITDataset(scenario="santos", split="train", window_size=WINDOW)
    ours = AITDataset(scenario="fox", split="test", window_size=WINDOW, transform_pipeline=santos.transform_pipeline)
    stored = np.load(artifact("santos_fox", "baselines/predictions/multiclass_*.npz"))
    assert len(stored["flow_idx"]) == 471234 - WINDOW + 1      # every window of fox
    y_pred = predictions(artifact("santos_fox", "baselines/models/multiclass_*.pth"), ours.flow_features,
                         stored["flow_idx"] - WINDOW + 1, 5)
    np.testing.assert_array_equal(stored["y_pred"], y_pred)


@pytest.mark.parametrize("split", ["train", "test"])
def test_attributes_equal_the_paper(fox, split):
    check_attributes(fox[split], artifact("fox", f"deepproblog/cache/ait_temp_context_w10_full_{split}.pkl"))


@pytest.mark.parametrize("training", ["endtoend", "pretrained"])
def test_paper_deepchronos_gives_the_saved_answers(fox, training):
    data, device = fox["test"], get_device("auto")
    checkpoint = artifact("fox", f"deepproblog/models/ait_temp_context_{training}_*.pth")
    model = build_deepchronos("ait", "temp_context", input_dim=data.num_features, num_classes=data.num_classes,
                              attribute_names=data.attribute_names).to(device).eval()
    check_saved_answers(model, data, checkpoint.parent.parent, checkpoint.stem, device)


def test_fox_model_gives_its_predictions(fox):
    stored = np.load(artifact("fox", "baselines/predictions/multiclass_*.npz"))
    ours = predictions(artifact("fox", "baselines/models/multiclass_*.pth"), fox["test"].flow_features, fox["test"].t, 5)
    assert (ours != stored["y_pred"]).sum() == 244     # known, see 5 in the module docstring
