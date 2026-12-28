"""
DeepChronos against the original (paper) runs in DeepProbLog.

Uses the artifacts of the main-branch runs (gitignored, present only on machines that have them),
experiments/<dataset>/<scenario>/logic_study/deepproblog/{cache,models,errors,correct}:

    1. the attributes of every training and test flow are those of the original runs;
    2. with the paper's network weights, DeepChronos gives the class and the probability that
       DeepProbLog saved for every test flow.

Run with: uv run pytest -m golden
"""

import io
import json
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.datasets import WindowBatcher, get_dataset_class
from src.models.deepchronos import LOGICS, build_deepchronos
from src.utils.trainer import get_device
from src.utils.variables import PATH_REPO


pytestmark = pytest.mark.golden

CASES = {"darpa": ("s1_inside", 10, "darpa2000/s1_inside"), "ait": ("santos", 100, "aitv2/santos")}
PROTOCOL_NUMBERS = {"icmp": 1, "tcp": 6, "udp": 17}


def original_dir(dataset: str) -> Path:
    path = PATH_REPO / "experiments" / CASES[dataset][2] / "logic_study" / "deepproblog"
    if not path.exists():
        pytest.skip("original experiment artifacts not available")
    return path


def load(dataset: str, split: str):
    scenario, window, _ = CASES[dataset]
    return get_dataset_class(dataset)(scenario=scenario, split=split, window_size=window, data_mode="deeplog")


def check_attributes(data, cache: Path):
    """The attributes of every flow equal those that the original code cached (a list of dicts, one per window)."""
    original = pickle.loads(cache.read_bytes())
    assert len(original) == len(data)
    np.testing.assert_array_equal(data.labels.numpy(), [d["phase"] for d in original])

    flags = np.array([list(d["flags"].values()) for d in original])
    expected = {f"phase{p + 1}_seen": flags[:, p] for p in range(flags.shape[1])}
    expected["home_orig"] = np.array([d["local_orig"] for d in original])
    expected["home_resp"] = np.array([d["local_resp"] for d in original])
    protocol = np.array([d["protocol"] for d in original])
    expected.update({name: protocol == PROTOCOL_NUMBERS[name] for name in data.PROTOCOL_ATTRIBUTES})
    port = np.array([d["dport"] for d in original])
    expected.update({name: (port >= a) & (port <= b) for name, (a, b) in data.PORT_ATTRIBUTES.items()})

    assert set(expected) == set(data.attribute_names)
    for column, name in enumerate(data.attribute_names):
        np.testing.assert_array_equal(data.attributes[:, column].numpy(), expected[name], err_msg=name)


def saved_answers(folder: Path, run: str) -> tuple[list[str], np.ndarray]:
    """Class and probability that DeepProbLog gave to every test flow, in the order of the test set."""
    records = [r for kind in ("errors", "correct") for r in json.loads((folder / kind / f"{run}.json").read_text())]
    records.sort(key=lambda r: r["index"])

    def number(value):  # a float, or the text "tensor(0.8828, grad_fn=...)"
        return float(re.search(r"\(([-\d.e]+)", value).group(1)) if isinstance(value, str) else float(value)

    return [r["predicted"] for r in records], np.array([number(r["confidence"]) for r in records])


def check_saved_answers(model, data, folder: Path, run: str, device):
    """With the network of a saved run, `model` gives the class and the probability saved for every test flow."""
    with zipfile.ZipFile(folder / "models" / f"{run}.pth") as archive:
        state = torch.load(io.BytesIO(archive.read("net1")), map_location="cpu")["model_state_dict"]
    model.network.load_state_dict(state)
    parts = []
    with torch.no_grad():
        for windows, attributes, _ in WindowBatcher(data, 1024, device):
            parts.append(model(windows, attributes).cpu())
    probabilities, predicted = torch.cat(parts).max(dim=1)
    names, confidence = saved_answers(folder, run)
    assert [data.class_names[c] for c in predicted] == names, run
    # the original saved some probabilities rounded to 4 digits
    np.testing.assert_allclose(probabilities.numpy(), confidence, rtol=0, atol=1e-4, err_msg=run)


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("dataset", ["darpa", "ait"])
def test_attributes_are_those_of_the_original_runs(dataset, split):
    cache = original_dir(dataset) / "cache" / f"{dataset}_temp_context_w{CASES[dataset][1]}_full_{split}.pkl"
    check_attributes(load(dataset, split), cache)


@pytest.mark.parametrize("logic", LOGICS)
@pytest.mark.parametrize("dataset", ["darpa", "ait"])
def test_paper_networks_give_the_saved_answers(dataset, logic):
    folder = original_dir(dataset)
    device = get_device("auto")
    data = load(dataset, "test")
    model = build_deepchronos(dataset, logic, input_dim=data.num_features, num_classes=data.num_classes,
                              attribute_names=data.attribute_names).to(device).eval()
    runs = sorted(f.stem for training in ("endtoend", "pretrained")
                  for f in (folder / "models").glob(f"{dataset}_{logic}_{training}_*.pth")
                  if (folder / "errors" / f"{f.stem}.json").exists())
    assert len(runs) >= 6
    for run in runs:
        check_saved_answers(model, data, folder, run, device)
