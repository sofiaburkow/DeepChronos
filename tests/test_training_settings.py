"""How the LSTM of DeepChronos is trained: alone first (lstm_detector), and with its own error next to the logic's."""

import json

import pytest
import torch

from src.datasets import DARPADataset
from src.models import DETECTOR
from src.models.deepchronos import build_deepchronos, joint_loss, query_loss
from src.run import train_and_test
from src.run.train_and_test import load_split, main, run_name
from src.utils.settings import PAPER_PRETRAINED_NET, PAPER_TRAINING, TRAINED, get_arguments
from src.utils.trainer import Trainer
from src.utils.variables import DEFAULT_PRETRAINED_FOLDER
from tests.test_history_settings import attribute_names, built

PRETRAINED = "deepchronos_temp_pretrained"


def test_the_name_of_a_run_says_how_it_was_trained():
    """Runs with another training never share their outputs, and those of the paper keep their name."""
    paper = "m_base_w100_seed1"
    file = DEFAULT_PRETRAINED_FOLDER / PAPER_PRETRAINED_NET["ait"]
    assert run_name("m", 100, 1, pretrained_net=file, **PAPER_TRAINING) == paper
    assert run_name("m", 100, 1, learning_rate=1e-4, epochs=10) == f"{paper}_lr-0.0001_epochs-10"
    assert run_name("m", 100, 1, pretrained_net=TRAINED, lstm_loss=1.0, label_set="corrected") \
        == f"{paper}_net-trained_lstmloss-1_corrected"
    names = {run_name("m", 100, 1, **{setting: value}) for setting, value in
             [("epochs", 10), ("epochs", 50), ("learning_rate", 1e-4), ("learning_rate", 1e-5), ("batch_size", 32),
              ("lstm_loss", 1.0), ("lstm_loss", 0.5), ("pretrained_net", TRAINED)]}
    assert len(names) == 8


@pytest.mark.parametrize("wrong", [
    "--model lstm_multiclass --train_lstm_loss 1",
    "--model lstm_detector --train_lstm_loss 1",
    f"--model {PRETRAINED} --train_lstm_loss -1",
    f"--model {PRETRAINED} --train_lstm_loss inf",
    "--model deepchronos_temp_endtoend --model_pretrained_net trained",
    "--model lstm_detector --data_history network",
])
def test_wrong_options_are_refused(wrong):
    with pytest.raises(SystemExit):
        get_arguments(wrong.split())


@pytest.mark.parametrize("signs, corrected", [("v1", True), ("v2", False)])
def test_the_own_error_corrects_the_lstm_on_the_flows_that_the_logic_settles(signs, corrected):
    """Benign flows without any sign: v1 leaves them to the LSTM, v2 refuses them whatever the LSTM says."""
    torch.manual_seed(0)
    names = attribute_names("ait")
    model = build_deepchronos("ait", "temp", 6, 5, names, history="network", leak="anytime", phase_by="signs", signs=signs)
    batch = torch.randn(4, 5, 6), torch.zeros(4, len(names)), torch.zeros(4, dtype=torch.long)

    def correction(loss):
        model.zero_grad()
        loss(model, *batch).backward()
        return max(p.grad.abs().max().item() for p in model.parameters())

    assert (correction(joint_loss(0.0)) > 1e-6) == corrected
    assert correction(joint_loss(1.0)) > 1e-6


@pytest.mark.parametrize("phase_by, signs", [("signs", "v2"), ("lstm", "v2")])
def test_the_joint_loss_is_the_sum_of_the_two_errors(phase_by, signs):
    torch.manual_seed(0)
    names = attribute_names("ait")
    model = build_deepchronos("ait", "temp", 6, 5, names, history="network", leak="anytime", phase_by=phase_by, signs=signs)
    windows, attributes = torch.randn(64, 5, 6), torch.randint(0, 2, (64, len(names))).float()
    labels = torch.randint(0, 5, (64,))
    own = model.network(windows)
    # The LSTM names the phases with phase_by lstm, otherwise it only says benign or malicious
    right = own[torch.arange(64), labels if phase_by == "lstm" else (labels > 0).long()]
    expected = query_loss(model(windows, attributes), labels) - 0.5 * torch.log(right + 1e-12).mean()
    assert torch.allclose(joint_loss(0.5)(model, windows, attributes, labels), expected)
    # Weight 0 is the training of the paper
    assert torch.equal(joint_loss(0.0)(model, windows, attributes, labels), query_loss(model(windows, attributes), labels))


def test_the_trainer_uses_the_loss_of_the_batch():
    """Without batch_loss the training is the usual one; with it, that loss replaces loss_fn."""
    def train(**kwargs):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 2)
        trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1), torch.nn.CrossEntropyLoss(),
                          torch.device("cpu"), **kwargs)
        batches = [(torch.randn(8, 3), torch.randint(0, 2, (8,))) for _ in range(3)]
        return trainer.train_epoch(batches), model.weight.detach().clone()

    usual = train()
    same = train(batch_loss=lambda model, x, y: torch.nn.functional.cross_entropy(model(x), y))
    double = train(batch_loss=lambda model, x, y: 2 * torch.nn.functional.cross_entropy(model(x), y))
    assert usual[0] == pytest.approx(same[0]) and torch.allclose(usual[1], same[1])
    assert not torch.allclose(usual[1], double[1])


def test_the_detector_learns_malicious_or_not():
    """Its labels are 0 and 1, on the same windows as the other models."""
    phases = built(DARPADataset, "s1_inside", 10).labels
    labels = load_split(get_arguments(["--dataset", "darpa", "--model", DETECTOR]), "test").labels
    assert torch.equal(labels, (phases > 0).long()) and set(labels.tolist()) == {0, 1}


def test_a_pretrained_model_starts_from_the_detector_of_its_seed(tmp_path, monkeypatch):
    """--model_pretrained_net trained: the detector is trained first if it is missing, never again."""
    built(DARPADataset, "s1_inside", 10)
    monkeypatch.setitem(train_and_test.PAPER_TRAINING, "epochs", 0)      # the detector keeps its initial weights
    options = ["--dataset", "darpa", "--model", PRETRAINED, "--data_history", "network", "--logic_phase_by", "signs",
               "--model_pretrained_net", "trained", "--train_epochs", "0", "--train_device", "cpu",
               "--output_dir", str(tmp_path)]
    folder = tmp_path / "darpa/s1_inside/main_table"
    weights = {}
    for seed in (1, 2):
        main([*options, "--train_seed", str(seed)])
        detector = torch.load(folder / f"{DETECTOR}/models/{DETECTOR}_base_w10_seed{seed}.pth")
        run = f"{PRETRAINED}_base_w10_seed{seed}_history-network_by-signs-v2_net-trained"
        weights[seed] = torch.load(folder / f"{PRETRAINED}/models/{run}.pth")
        assert weights[seed].keys() == {f"network.{key}" for key in detector}
        assert all(torch.equal(weights[seed][f"network.{key}"], detector[key]) for key in detector)
        assert json.loads((folder / f"{PRETRAINED}/configs/{run}.json").read_text())["start_net"].endswith(
            f"{DETECTOR}_base_w10_seed{seed}.pth")
    assert not all(torch.equal(weights[1][key], weights[2][key]) for key in weights[1])

    # A mark on the detector shows that another fine-tuning uses it as it is
    path = folder / f"{DETECTOR}/models/{DETECTOR}_base_w10_seed1.pth"
    marked = {key: value + 1 for key, value in torch.load(path).items()}
    torch.save(marked, path)
    main([*options, "--train_seed", "1", "--train_learning_rate", "0.0001"])
    tuned = torch.load(folder / f"{PRETRAINED}/models/{run.replace('seed2', 'seed1')}_lr-0.0001.pth")
    assert all(torch.equal(tuned[f"network.{key}"], marked[key]) for key in marked)
