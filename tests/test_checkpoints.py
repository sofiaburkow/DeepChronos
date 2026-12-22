"""Continuing a training that stopped (src/utils/checkpoints.py, Trainer.fit)."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.datasets import WindowBatcher
from src.models import import_model
from src.utils.others import set_seed
from src.utils.trainer import Trainer


SETTINGS = {"dataset": "toy", "model": "lstm", "seed": 0}


def toy_dataset(n_flows=240, n_features=6, window=5):
    """Flows with imbalanced labels, drawn from a generator of their own (not the global RNG)."""
    g = torch.Generator().manual_seed(42)
    t = np.arange(n_flows - window + 1)
    labels = torch.multinomial(torch.tensor([0.7, 0.2, 0.1]), len(t), replacement=True, generator=g)
    return SimpleNamespace(features=torch.randn(n_flows, n_features, generator=g), t=t, labels=labels,
                           window_size=window)


def new_training(model_name, seed=0):
    set_seed(seed)
    dataset = toy_dataset()
    batches = WindowBatcher(dataset, batch_size=16, device="cpu", sampling="weighted")
    model = import_model(model_name, input_dim=dataset.features.shape[1], num_classes=3)
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=1e-3), torch.nn.CrossEntropyLoss(),
                      torch.device("cpu"))
    return trainer, batches


def weights(trainer):
    return {k: v.clone() for k, v in trainer.model.state_dict().items()}


def same_weights(trainer, expected):
    return all(torch.equal(v, expected[k]) for k, v in trainer.model.state_dict().items())


class KilledDuringEpoch:
    """Batches of a WindowBatcher; the process is 'killed' in the middle of the given epoch."""

    def __init__(self, batches, epoch):
        self.batches, self.epoch, self.epochs_started = batches, epoch, 0

    def __iter__(self):
        self.epochs_started += 1
        for i, batch in enumerate(self.batches):
            if self.epochs_started == self.epoch and i == 3:
                raise KeyboardInterrupt
            yield batch


def a_new_process():
    """Other random states, as in a new process: the checkpoint must restore them."""
    random.seed(999), np.random.seed(999), torch.manual_seed(999)


@pytest.mark.parametrize("model_name", ["lstm_multiclass", "lstm_ensemble"])
def test_a_killed_training_continues_as_if_it_had_never_stopped(tmp_path, model_name):
    trainer, batches = new_training(model_name)
    uninterrupted_history = trainer.fit(batches, epochs=4)
    uninterrupted = weights(trainer)

    checkpoint = tmp_path / "last.pt"
    trainer, batches = new_training(model_name)
    with pytest.raises(KeyboardInterrupt):
        trainer.fit(KilledDuringEpoch(batches, epoch=3), epochs=4, checkpoint=checkpoint, settings=SETTINGS)

    a_new_process()
    trainer, batches = new_training(model_name, seed=7)  # another initialisation, replaced by the checkpoint
    history = trainer.fit(batches, epochs=4, checkpoint=checkpoint, settings=SETTINGS)

    assert history.resumed_at == [3]  # epoch 3, in progress when killed, is trained again
    assert history.train_loss == uninterrupted_history.train_loss
    assert same_weights(trainer, uninterrupted)


def test_a_finished_training_is_not_trained_again(tmp_path):
    trainer, batches = new_training("lstm_multiclass")
    trainer.fit(batches, epochs=2, checkpoint=tmp_path / "last.pt", settings=SETTINGS)
    final = weights(trainer)
    trainer, batches = new_training("lstm_multiclass", seed=7)
    history = trainer.fit(batches, epochs=2, checkpoint=tmp_path / "last.pt", settings=SETTINGS)
    assert len(history.train_loss) == 2 and history.resumed_at == []
    assert same_weights(trainer, final)


def from_scratch(epochs=2):
    trainer, batches = new_training("lstm_multiclass")
    history = trainer.fit(batches, epochs=epochs)
    return history, weights(trainer)


def test_a_checkpoint_of_other_settings_is_replaced_by_a_training_from_scratch(tmp_path):
    expected_history, expected = from_scratch()
    trainer, batches = new_training("lstm_multiclass", seed=7)
    trainer.fit(batches, epochs=1, checkpoint=tmp_path / "last.pt", settings=SETTINGS)

    trainer, batches = new_training("lstm_multiclass")
    history = trainer.fit(batches, epochs=2, checkpoint=tmp_path / "last.pt", settings={**SETTINGS, "seed": 1})
    assert history.resumed_at == [] and history.train_loss == expected_history.train_loss
    assert same_weights(trainer, expected)


def test_an_unreadable_checkpoint_is_replaced_by_a_training_from_scratch(tmp_path):
    expected_history, expected = from_scratch()
    (tmp_path / "last.pt").write_bytes(b"\x00" * 100)  # e.g. a file the disk never received

    trainer, batches = new_training("lstm_multiclass")
    history = trainer.fit(batches, epochs=2, checkpoint=tmp_path / "last.pt", settings=SETTINGS)
    assert history.resumed_at == [] and history.train_loss == expected_history.train_loss
    assert same_weights(trainer, expected)
