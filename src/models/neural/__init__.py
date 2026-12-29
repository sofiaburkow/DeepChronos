"""The neural networks: the two LSTM baselines of the paper, and the LSTM inside DeepChronos."""

import torch.nn as nn

from .lstm import EnsembleLSTMClassifier, LSTMClassifier


LSTM_MODES = ("multiclass", "ensemble")


def build_lstm(mode: str, input_dim: int, num_classes: int, hidden_dim: int = 64) -> nn.Module:
    """
    Neural baselines of the paper. Both predict the attack step directly (benign + phases)
    and return logits.
        multiclass: one LSTM + MLP head.
        ensemble:   one LSTM per attack phase, hidden states concatenated + MLP head.
    """
    if mode == "multiclass":
        return LSTMClassifier(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=num_classes, with_softmax=False)
    if mode == "ensemble":
        return EnsembleLSTMClassifier(
            input_dim=input_dim,
            n_networks=num_classes - 1,
            hidden_dim=hidden_dim,
            output_dim=num_classes,
            with_softmax=False,
        )
    raise ValueError(f"Unknown LSTM mode {mode!r}, expected one of {LSTM_MODES}")
