"""The neural networks: the two LSTM baselines of the paper, and the LSTM inside DeepChronos, also trained alone."""

import torch.nn as nn

from .lstm import EnsembleLSTMClassifier, LSTMClassifier


LSTM_MODES = ("multiclass", "ensemble", "detector")


def build_lstm(mode: str, input_dim: int, num_classes: int, hidden_dim: int = 64) -> nn.Module:
    """
    Networks trained without logic, which return logits. The two baselines of the paper predict the
    attack step directly (benign + phases):
        multiclass: one LSTM + MLP head.
        ensemble:   one LSTM per attack phase, hidden states concatenated + MLP head.
    The third is the LSTM of DeepChronos, with the same weights:
        detector:   one LSTM + MLP head, benign or malicious.
    """
    if mode in ("multiclass", "detector"):
        return LSTMClassifier(input_dim=input_dim, hidden_dim=hidden_dim, with_softmax=False,
                              output_dim=2 if mode == "detector" else num_classes)
    if mode == "ensemble":
        return EnsembleLSTMClassifier(
            input_dim=input_dim,
            n_networks=num_classes - 1,
            hidden_dim=hidden_dim,
            output_dim=num_classes,
            with_softmax=False,
        )
    raise ValueError(f"Unknown LSTM mode {mode!r}, expected one of {LSTM_MODES}")
