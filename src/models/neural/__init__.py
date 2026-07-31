import torch.nn as nn
from .lstm import LSTMClassifier, EnsembleLSTMClassifier

ALLOWED_MODES = ["single", "ensemble"]


def import_lstm(dataset: str = "ait", scenario: str = "fox", mode: str = "single") -> nn.Module:
    assert mode in ALLOWED_MODES, f"LSTM import mode '{mode}' not recognized, it should be in {ALLOWED_MODES}!"
    if mode == "single":
        return LSTMClassifier(input_dim=55,
                              hidden_dim=64,
                              output_dim=2,
                              with_softmax=False)
    elif mode == "ensemble":
        return EnsembleLSTMClassifier(input_dim=55,
                                    n_networks=5,
                                    hidden_dim=64,
                                    output_dim=2,
                                    with_softmax=False)
    else:
        raise RuntimeError("Something went wrong with the execution of the import_lstm method!")