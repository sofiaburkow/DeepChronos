"""
Model registry. Imports are lazy so that each model family only needs its own dependencies
(e.g. the LSTM baselines do not need DeepLog or DeepProbLog installed).
"""

import torch.nn as nn


NEURAL_MODELS = ("lstm_multiclass", "lstm_ensemble")
DEEPLOG_MODELS = ("deeplog_temporal",)  # TODO(step 2): DeepChronos models on DeepLog
ALLOWED_MODELS = NEURAL_MODELS + DEEPLOG_MODELS


def import_model(model: str, input_dim: int, num_classes: int, dataset: str = None, scenario: str = None) -> nn.Module:
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Model {model!r} not recognized, expected one of {ALLOWED_MODELS}")
    if model in NEURAL_MODELS:
        from .neural import build_lstm

        return build_lstm(mode=model.split("_", 1)[1], input_dim=input_dim, num_classes=num_classes)
    from .deeplog import import_deeplog

    return import_deeplog(dataset=dataset, scenario=scenario, logic=model.split("_", 1)[1])
