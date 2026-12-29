"""
Model registry. Imports are lazy so that each model family only needs its own dependencies
(e.g. the LSTM baselines do not need DeepLog installed).
"""

import torch.nn as nn


NEURAL_MODELS = ("lstm_multiclass", "lstm_ensemble")
# The LSTM of DeepChronos trained alone, to tell malicious windows from benign ones: the pretrained models start
# from it. It gives no phases, so it is not in the main table
DETECTOR = "lstm_detector"
# deepchronos_<logic>_<training>: logic T (temp) or T+R (temp_context); LSTM trained with the logic
# from random weights (endtoend) or from a detector of malicious windows (pretrained)
DEEPCHRONOS_MODELS = (
    "deepchronos_temp_endtoend",
    "deepchronos_temp_pretrained",
    "deepchronos_temp_context_endtoend",
    "deepchronos_temp_context_pretrained",
)
ALLOWED_MODELS = NEURAL_MODELS + (DETECTOR,) + DEEPCHRONOS_MODELS


def import_model(model: str, input_dim: int, num_classes: int, dataset: str = None,
                 attribute_names: list[str] = None, rules: str = "pl", **settings) -> nn.Module:
    """
    DeepChronos also needs the dataset, whose rules it uses, the names of the flow attributes, and
    where the rules are written: "pl" (deepchronos/programs/) or "python" (deepchronos/rules.py).
    settings: its scenario, history, leak, phase_by and signs (see build_deepchronos); the baselines have none.
    """
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Model {model!r} not recognized, expected one of {ALLOWED_MODELS}")
    if model in (*NEURAL_MODELS, DETECTOR):
        from .neural import build_lstm

        return build_lstm(mode=model.split("_", 1)[1], input_dim=input_dim, num_classes=num_classes)
    from .deepchronos import build_deepchronos

    logic = model.removeprefix("deepchronos_").rsplit("_", 1)[0]
    return build_deepchronos(dataset, logic, input_dim=input_dim, num_classes=num_classes,
                             attribute_names=attribute_names, rules=rules, **settings)
