import torch.nn as nn

from .deeplog import import_deeplog
from .neural import import_lstm
from .deepproblog import import_deepproblog


ALLOWED_MODELS = ["deeplog_temporal", "lstm_single", "lstm_ensemble", "deepproblog_temporal"]

def import_model(dataset: str = "ait", scenario: str = "fox", model: str = "deeplog_temporal") -> nn.Module:
    assert type(model) is str, "model parameter should be a string in the import_model method!"
    assert model in ALLOWED_MODELS, f"Model not recognized! It should be in {ALLOWED_MODELS}"
    if 'deeplog' in model:
        return import_deeplog(dataset=dataset,
                              scenario=scenario,
                              logic=model.split("_")[-1])
    elif 'lstm' in model:
        return import_lstm(dataset=dataset,
                           scenario=scenario,
                           mode=model.split("_")[-1])
    elif 'deepproblog' in model:
        return import_deepproblog(dataset=dataset,
                                scenario=scenario,
                                mode=model.split("_")[-1])
    else:
        raise ValueError(f"Something went wrong with model import!")
