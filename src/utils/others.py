"""Random seeds."""

import random
import torch
import numpy as np


def set_seed(seed: int = 123) -> None:
    """Set the seed of every random generator (Python, numpy, torch), so that a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
