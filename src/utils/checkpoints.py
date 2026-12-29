"""
The checkpoint of a training run, so that a run that stops (killed, crashed, shut down) continues
later from its last epoch. Adapted from MIA_Bench (src/trainer/checkpoints.py).

Trainer.fit saves last.pt after every epoch: the model and optimizer states, the training history,
the settings of the run and the states of the random generators (Python, NumPy, torch on CPU,
CUDA and MPS). A run continues from it automatically, and draws the same batches as a run that
never stopped: on the CPU it ends with the same weights, bit for bit (tests/test_checkpoints.py).
A stopped run loses at most the epoch it was in.

A checkpoint saved with other settings, or that cannot be read, is not continued: the run trains
from scratch and replaces it. Checkpoints are written with replace_atomically (src.utils.locks),
so a kill or a crash while saving leaves the previous one whole.
"""

import logging
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from src.utils.locks import replace_atomically


logger = logging.getLogger(__name__)


def capture_rng_state() -> dict:
    """States of the random generators: Python's, NumPy's, torch's on CPU, CUDA and MPS."""
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: dict):
    """Restore the states saved by capture_rng_state (those of devices absent here are skipped)."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "torch_mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"])


def to_cpu(obj: Any) -> Any:
    """Copy of obj (nested dicts, lists, tuples) with every tensor moved to the CPU."""
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def save_checkpoint(state: dict, path: Path):
    """Write the state to path; a stop while writing leaves the previous checkpoint."""
    replace_atomically(path, lambda tmp: torch.save(state, tmp))


def load_checkpoint(path: Path) -> Optional[dict]:
    """The checkpoint at path; None if there is none or it cannot be read (with a warning)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        logger.warning(f"The checkpoint {path} cannot be read ({error}): training from scratch")
        return None


def settings_changes(saved: dict, current: dict) -> str:
    """The settings that differ between a checkpoint and the current run ('' if none)."""
    changed = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
    return ", ".join(f"{k}: {saved.get(k)!r} in the checkpoint, {current.get(k)!r} now" for k in changed)
