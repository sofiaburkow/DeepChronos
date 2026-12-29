"""
Generic training loop.

Batches are tuples (*inputs, target) already on the training device (see
src.datasets.batching.WindowBatcher); the model is called as model(*inputs). The running
loss is accumulated on the device and read once per epoch, without per-batch .item() calls.

On MPS the loops wait for the GPU after every batch. MPS does not bound the work the CPU queues:
without a wait the CPU queues a whole epoch, and the driver keeps the buffers of every queued
batch (AIT ensemble: about 8 MB per batch, about 32 GB per epoch; four such runs froze the
machine). Waiting keeps the driver memory flat (1.15 GB) and is also faster (20 vs 30 ms per
batch). CUDA bounds its queue, so there the loops do not wait.
"""

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import torch

from src.utils.checkpoints import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    settings_changes,
    to_cpu,
)


logger = logging.getLogger(__name__)


def get_device(preference: str = "auto") -> torch.device:
    """'auto' picks CUDA, then MPS (Apple silicon), then CPU."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device):
    """Wait until the GPU has finished its work, for correct times; nothing to do on the CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class TrainingHistory:
    """
    What happened in a training, one value per epoch: losses and time in seconds.

    stopped_epoch is set by early stopping; resumed_at lists the epochs from which a stopped
    training continued.
    """
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)
    stopped_epoch: Optional[int] = None  # early stopping
    resumed_at: list[int] = field(default_factory=list)  # epochs where a stopped training continued


class Trainer:
    """
    Args:
        model: torch module returning logits (or log-probabilities, with a matching loss_fn).
        optimizer: optimizer over the model parameters.
        loss_fn: loss(output, target).
        device: device of the model and of the batches.
        predict_fn: output -> predicted class (default: argmax over dim 1).
        batch_loss: loss(model, *inputs, target) of a training batch, for a loss that needs more than the
            output of the model (default: loss_fn(model(*inputs), target)).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable,
        device: torch.device,
        predict_fn: Optional[Callable] = None,
        batch_loss: Optional[Callable] = None,
    ):
        """Move the model to the device; see the class for the arguments."""
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.predict_fn = predict_fn or (lambda output: output.argmax(dim=1))
        self.batch_loss = batch_loss or (lambda model, *batch: loss_fn(model(*batch[:-1]), batch[-1]))
        self._wait_each_batch = device.type == "mps"

    def _end_batch(self):
        """On MPS, wait for the batch to finish (see the module docstring)."""
        if self._wait_each_batch:
            torch.mps.synchronize()

    def train_epoch(self, batches: Iterable) -> float:
        """Train on every batch once; returns the mean loss of the batches."""
        self.model.train()
        total = torch.zeros((), device=self.device)
        n_batches = 0
        for *inputs, target in batches:
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.batch_loss(self.model, *inputs, target)
            loss.backward()
            self.optimizer.step()
            total += loss.detach()
            n_batches += 1
            self._end_batch()
        return (total / max(n_batches, 1)).item()

    @torch.no_grad()
    def evaluate_loss(self, batches: Iterable) -> float:
        """Mean loss of the batches, without training."""
        self.model.eval()
        total = torch.zeros((), device=self.device)
        n_batches = 0
        for *inputs, target in batches:
            total += self.loss_fn(self.model(*inputs), target)
            n_batches += 1
            self._end_batch()
        return (total / max(n_batches, 1)).item()

    def fit(
        self,
        train_batches: Iterable,
        epochs: int,
        val_batches: Optional[Iterable] = None,
        patience: Optional[int] = None,
        min_delta: float = 0.0,
        checkpoint: Optional[Path] = None,
        settings: Optional[dict] = None,
    ) -> TrainingHistory:
        """
        Train for `epochs` epochs. With val_batches and patience, stop when the validation
        loss has not improved for `patience` epochs and restore the best weights (the
        original LSTM protocol of the paper trains the full 50 epochs without validation).

        With `checkpoint`, the state after every epoch is saved there, and a training that
        finds a checkpoint continues from it, unless it was saved with other `settings` or
        cannot be read: then it trains from scratch (see src.utils.checkpoints).
        """
        history = TrainingHistory()
        best_loss, best_state, waited = np.inf, None, 0
        first_epoch = 1
        saved = load_checkpoint(checkpoint) if checkpoint is not None else None
        if saved is not None and (changes := settings_changes(saved["settings"], settings or {})):
            logger.warning(f"The checkpoint {checkpoint} was saved with other settings ({changes}): "
                           f"training from scratch")
            saved = None
        if saved is not None:
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            history = TrainingHistory(**saved["history"])
            best_loss, best_state, waited = saved["early_stopping"]
            restore_rng_state(saved["rng"])
            first_epoch = saved["epoch"] + 1
            if first_epoch <= epochs and history.stopped_epoch is None:
                history.resumed_at.append(first_epoch)
                logger.info(f"Continuing from epoch {first_epoch} (checkpoint {checkpoint})")
        if history.stopped_epoch is not None:
            first_epoch = epochs + 1  # the training had already stopped early

        for epoch in range(first_epoch, epochs + 1):
            start = time.perf_counter()
            train_loss = self.train_epoch(train_batches)
            history.train_loss.append(train_loss)
            message = f"epoch {epoch:3d}/{epochs}  train loss {train_loss:.5f}"

            if val_batches is not None:
                val_loss = self.evaluate_loss(val_batches)
                history.val_loss.append(val_loss)
                message += f"  val loss {val_loss:.5f}"
                if patience is not None:
                    if val_loss < best_loss - min_delta:
                        best_loss, waited = val_loss, 0
                        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    else:
                        waited += 1

            synchronize(self.device)
            history.epoch_time.append(time.perf_counter() - start)
            logger.info(f"{message}  ({history.epoch_time[-1]:.1f}s)")

            early_stop = patience is not None and val_batches is not None and waited >= patience
            if early_stop:
                history.stopped_epoch = epoch
                logger.info(f"Early stopping at epoch {epoch}")
            if checkpoint is not None:
                save_checkpoint({
                    "epoch": epoch,
                    "settings": settings or {},
                    "model": to_cpu(self.model.state_dict()),
                    "optimizer": to_cpu(self.optimizer.state_dict()),
                    "history": asdict(history),
                    "early_stopping": (best_loss, best_state, waited),
                    "rng": capture_rng_state(),
                }, Path(checkpoint))
            if early_stop:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    @torch.no_grad()
    def predict(self, batches: Iterable) -> tuple[np.ndarray, np.ndarray]:
        """Returns (y_true, y_pred) as numpy arrays, in batch order."""
        self.model.eval()
        y_true, y_pred = [], []
        for *inputs, target in batches:
            y_pred.append(self.predict_fn(self.model(*inputs)))
            y_true.append(target)
            self._end_batch()
        return torch.cat(y_true).cpu().numpy(), torch.cat(y_pred).cpu().numpy()
