"""
Fast batched iteration over an AttackDataset on any device (CUDA, MPS or CPU).

The per-flow feature matrix lives on the device once; a batch of windows is gathered with
one indexing operation, features[t[:, None] + arange(w)], instead of collating thousands of
[w, F] tensors in a DataLoader. This keeps the GPU busy and the memory footprint small
(the feature matrix of AIT santos is ~80 MB, the materialised w100 windows ~8 GB).

Sampling reproduces the original training loop (src/baselines/lstm.py on the main branch):
a DataLoader with a WeightedRandomSampler, weights 1 / class count, num_samples = len(data),
with replacement. Each epoch it consumes the global CPU RNG in the same order as
`iter(DataLoader)` (one int64 for the worker base seed, then torch.multinomial), so with
the same seed the batches are the same as in the original code.
"""

from typing import Iterator, Optional

import numpy as np
import torch


def class_balanced_weights(labels: torch.Tensor) -> torch.Tensor:
    """
    Per-sample weights 1 / count(class), as build_weighted_sampler of the original code
    (float32 weights, which WeightedRandomSampler stores as float64).
    """
    labels_np = labels.cpu().numpy()
    class_counts = np.bincount(labels_np)
    sample_weights = (1.0 / class_counts)[labels_np]
    return torch.from_numpy(sample_weights).float().double()


class WindowBatcher:
    """
    Iterate over the batches of an AttackDataset: (windows [B, w, F], labels [B]) in "torch" mode,
    (windows, attributes [B, A], labels) in "deeplog" mode.

    Args:
        dataset: an AttackDataset.
        batch_size: batch size.
        device: device on which windows are built and returned.
        sampling: "sequential" (evaluation order), "shuffle" (the original DeepChronos protocol) or
            "weighted" (class-balanced sampling with replacement, the original LSTM protocol).
        drop_last: drop the last incomplete batch.
        generator: optional torch.Generator for sampling; None uses the global RNG
            (needed to reproduce the original random stream).
    """

    SAMPLING = ("sequential", "shuffle", "weighted")

    def __init__(
        self,
        dataset,
        batch_size: int,
        device: torch.device | str = "cpu",
        sampling: str = "sequential",
        drop_last: bool = False,
        generator: Optional[torch.Generator] = None,
    ):
        """Copy the flows of the dataset to the device; see the class for the arguments."""
        if sampling not in self.SAMPLING:
            raise ValueError(f"sampling must be one of {self.SAMPLING}")
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.sampling = sampling
        self.drop_last = drop_last
        self.generator = generator
        self.window_size = dataset.window_size

        self.features = dataset.features.to(self.device)
        self.t = torch.as_tensor(dataset.t, dtype=torch.long).to(self.device)
        self.labels = dataset.labels.to(self.device)
        attributes = getattr(dataset, "attributes", None)
        self.attributes = attributes.to(self.device) if attributes is not None else None
        self.offsets = torch.arange(self.window_size, device=self.device)
        self.num_samples = len(self.t)
        self.weights = class_balanced_weights(dataset.labels) if sampling == "weighted" else None

    def __len__(self) -> int:
        """Number of batches in an epoch."""
        if self.drop_last:
            return self.num_samples // self.batch_size
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def _epoch_order(self) -> torch.Tensor:
        """Sample order of one epoch, drawn on the CPU (identical on every device)."""
        if self.sampling == "sequential":
            return torch.arange(self.num_samples)
        # iter(DataLoader) first draws the base seed for its workers ...
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        # ... then the sampler draws the epoch's indices
        if self.sampling == "weighted":
            return torch.multinomial(self.weights, self.num_samples, replacement=True, generator=self.generator)
        return torch.randperm(self.num_samples, generator=self.generator)

    def gather(self, idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Windows, attributes (if any) and labels of the given sample indices (on self.device)."""
        windows = self.features[self.t[idx][:, None] + self.offsets]
        if self.attributes is None:
            return windows, self.labels[idx]
        return windows, self.attributes[idx], self.labels[idx]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        """The batches of one epoch; every call draws a new order (unless sequential)."""
        order = self._epoch_order().to(self.device)
        for i in range(len(self)):
            yield self.gather(order[i * self.batch_size : (i + 1) * self.batch_size])
