"""WindowBatcher builds the same windows and draws the same samples as the original DataLoader code."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.batching import WindowBatcher, class_balanced_weights


class FakeWindowDataset:
    """Minimal stand-in for a torch-mode AttackDataset."""

    def __init__(self, n_flows=500, n_features=7, window_size=5, seed=0):
        rng = np.random.default_rng(seed)
        self.window_size = window_size
        self.features = torch.from_numpy(rng.random((n_flows, n_features), dtype=np.float32))
        phases = rng.choice(4, size=n_flows, p=[0.85, 0.08, 0.05, 0.02])
        self.t = np.sort(rng.choice(n_flows - window_size + 1, size=300, replace=False))
        self.labels = torch.as_tensor(phases[self.t + window_size - 1])

    def materialize(self):
        return torch.stack([self.features[s : s + self.window_size] for s in self.t])


def original_build_weighted_sampler(labels):
    """build_weighted_sampler of src/baselines/lstm.py (main branch)."""
    labels = labels.cpu().numpy()
    class_weights = 1.0 / np.bincount(labels)
    sample_weights = class_weights[labels]
    return torch.utils.data.WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(), num_samples=len(sample_weights), replacement=True
    )


def test_sequential_batches_are_the_windows():
    ds = FakeWindowDataset()
    X = torch.cat([x for x, _ in WindowBatcher(ds, batch_size=64)])
    y = torch.cat([y for _, y in WindowBatcher(ds, batch_size=64)])
    torch.testing.assert_close(X, ds.materialize(), rtol=0, atol=0)
    torch.testing.assert_close(y, ds.labels, rtol=0, atol=0)


def test_weighted_sampling_matches_original_dataloader():
    ds = FakeWindowDataset()
    original = DataLoader(
        TensorDataset(ds.materialize(), ds.labels), batch_size=64, sampler=original_build_weighted_sampler(ds.labels)
    )
    batcher = WindowBatcher(ds, batch_size=64, sampling="weighted")

    torch.manual_seed(123)
    expected = [(x.clone(), y.clone()) for _ in range(3) for x, y in original]  # 3 epochs
    torch.manual_seed(123)
    actual = [(x, y) for _ in range(3) for x, y in batcher]

    assert len(expected) == len(actual)
    for (xe, ye), (xa, ya) in zip(expected, actual):
        torch.testing.assert_close(xa, xe, rtol=0, atol=0)
        torch.testing.assert_close(ya, ye, rtol=0, atol=0)


def test_class_balanced_weights():
    labels = torch.tensor([0, 0, 0, 1, 2, 2])
    w = class_balanced_weights(labels)
    assert w.dtype == torch.float64
    np.testing.assert_allclose(w.numpy(), [1 / 3, 1 / 3, 1 / 3, 1, 1 / 2, 1 / 2], rtol=1e-6)
