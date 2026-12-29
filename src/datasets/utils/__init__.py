"""Class-balanced sampling as in the original code; src.run samples with WindowBatcher instead."""

import torch
import numpy as np



def build_weighted_sampler(labels):
    """Build a weighted random sampler based on class frequencies."""

    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()

    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts

    sample_weights = class_weights[labels]

    sampler = torch.utils.data.WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(sample_weights),
        replacement=True,
    )

    return sampler
