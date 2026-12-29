"""
Datasets for multi-step attack detection.

    AttackDataset (ABC): processing pipeline, windows, train/test split
        AITDataset:   AIT-LDS V2 scenarios (santos, fox, ...)
        DARPADataset: DARPA 2000 LLDOS 1.0 (s1_inside, s1_dmz)

    WindowBatcher: fast batched iteration on CPU / CUDA / MPS.

Example:
    train = AITDataset(scenario="santos", split="train", window_size=100)
    for x, y in WindowBatcher(train, batch_size=64, device="mps", sampling="weighted"):
        ...
"""

from src.datasets.base import AttackDataset
from src.datasets.ait import AITDataset
from src.datasets.darpa import DARPADataset
from src.datasets.batching import WindowBatcher


DATASETS = {"ait": AITDataset, "darpa": DARPADataset}


def get_dataset_class(name: str) -> type[AttackDataset]:
    """
    The class of a dataset by its short name.

    Example:
        >>> get_dataset_class("ait")(scenario="santos", split="test").num_classes
        5
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {list(DATASETS)}")
    return DATASETS[name]


__all__ = ["AttackDataset", "AITDataset", "DARPADataset", "WindowBatcher", "DATASETS", "get_dataset_class"]
