"""
Datasets module for multi-step attack detection.

Architecture: Composition-based wrapper pattern for flexibility

    AttackDataset (ABC)
        - AITDataset (full implementation)
        - DARPADataset (full implementation)
        - Extensible for custom datasets
    
    Wrapper classes for output format:
        - LSTMWrapper: outputs (X, y)
        - DeepProbLogWrapper: outputs (X, y, dpl_features)

Usage:
    Composable: lstm_ds = LSTMWrapper(AITDataset(...))
    Convenient: lstm_ds = AITLSTMDataset(...)
    
See README.md and USAGE.py for detailed documentation.
"""


from src.datasets.base import AttackDataset
from src.datasets.darpa import DARPADataset
from src.datasets.ait import AITDataset


__all__ = [
    # Base classes
    "AttackDataset",
    # DARPA datasets
    "DARPADataset",
    # AIT datasets
    "AITDataset",
]
