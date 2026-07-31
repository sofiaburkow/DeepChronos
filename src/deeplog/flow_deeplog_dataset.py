"""
FlowDeepLogDataset
==================

A wrapper dataset that bridges the existing DeepProbLog flow datasets
(:class:`src.datasets.flow_datasets.FlowDPLDataset` and
:class:`src.datasets.flow_datasets.FlowTensorSource`) with the DeepLog-based
models in ``trial4.py`` and ``trial5.py``.

The wrapper does **not** modify ``FlowDPLDataset`` or ``FlowTensorSource``.
It reads the per-record metadata produced by ``FlowDPLDataset`` (phase flags,
destination port, ``local_resp``, etc.) and uses the record's ``dpl_index`` to
fetch the matching feature tensor from a ``FlowTensorSource``.

Output tuples are directly compatible with the training loops in
``src.deeplog.trial4`` and ``src.deeplog.trial5``.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from src.datasets.flow_datasets import FlowDPLDataset, FlowTensorSource


class FlowDeepLogDataset(Dataset):
    """
    PyTorch dataset that adapts DeepProbLog flow data for the DeepLog models in
    ``trial4.py`` and ``trial5.py``.

    Parameters
    ----------
    flow_dpl_dataset:
        A :class:`FlowDPLDataset` instance (or any object with a ``.data`` list
        of records). Each record must contain the keys produced by
        ``FlowDPLDataset``:

        * ``dpl_index``  – index used to retrieve the feature tensor
        * ``phase``      – integer phase label (0 = benign, 1..N = attack)
        * ``flags``      – dict ``{1: 0/1, 2: 0/1, ...}`` of previously seen
          phase flags
        * ``local_resp`` – binary flag (used as the internal-destination signal
          for ``trial5``)
        * ``dport``      – destination port (optional, can be used instead of
          ``local_resp``)

    tensor_source:
        A :class:`FlowTensorSource` instance that returns feature tensors for
        the same split as ``flow_dpl_dataset``.

    feature_dim:
        Dimension used for the context / seen-flags / port vectors. This must
        match the input dimension expected by the neural predicates in
        ``trial4``/``trial5``. In practice it is usually the feature dimension
        of ``tensor_source`` (e.g. 54 for the AIT ``base`` features).

    mode:
        One of ``"trial4"`` or ``"trial5"``. Determines the tuple returned by
        ``__getitem__``.

    max_context_id:
        Maximum context id supported by the DeepLog program. For AIT (4 phases)
        use ``3``; for DARPA (5 phases) use ``4``. The default ``3`` matches the
        synthetic programs in ``trial4``/``trial5``.

    port_internal_fn:
        Optional callable ``record -> int`` that returns ``1`` when the
        destination should be considered internal/sensitive and ``0`` otherwise.
        The default uses ``local_resp``.

    filter_out_of_bounds:
        If ``True`` (default), records whose ``dpl_index`` is outside the bounds
        of ``tensor_source`` are skipped. This is useful when reusing a cached
        ``FlowDPLDataset`` that was built from a different split ordering.
    """

    def __init__(
        self,
        flow_dpl_dataset: FlowDPLDataset,
        tensor_source: FlowTensorSource,
        feature_dim: int,
        mode: str = "trial4",
        max_context_id: int = 3,
        port_internal_fn: Optional[Callable[[Dict], int]] = None,
        filter_out_of_bounds: bool = True,
    ):
        if mode not in {"trial4", "trial5"}:
            raise ValueError(f"mode must be 'trial4' or 'trial5', got {mode!r}")

        self.mode = mode
        self.feature_dim = feature_dim
        self.max_context_id = max_context_id
        self.tensor_source = tensor_source
        self.port_internal_fn = port_internal_fn or self._default_port_internal_fn

        # Keep the original dataset untouched; only reference its records.
        all_records: List[Dict] = list(getattr(flow_dpl_dataset, "data", flow_dpl_dataset))

        if filter_out_of_bounds:
            n = len(tensor_source)
            self.records = [r for r in all_records if 0 <= r["dpl_index"] < n]
            skipped = len(all_records) - len(self.records)
            if skipped:
                print(
                    f"FlowDeepLogDataset: skipped {skipped} records with "
                    f"dpl_index out of tensor_source bounds [0, {n})"
                )
        else:
            self.records = all_records

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _default_port_internal_fn(record: Dict) -> int:
        """Use ``local_resp`` as the internal-destination flag."""
        return int(record.get("local_resp", 0))

    def _flags_to_context_id(self, flags: Dict[int, int]) -> int:
        """
        Convert a ``FlowDPLDataset`` flags dict to the consecutive-ones context
        id used by ``trial4``/``trial5``.

        Examples
        --------
        * ``{}`` or all zeros  -> 0
        * ``{1: 1}``           -> 1
        * ``{1: 1, 2: 1}``     -> 2
        * ``{1: 1, 2: 1, 3: 1}`` -> 3
        """
        context_id = 0
        for step in range(1, self.max_context_id + 1):
            if flags.get(step, 0):
                context_id += 1
            else:
                break
        return min(context_id, self.max_context_id)

    def _context_vector(self, context_id: int) -> torch.Tensor:
        """Vector representation used by ``trial4``'s ``ContextNet``."""
        vec = torch.full((self.feature_dim,), float(context_id), dtype=torch.float32)
        return vec

    def _seen_flags_vector(self, flags: Dict[int, int]) -> torch.Tensor:
        """Vector representation used by ``trial5``'s ``SeenFlagsNet``."""
        vec = torch.zeros(self.feature_dim, dtype=torch.float32)
        for step in range(1, self.max_context_id + 1):
            vec[step - 1] = float(flags.get(step, 0))
        return vec

    def _port_vector(self, is_internal: int) -> torch.Tensor:
        """Vector representation used by ``trial5``'s ``PortNet``."""
        vec = torch.zeros(self.feature_dim, dtype=torch.float32)
        vec[0] = float(is_internal)
        return vec

    # ------------------------------------------------------------------
    # Dataset API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]

        # Feature tensor from the existing tensor source.
        features = self.tensor_source[record["dpl_index"]]

        phase = int(record["phase"])
        event_label = 1 if phase > 0 else 0

        flags: Dict[int, int] = record["flags"]
        context_id = self._flags_to_context_id(flags)

        if self.mode == "trial4":
            context_vector = self._context_vector(context_id)
            return (
                features,
                context_vector,
                torch.tensor(phase, dtype=torch.long),
                torch.tensor(event_label, dtype=torch.long),
            )

        # mode == "trial5"
        context_vector = self._context_vector(context_id)
        seen_flags = self._seen_flags_vector(flags)
        port_internal = self.port_internal_fn(record)
        port_vector = self._port_vector(port_internal)

        return (
            features,
            context_vector,
            seen_flags,
            port_vector,
            torch.tensor(phase, dtype=torch.long),
            torch.tensor(event_label, dtype=torch.long),
            torch.tensor(port_internal, dtype=torch.long),
            torch.tensor(context_id, dtype=torch.long),
        )

    # ------------------------------------------------------------------
    # Convenience factory
    # ------------------------------------------------------------------

    @classmethod
    def from_split(
        cls,
        data_dir,
        cache_dir,
        logic_file: str,
        split: str,
        feature_dim: int,
        mode: str = "trial4",
        max_context_id: int = 3,
        subset: str = "full",
        **kwargs,
    ) -> "FlowDeepLogDataset":
        """
        Build a :class:`FlowDeepLogDataset` from a preprocessed split directory.

        This is a convenience wrapper around :func:`load_windowed_data`,
        :class:`FlowTensorSource`, and :class:`FlowDPLDataset`.
        """
        from pathlib import Path

        from src.datasets.flow_datasets import load_windowed_data

        data_dir = Path(data_dir)
        cache_dir = Path(cache_dir)

        data, labels, logic_features = load_windowed_data(
            data_dir=data_dir,
            subset=subset,
        )

        tensor_source = FlowTensorSource(data[split])

        flow_dpl = FlowDPLDataset(
            labels=labels[split],
            logic_features=logic_features[split],
            split_name=split,
            logic_file=logic_file,
            cache_dir=cache_dir,
            cache_id=f"{logic_file}_{split}_{subset}",
            save_queries=False,
        )

        return cls(
            flow_dpl_dataset=flow_dpl,
            tensor_source=tensor_source,
            feature_dim=feature_dim,
            mode=mode,
            max_context_id=max_context_id,
            **kwargs,
        )
