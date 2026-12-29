"""
Base class for the multi-step attack (MSA) datasets.

The processing reproduces the original (main-branch) pipeline:

    raw pcaps -> Zeek conn.log -> flow CSV -> labeled flows (all_flows_labeled.csv)
    -> behavioral features (all_flows_behavioral.csv)
    -> per-flow feature matrix (MinMax + one-hot, fitted on ALL flows of the scenario)
    -> sliding windows of `window_size` consecutive flows (sorted by start_time)
    -> stratified 70/30 split of the windows (seed 123)

A window starting at flow t contains flows t, ..., t + w - 1 and takes the label (and the
logic features) of its last flow t + w - 1. This is exactly `build_sequences` +
`temporal_split_windows` of the original pipeline.

Storage differs from the original pipeline for efficiency, not in content: instead of
materialising every window (N x w x F floats, >10 GB for AIT w100), we store the per-flow
feature matrix once and the window start indices of each split. Windows are rebuilt by
indexing, which also lets training gather batches directly on the GPU
(see `src.datasets.batching.WindowBatcher`).

Directory layout, per scenario:

    <data_root>/<data_folder>/<scenario>/
        raw/                                   downloaded archives, pcaps, netflows
        interim/zeek_logs/, interim/flows/     intermediate Zeek outputs
        all_flows_labeled.csv                  labeled flows
        all_flows_behavioral.csv               labeled flows + behavioral features
        processed/flows_meta.pkl               per-flow labels + logic features (sorted)
        processed/orig_bytes.npy, resp_bytes.npy   per-flow bytes sent by the source, and by the destination
                                               (sorted), made on first use
        processed/<feature_group>/features.npy per-flow network input (float32)
        processed/<feature_group>/feature_names.json, transform.joblib
        processed/w<window>/split_r<ratio>_s<seed>.npz   window start indices per split
        build_info.json                        pipeline version of the outputs above

Each stage runs only if its output is missing. Outputs written by an older PIPELINE_VERSION of a
dataset are deleted and rebuilt (raw downloads are kept).
"""

import json
import logging
import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.datasets.features.features import FEATURE_GROUPS, LOGIC_FEATURES
from src.datasets.features.statistical_features import compute_behavioral_features
from src.datasets.features.utils import (
    check_phase_coverage,
    filter_features,
    process_features,
)
from src.datasets.history import HISTORIES, known_at, phases_seen
from src.datasets.preprocess.legacy_order import reference_path, sort_flows
from src.utils.locks import replace_atomically, write_text_atomically
from src.utils.variables import DEFAULT_DATASETS_FOLDER


# Library logger: entry points configure handlers (e.g. logging.basicConfig(level=logging.INFO))
logger = logging.getLogger(__name__)


class AttackDataset(Dataset, ABC):
    """
    Windowed flow dataset for one scenario and one split.

    In "torch" mode an item is (window [w, F] float32, label long). In "deeplog" mode it is
    (window, attributes [A] float32, label), with the 0/1 attributes of the last flow that the
    logic programs use, named in `attribute_names`. Use `src.datasets.batching.WindowBatcher`
    for fast batched iteration on a GPU.
    """

    # Configuration (to be overridden by subclasses)
    dataset_name: str = None
    data_folder: str = None
    num_attack_phases: int = None
    # The label sets of the dataset -> their column of phases. "original": the labels of the paper
    LABEL_SETS = {"original": "phase"}

    DATA_ROOT = DEFAULT_DATASETS_FOLDER
    DATA_MODES = ("torch", "deeplog")

    # Attributes of a flow used by the logic programs (src/models/deepchronos/programs)
    PROTOCOL_ATTRIBUTES = ("icmp", "tcp", "udp")
    PORT_ATTRIBUTES: dict[str, tuple[int, int]] = {}  # name -> first and last destination port

    # Phase after which the whole network counts as compromised, for any history (see history.phases_seen)
    COMPROMISED_AFTER = None

    # Bump in a subclass when a change of its processing changes the outputs: existing builds
    # are then rebuilt. Builds without build_info.json count as version 1.
    PIPELINE_VERSION = 1

    def __init__(
        self,
        scenario: str,
        split: str = "train",
        window_size: int = 10,
        feature_group: str = "base",
        split_ratio: float = 0.7,
        seed: int = 123,
        data_dir: Optional[Path] = None,
        transform_pipeline: Optional[Any] = None,
        data_mode: str = "torch",
        cleanup: bool = False,
        label_set: str = "original",
        history: str = "label",
        history_delay: float = 0.0,
    ):
        """
        Args:
            scenario: dataset scenario (e.g. "santos", "s1_inside").
            split: "train" or "test".
            window_size: number of consecutive flows per window.
            feature_group: "flowonly", "base" or "portaware" (network input features).
            split_ratio: fraction of windows in the training split.
            seed: seed of the stratified train/test split (the original pipeline used 123).
            data_dir: data root (defaults to $DEEPCHRONOS_DATA_DIR or <repo>/data).
            transform_pipeline: a fitted feature pipeline from another scenario (cross-scenario
                experiments). If given, features are transformed with it and not cached.
            data_mode: "torch" (windows, labels) or "deeplog" (windows, attributes, labels).
            cleanup: delete raw/ and interim/ after processing (keeps the labeled flows; AIT also
                keeps the Zeek logs and the archive of the netflows, to label the flows again).
            label_set: one of LABEL_SETS, the labels that the windows take. The windows, their
                features and the split are the same with every label set, so that models trained or
                tested with different labels can be compared window by window.
            history: one of HISTORIES, where the phases seen before a flow come from ("deeplog" mode):
                its own label, as in the paper, or the earlier attack flows (see history.py).
            history_delay: seconds after its start when an attack flow enters the history (at its end,
                if that comes first); infinity: always at its end.
        """
        if self.dataset_name is None:
            raise NotImplementedError("Subclass must set dataset_name")
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if data_mode not in self.DATA_MODES:
            raise ValueError(f"data_mode must be one of {self.DATA_MODES}, got {data_mode!r}")
        if label_set not in self.LABEL_SETS:
            raise ValueError(f"label_set of {self.dataset_name} must be one of {list(self.LABEL_SETS)}, got {label_set!r}")
        if history not in HISTORIES:
            raise ValueError(f"history must be one of {HISTORIES}, got {history!r}")
        if not history_delay >= 0:
            raise ValueError(f"history_delay must be 0 or more, got {history_delay}")
        if history == "label" and history_delay:
            raise ValueError("history_delay needs a history of earlier flows (address, linked or network)")

        self.scenario = scenario
        self.split = split
        self.window_size = int(window_size)
        self.feature_group = FEATURE_GROUPS.canonical(feature_group)
        self.split_ratio = split_ratio
        self.seed = seed
        self.data_mode = data_mode
        self.label_set = label_set
        self.history = history
        self.history_delay = float(history_delay)
        self.cleanup = cleanup
        self._transform_pipeline = transform_pipeline

        # Paths
        self.root_data_dir = Path(data_dir) if data_dir else Path(self.DATA_ROOT)
        self.data_dir = self.root_data_dir / self.data_folder
        self.data_scenario_path = self.data_dir / self.scenario
        self.raw_path = self.data_scenario_path / "raw"
        self.interim_path = self.data_scenario_path / "interim"
        self.zeek_dir = self.interim_path / "zeek_logs"
        self.flows_dir = self.interim_path / "flows"
        self.labeled_flows_path = self.data_scenario_path / "all_flows_labeled.csv"
        self.behavioral_path = self.data_scenario_path / "all_flows_behavioral.csv"
        self.processed_path = self.data_scenario_path / "processed"
        self.meta_path = self.processed_path / "flows_meta.pkl"
        self.feature_path = self.processed_path / self.feature_group
        self.split_path = (
            self.processed_path / f"w{self.window_size}" / f"split_r{self.split_ratio}_s{self.seed}.npz"
        )
        self.build_info_path = self.data_scenario_path / "build_info.json"

        logger.info(f"[{self.dataset_name}/{self.scenario}] data directory: {self.data_scenario_path}")

        # Build whatever is missing, from the most to the least processed stage
        self._prepare()

        # Load the split
        self._load_data()

        if self.data_mode == "deeplog":
            self._to_deeplog()
        else:
            self._to_torch()

    # ------------------------------------------------------------------
    # Class-level information
    # ------------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        """Number of classes: benign and one per attack phase."""
        return self.num_attack_phases + 1

    @property
    def class_names(self) -> list[str]:
        """Names of the classes in the order of the labels: "benign", "phase1", "phase2", ..."""
        return ["benign"] + [f"phase{i}" for i in range(1, self.num_attack_phases + 1)]

    # ------------------------------------------------------------------
    # Pipeline orchestration
    # ------------------------------------------------------------------

    def _prepare(self):
        """Run the missing pipeline stages."""
        self._discard_outdated_build()
        if not self.labeled_flows_path.exists():
            self._ensure_directories()
            self._execute_preprocess_pipeline()
        if not self.behavioral_path.exists():
            self._compute_behavioral_features()
        if not self.meta_path.exists():
            self._compute_flow_meta()
        if self._transform_pipeline is None and not (self.feature_path / "features.npy").exists():
            self._compute_flow_features()
        if not self.split_path.exists():
            self._split_and_save_data()
        if self.cleanup:
            self._clean_up_intermediate_files()

    def _derived_outputs(self) -> list[Path]:
        """Everything the pipeline writes after obtaining the raw data."""
        return [self.interim_path, self.labeled_flows_path, self.behavioral_path, self.processed_path]

    def _discard_outdated_build(self):
        """
        Delete the outputs of an older pipeline version, so that they are rebuilt, and stamp
        the directory with the current version (before building, so that an interrupted build
        resumes instead of starting over).
        """
        version = 1
        if self.build_info_path.exists():
            version = json.loads(self.build_info_path.read_text()).get("pipeline_version", 1)
        if version == self.PIPELINE_VERSION and self.build_info_path.exists():
            return
        outputs = [p for p in self._derived_outputs() if p.exists() or p.is_symlink()]
        if version != self.PIPELINE_VERSION and outputs:
            logger.warning(
                f"[{self.dataset_name}/{self.scenario}] outputs of pipeline version {version} "
                f"(current: {self.PIPELINE_VERSION}), rebuilding them"
            )
            for path in outputs:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                else:
                    shutil.rmtree(path)
        self.data_scenario_path.mkdir(parents=True, exist_ok=True)
        write_text_atomically(self.build_info_path, json.dumps({"pipeline_version": self.PIPELINE_VERSION}, indent=2))

    def _ensure_directories(self):
        """Create the folders of the raw data, the Zeek logs and the flows."""
        for path in (self.raw_path, self.zeek_dir, self.flows_dir):
            path.mkdir(parents=True, exist_ok=True)

    def _execute_preprocess_pipeline(self):
        """
        Produce all_flows_labeled.csv:
        raw data present -> preprocess; otherwise download (or extract local archives) first.
        """
        if self._validate_raw_data():
            logger.info(f"[{self.dataset_name}] Raw data found, preprocessing")
        else:
            logger.info(f"[{self.dataset_name}] Raw data not found, obtaining it")
            self._download_dataset()
            if not self._validate_raw_data():
                raise RuntimeError(f"[{self.dataset_name}] Raw data still incomplete in {self.raw_path}")
        self._run_preprocessing()
        if not self.labeled_flows_path.exists():
            raise RuntimeError(f"Preprocessing did not produce {self.labeled_flows_path}")

    def _clean_up_intermediate_files(self):
        """Delete raw and interim data (opt-in). Symlinked inputs are unlinked, never followed."""
        for path in (self.raw_path, self.interim_path):
            if path.is_symlink():
                path.unlink()
            elif path.exists():
                shutil.rmtree(path)
                logger.info(f"[{self.dataset_name}] Removed {path}")

    @abstractmethod
    def _download_dataset(self):
        """Download (or extract) the raw data into self.raw_path."""

    @abstractmethod
    def _validate_raw_data(self) -> bool:
        """Return True if the raw data needed by _run_preprocessing is present."""

    @abstractmethod
    def _run_preprocessing(self):
        """Raw data -> self.labeled_flows_path."""

    # ------------------------------------------------------------------
    # Feature engineering (same functions as the original pipeline)
    # ------------------------------------------------------------------

    def load_labeled_flows(self) -> pd.DataFrame:
        """All flows of the scenario with their labels, before any feature is computed."""
        return pd.read_csv(self.labeled_flows_path)

    def _sort_flows(self, df: pd.DataFrame, stage: str) -> pd.DataFrame:
        """
        Sort by start_time (stable); equal start times as at `stage` of the original pipeline,
        if the scenario has a tie-order reference (see preprocess/legacy_order.py).
        """
        reference = reference_path(self.dataset_name, self.scenario)
        if reference.exists():
            return sort_flows(df, reference, stage)
        n_tied = int(df["start_time"].duplicated(keep=False).sum())
        if n_tied:
            logger.info(
                f"[{self.dataset_name}/{self.scenario}] {n_tied} flows share their start time and "
                f"there is no tie-order reference: they keep their input order ({stage} stage)"
            )
        return sort_flows(df)

    def _compute_behavioral_features(self):
        """Compute and save the features that count the recent flows of an address."""
        logger.info(f"[{self.dataset_name}] Computing behavioral features (one-off, slow)")
        df_behavioral = compute_behavioral_features(
            self.load_labeled_flows(), sort_flows=lambda df: self._sort_flows(df, "behavioral")
        )
        replace_atomically(self.behavioral_path, lambda tmp: df_behavioral.to_csv(tmp, index=False))
        logger.info(f"[{self.dataset_name}] Saved {self.behavioral_path}")

    def load_behavioral_features(self) -> pd.DataFrame:
        """Behavioral flows, sorted by start_time exactly as the original windowing step."""
        df = self._sort_flows(pd.read_csv(self.behavioral_path), "windows")
        df["orig_index"] = df.index
        return df

    def _compute_flow_meta(self):
        """Per-flow label and logic features (the attributes used by the symbolic rules)."""
        self.processed_path.mkdir(parents=True, exist_ok=True)
        df = self.load_behavioral_features()
        phases = list(self.LABEL_SETS.values())
        columns = phases + [c for c in LOGIC_FEATURES if c in df.columns and c not in phases]
        for extra in ("end_time", "start_time_dt", "end_time_dt"):
            if extra in df.columns and extra not in columns:
                columns.append(extra)
        replace_atomically(self.meta_path, lambda tmp: df[columns].to_pickle(tmp))
        logger.info(f"[{self.dataset_name}] Saved per-flow metadata to {self.meta_path}")

    def _flow_bytes(self, column: str) -> np.ndarray:
        """
        Bytes that the source ("orig_bytes") or the destination ("resp_bytes") of every flow sent, in the order
        of flows_meta.pkl (0 where Zeek has no count).
        """
        path = self.processed_path / f"{column}.npy"
        if not path.exists():
            sent = pd.to_numeric(self.load_behavioral_features()[column], errors="coerce").fillna(0)
            replace_atomically(path, lambda tmp: np.save(tmp, sent.to_numpy(dtype=np.int64)))
        return np.load(path)

    def _transform_flows(self, df: pd.DataFrame, pipeline=None):
        """Network input features of every flow: MinMax (numeric) + one-hot (categorical)."""
        feature_list = FEATURE_GROUPS.features(self.feature_group)
        unprocessed, numeric_cols, categorical_cols = filter_features(df, feature_list)
        if pipeline is None:
            processed, pipeline = process_features(
                X=unprocessed, numeric_cols=numeric_cols, categorical_cols=categorical_cols
            )
        else:
            processed = pipeline.transform(unprocessed)
        if hasattr(processed, "toarray"):
            processed = processed.toarray()
        # The original loader cast every window to float32 before training; casting the
        # per-flow matrix once gives bit-identical windows.
        return np.asarray(processed, dtype=np.float32), pipeline

    def _compute_flow_features(self):
        """Compute and save the network input of every flow, and the transform that made it."""
        logger.info(f"[{self.dataset_name}] Computing '{self.feature_group}' flow features")
        self.feature_path.mkdir(parents=True, exist_ok=True)
        features, pipeline = self._transform_flows(self.load_behavioral_features())
        # features.npy, whose presence marks the stage done, last
        replace_atomically(self.feature_path / "transform.joblib", lambda tmp: joblib.dump(pipeline, tmp))
        names = [str(n) for n in pipeline.named_steps["transform"].get_feature_names_out()]
        write_text_atomically(self.feature_path / "feature_names.json", json.dumps(names, indent=2))
        replace_atomically(self.feature_path / "features.npy", lambda tmp: np.save(tmp, features))
        logger.info(f"[{self.dataset_name}] Saved features {features.shape} to {self.feature_path}")

    @property
    def transform_pipeline(self):
        """The fitted feature pipeline (to transform another scenario with the same scaling)."""
        if self._transform_pipeline is None:
            self._transform_pipeline = joblib.load(self.feature_path / "transform.joblib")
        return self._transform_pipeline

    # ------------------------------------------------------------------
    # Windows and split
    # ------------------------------------------------------------------

    def _split_and_save_data(self):
        """
        Stratified split of the window indices, as temporal_split_windows. Stratified by the original
        labels for every label set (see __init__).
        """
        phases = pd.read_pickle(self.meta_path)["phase"].to_numpy()
        n_windows = len(phases) - self.window_size + 1
        if n_windows <= 0:
            raise ValueError(f"Not enough flows ({len(phases)}) for window size {self.window_size}")
        window_starts = np.arange(n_windows)
        window_labels = phases[window_starts + self.window_size - 1]

        train_t, test_t = train_test_split(
            window_starts,
            train_size=self.split_ratio,
            stratify=window_labels,
            shuffle=True,
            random_state=self.seed,
        )
        train_t, test_t = np.sort(train_t), np.sort(test_t)

        all_phases = set(window_labels.tolist())
        check_phase_coverage(window_labels[train_t], "Train set", expected_phases=all_phases)
        check_phase_coverage(window_labels[test_t], "Test set", expected_phases=all_phases)

        self.split_path.parent.mkdir(parents=True, exist_ok=True)
        replace_atomically(self.split_path, lambda tmp: np.savez(tmp, train_t=train_t, test_t=test_t))
        logger.info(f"[{self.dataset_name}] Saved split to {self.split_path}")

    def _load_data(self):
        """Load the flow features, the window starts of this split, labels and logic features."""
        if self._transform_pipeline is not None:
            features, _ = self._transform_flows(self.load_behavioral_features(), self._transform_pipeline)
        else:
            features = np.load(self.feature_path / "features.npy")
        meta = pd.read_pickle(self.meta_path)
        t = np.load(self.split_path)[f"{self.split}_t"]

        self.flow_features = features                      # [n_flows, F] float32
        self.t = t                                         # window start indices
        self.flow_idx = t + self.window_size - 1           # index of the last flow of each window
        self.flow_phases = meta[self.LABEL_SETS[self.label_set]].to_numpy()      # of every flow, not only of the split
        self.labels = self.flow_phases[self.flow_idx]
        self.logic_features = {c: meta[c].to_numpy()[self.flow_idx] for c in meta.columns}
        self.flow_meta = meta if self.data_mode == "deeplog" and self.history != "label" else None  # of every flow

        logger.info(
            f"[{self.dataset_name}/{self.scenario}] {self.split}: {len(self)} windows of "
            f"{self.window_size} x {self.num_features} features, {self.label_set} labels, "
            f"classes {sorted(set(self.labels.tolist()))}"
        )

    @property
    def num_features(self) -> int:
        """Number of input features of a flow."""
        return int(self.flow_features.shape[1])

    def __len__(self) -> int:
        """Number of windows in the split."""
        return len(self.t)

    def window(self, idx: int) -> np.ndarray:
        """The features of window idx, as an array [w, F]."""
        start = int(self.t[idx])
        return self.flow_features[start : start + self.window_size]

    def materialize_windows(self, indices=None) -> np.ndarray:
        """Windows as one [n, w, F] array (the original X_<split>.npy layout). Memory heavy."""
        starts = self.t if indices is None else self.t[indices]
        return self.flow_features[starts[:, None] + np.arange(self.window_size)]

    def __getitem__(self, idx: int):
        """
        Window idx of the split: (window [w, F], label), and in "deeplog" mode
        (window, attributes [A], label). The label is that of the last flow of the window.
        """
        start = int(self.t[idx])
        window = self.features[start : start + self.window_size]
        if self.data_mode == "deeplog":
            return window, self.attributes[idx], self.labels[idx]
        return window, self.labels[idx]

    # ------------------------------------------------------------------
    # Output formats
    # ------------------------------------------------------------------

    def _to_torch(self):
        """Features of the flows and labels of the windows as tensors."""
        self.features = torch.from_numpy(self.flow_features)
        self.labels = torch.as_tensor(self.labels, dtype=torch.long)

    def _to_deeplog(self):
        """The torch format, and the attributes of the logic programs as a tensor [N, A] of 0/1."""
        attributes = self._flow_attributes()
        self.attribute_names = tuple(attributes)
        self.attributes = torch.from_numpy(np.column_stack(list(attributes.values())).astype(np.float32))
        self._to_torch()

    def _flow_attributes(self) -> dict[str, np.ndarray]:
        """Attributes of the last flow of each window, as boolean arrays."""
        flags = self._phase_flags() if self.history == "label" else self._history_flags()
        attributes = {f"phase{p}_seen": flags[:, p - 1] for p in range(1, flags.shape[1] + 1)}
        attributes["home_orig"] = self.logic_features["local_orig"].astype(str) == "T"
        attributes["home_resp"] = self.logic_features["local_resp"].astype(str) == "T"
        protocol = self.logic_features["proto"].astype(str)
        attributes.update({name: protocol == name for name in self.PROTOCOL_ATTRIBUTES})
        port = self.logic_features["dport"]
        attributes.update({name: (port >= first) & (port <= last)
                           for name, (first, last) in self.PORT_ATTRIBUTES.items()})
        if self.history != "label":
            attributes.update({name: values[self.flow_idx] for name, values in self._sign_attributes().items()})
        return attributes

    def _known_at(self) -> np.ndarray:
        """When each flow of the recording enters the history."""
        return known_at(self.flow_meta["start_time"].to_numpy(float), self.flow_meta["end_time"].to_numpy(float),
                        self.history_delay)

    def _history_flags(self) -> np.ndarray:
        """
        [N, P] booleans: the phases seen before the last flow of each window, from the attack flows known
        by then. All the flows of the recording count, not only those of the split.
        """
        meta = self.flow_meta
        return phases_seen(meta["start_time"].to_numpy(float), self._known_at(), meta["src_ip"].to_numpy(),
                           meta["dst_ip"].to_numpy(), self.flow_phases, self.history, self.num_attack_phases,
                           compromised_after=self.COMPROMISED_AFTER)[self.flow_idx]

    def _sign_attributes(self) -> dict[str, np.ndarray]:
        """Attributes of every flow for the signs that the attack moves on (see rules.py), as boolean arrays."""
        return {}

    def _time_order(self) -> np.ndarray:
        """
        Windows of the split by the start time of their last flow. np.argsort is not stable: the
        call must stay the one of the original code, for the same order of equal start times.
        """
        return np.argsort(self.logic_features["start_time"].astype(float))

    @abstractmethod
    def _phase_flags(self) -> np.ndarray:
        """
        [N, P - 1] booleans: which of the phases 1, ..., P - 1 count as seen before the last flow
        of each window (the attack history of its source and destination, within the split).
        """


__all__ = ["AttackDataset"]
