
import os
import shutil
import pickle
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Tuple, Any
from collections import Counter, defaultdict
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import scipy.sparse as sp

from deepproblog.dataset import Dataset as DPLDataset

from src.datasets.features.statistical_features import compute_behavioral_features
from src.datasets.features.utils import build_sequences, check_phase_coverage, filter_features, pack_windows, process_features, sort_by_time, temporal_split_windows
from src.datasets.features.features import BASE_FEATURES, DPL_FEATURES, PORT_AWARE_FEATURES, ALL_FEATURES
from src.utils.variables import DEFAULT_DATASETS_FOLDER


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('[%(name)s] %(levelname)s: %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


class AttackDataset(Dataset, DPLDataset, ABC):
    # Configuration (to be overridden by subclasses)
    dataset_name: str = None
    data_folder: str = None
    num_attack_phases: int = 4  # Default number of attack phases
    
    # Default paths
    DATA_ROOT = DEFAULT_DATASETS_FOLDER
    
    def __init__(
        self,
        data_dir: Optional[Path] = None,
        scenario: str = None,
        split: str = "train",
        window_size: int = 10,
        feature_group: str = "base",
        split_ratio: float = 0.7,
        transform_pipeline: Optional[Any] = None,
        seed: int = 42,
        data_mode: str = "torch",
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Root data directory (defaults to DATA_ROOT)
            scenario: Dataset scenario (e.g., "santos", "s1_dmz")
            split: "train" or "test"
            window_size: Size of sliding window for sequences
            feature_group: Feature group name ("base", "port_aware", "dpl", etc.)
            split_ratio: Ratio of training data
            seed: Random seed for reproducibility
            transform_pipeline: Optional feature transformation pipeline
        """
        if self.dataset_name is None:
            raise NotImplementedError("Subclass must set dataset_name")
        
        self.root_data_dir = Path(data_dir) if data_dir else self.DATA_ROOT
        print(f"[{self.dataset_name}] Using data directory: {self.root_data_dir}")
        self.data_dir = self.root_data_dir / self.data_folder
        print(f"[{self.dataset_name}] Dataset path: {self.data_dir}")
        self.scenario = scenario
        self.split = split
        self.window_size = window_size
        self.feature_group = feature_group
        self.split_ratio = split_ratio
        self.seed = seed
        assert data_mode in ["torch", "deepproblog", "deeplog"], "Data mode must be 'torch' or 'deepproblog' or 'deeplog'!"
        self.data_mode = data_mode

        # Setup paths - new structure: data/{dataset}/{scenario}/{stage}/
        self.data_scenario_path = self.data_dir / self.scenario
        print(f"[{self.dataset_name}] Scenario path: {self.data_scenario_path}")
        self.raw_path = self.data_scenario_path / "raw"
        self.interim_path = self.data_scenario_path / "interim"
        self.zeek_dir = self.interim_path / "zeek_logs"
        self.flows_dir = self.interim_path / "flows"
        self.feature_path = self.data_scenario_path / feature_group / f"window_{self.window_size}"
        self.numpy_path = self.feature_path / "numpy_data"

        if transform_pipeline is not None:
            self._transform_pipeline = transform_pipeline
        else:
            self._transform_pipeline = None  # Will hold the feature processing pipeline if needed
        
        if not self._check_preloaded_data():
            # Create necessary directories
            self._ensure_directories()
            
            # Execute pipeline
            self._execute_preprocess_pipeline()

            # Build features and windowed sequences
            self._build_features()

            # Clean up intermediate files if needed
            self._clean_up_intermediate_files()
        
        # Load data
        self._load_data()

        if self.data_mode == "torch":
            self._to_torch()
        elif self.data_mode == "deepproblog":
            self._to_deepproblog()
        elif self.data_mode == "deeplog":
            self._to_deeplog()
        
    
    def _ensure_directories(self):
        """Create necessary directories."""
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.interim_path.mkdir(parents=True, exist_ok=True)
        self.zeek_dir.mkdir(parents=True, exist_ok=True)
        self.flows_dir.mkdir(parents=True, exist_ok=True)
        self.feature_path.mkdir(parents=True, exist_ok=True)
        self.numpy_path.mkdir(parents=True, exist_ok=True)
    
    def _execute_preprocess_pipeline(self):
        """
        Execute the reverse pipeline for memory efficiency.
        
        Checks stages in reverse order from most processed to least:
        1. Windowed dataset (X/y files) → use directly
        2. General features → construct windows from them
        3. Labeled flows → engineer features then windows
        4. Raw data → preprocess then engineer
        5. Nothing → download then run all steps
        """
        logger.info(f"[{self.dataset_name}] Starting reverse pipeline for scenario: {self.scenario}")
        
        # Stage 3: Check if labeled flows exist
        if self._check_labeled_flows_exist():
            logger.info(f"[{self.dataset_name}] Labeled flows found, engineering features and windows")
            return
        
        # Stage 4: Check if raw data is downloaded
        if self._validate_raw_data():
            logger.info(f"[{self.dataset_name}] Raw data found, preprocessing and engineering")
            self._run_preprocessing()
            return
        
        # Stage 5: Download and run full pipeline
        logger.info(f"[{self.dataset_name}] No data found at any stage, downloading dataset (if necessary) and running full pipeline")
        self._download_dataset()
        self._run_preprocessing()

    
    def _clean_up_intermediate_files(self):
        """Optionally clean up intermediate files to save space."""
        if self.raw_path.exists():
            shutil.rmtree(self.raw_path)
            logger.info(f"[{self.dataset_name}] Cleaned up raw data at {self.raw_path}")
        if self.interim_path.exists():
            shutil.rmtree(self.interim_path)
            logger.info(f"[{self.dataset_name}] Cleaned up interim data at {self.interim_path}")
    

    @abstractmethod
    def _download_dataset(self):
        """Download and extract dataset. Override in subclass if needed."""
        pass

    
    def _check_labeled_flows_exist(self) -> bool:
        """
        Check if labeled flows dataset exists.
        Override in subclass to define flow file locations.
        """
        file_to_be_found = self.data_scenario_path / "all_flows_labeled.csv"
        if file_to_be_found.exists():
            logger.info(f"[{self.dataset_name}] Labeled flows confirmed: {file_to_be_found}")
        return file_to_be_found.exists()


    def _check_preloaded_data(self) -> bool:
        """
        Check if preloaded data (windowed features) exists.
        Returns True if all necessary files are present, False otherwise.
        """
        required_files = [
            self.numpy_path / f"X_{self.split}_{self.split_ratio}.npy",
            self.numpy_path / f"y_{self.split}_{self.split_ratio}.npy",
        ]
        to_load_logic_features = self.define_features()
        keyed_files = [self.numpy_path / f"{key}_{self.split}_{self.split_ratio}.npy" for key in to_load_logic_features]
        required_files.extend(keyed_files)
        all_exist = all(f.exists() for f in required_files)
        if all_exist:
            logger.info(f"[{self.dataset_name}] Preloaded windowed data found for split '{self.split}'")
        else:
            logger.info(f"[{self.dataset_name}] Preloaded windowed data not found, will compute from flows")
        return all_exist


    @abstractmethod
    def _run_preprocessing(self):
        """
        Run flow processing preprocessing steps.
        """
        pass

    
    @abstractmethod
    def _validate_raw_data(self) -> bool:
        """
        Validate if raw data exists and is complete.
        Override in subclass.
        """
        pass

    def define_features(self) -> Dict[str, list]:
        # Select feature group
        if self.feature_group == "base":
            features = BASE_FEATURES
        elif self.feature_group == "port_aware":
            features = PORT_AWARE_FEATURES
        elif self.feature_group == "dpl":
            features = DPL_FEATURES
        else:
            raise ValueError(f"Unknown feature group: {self.feature_group}")
        additional_features = ["start_time", "src_ip", "dst_ip", "sport", "dport", "proto", "orig_index"] #, "service", "local_orig", "local_resp"]
        features.extend(additional_features)
        return features

    def load_labeled_flows(self) -> pd.DataFrame:
        """Load labeled flow CSV file."""
        flows_path = self.data_scenario_path / "all_flows_labeled.csv"
        if not flows_path.exists():
            raise FileNotFoundError(f"Flows not found: {flows_path}")
        return pd.read_csv(flows_path)
    
    def _compute_behavioral_features(self) -> pd.DataFrame:
        """Compute behavioral features from flows."""
        # Load labeled flows
        df_flows = self.load_labeled_flows()
        # Compute behavioral features if not already done
        behavioral_path = self.feature_path / "all_flows_behavioral.csv"
        if not behavioral_path.exists():
            logger.info(f"Computing behavioral features")
            df_behavioral = compute_behavioral_features(df_flows)
            df_behavioral.to_csv(behavioral_path, index=False)
            logger.info(f"Saved behavioral features to {behavioral_path}")
        else:
            logger.info(f"Behavioral features already exist, will load from {behavioral_path}")

    def load_behavioral_features(self) -> pd.DataFrame:
        """Load behavioral features CSV file."""
        behavioral_path = self.feature_path / "all_flows_behavioral.csv"
        if not behavioral_path.exists():
            logger.info(f"Behavioral features not found in {behavioral_path}, computing them now.")
            self._compute_behavioral_features()
        return pd.read_csv(behavioral_path)
    
    def _compute_windowed_features(self) -> dict[str, Any]:
        """Compute windowed features for sequence modeling."""
        logger.info(f"Computing windowed features with window_size={self.window_size}")
        behavioural_flows = self.load_behavioral_features()
        df = sort_by_time(behavioural_flows)
        print(f"[+] Loaded {len(df)} rows from {self.feature_path / "all_flows_behavioral.csv"}")
        print(f"[+] Columns in dataset: {list(df.columns)}")
        df["orig_index"] = df.index

        y_phases = df["phase"]

        # --- Process Features ---
        features_unprocessed, numeric_cols, categorical_cols = filter_features(df, ALL_FEATURES)

        if self._transform_pipeline is not None:
            features_processed = self._transform_pipeline.transform(features_unprocessed)
        else:   
            features_processed, pipeline = process_features(
                X=features_unprocessed,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols
            )
            self._transform_pipeline = pipeline  # Save the pipeline for future use

        if hasattr(features_processed, "toarray"):
            features_processed = features_processed.toarray()

        windows = build_sequences(
            df,
            X=features_processed,
            y=y_phases.values,
            window_size=self.window_size,
            dpl_features=ALL_FEATURES
        )

        logger.info(f"Windowed features computed with window_size={self.window_size}, windows example: {windows[10]}, features_processed shape: {features_processed.shape}")

        windowed_feature_object = {'features_processed': features_processed, 'windows': windows}
        storing_path = self.feature_path / f"windowed_features.pkl"
        with open(storing_path, 'wb') as f:
            pickle.dump(windowed_feature_object, f)
        logger.info(f"Saved windowed features to {storing_path}")

    def _load_windowed_features(self) -> dict[str, Any]:
        """Load windowed features from pickle file."""
        storing_path = self.feature_path / f"windowed_features.pkl"
        if not storing_path.exists():
            raise FileNotFoundError(f"Windowed features not found: {storing_path}")
        with open(storing_path, 'rb') as f:
            windowed_feature_object = pickle.load(f)
        logger.info(f"Loaded windowed features from {storing_path}")
        return windowed_feature_object

    @property
    def transform_pipeline(self):
        """Return the feature processing pipeline."""
        if self._transform_pipeline is None:
            raise ValueError("Transform pipeline has not been computed yet.")
        return self._transform_pipeline


    def _build_features(self):
        logger.info(f"[{self.dataset_name}] Engineering features for {self.scenario}")
        # Compute windowed sequences
        self._compute_windowed_features()
        self._split_and_save_data()


    def _split_and_save_data(self):
        # --- Split Data ---
        windowed_data = self._load_windowed_features()
        windows = windowed_data['windows']
        features_processed = windowed_data['features_processed']

        logger.info(f"fNN feature shape: {features_processed.shape}")
        logger.info(f"Window X shape: {windows[0]['X'].shape}")

        train_windows, test_windows = temporal_split_windows(windows=windows, train_ratio=self.split_ratio, seed=self.seed)
        train_data = pack_windows(train_windows)
        test_data  = pack_windows(test_windows)

        phases = set(train_data["y"]) | set(test_data["y"])
        logger.info(f"Phases in dataset: {sorted(phases)}")
        check_phase_coverage(train_data["y"], "Train set", expected_phases=phases)
        check_phase_coverage(test_data["y"], "Test set", expected_phases=phases)
        
        # --- Save Processed Data ---
        for key, values in train_data.items():
            np.save(self.numpy_path / f"{key}_train_{self.split_ratio}.npy", values)
        for key, values in test_data.items():
            np.save(self.numpy_path / f"{key}_test_{self.split_ratio}.npy", values)

        logger.info(f"[✓] Saved processed data to {self.numpy_path}")
    
    
    def _load_data(self):
        """Load processed data (windowed features) for the specified split."""
        logger.info(f"[{self.dataset_name}] Loading {self.split} split data")
        
        # Load main data
        X_path = self.numpy_path / f"X_{self.split}_{self.split_ratio}.npy"
        y_path = self.numpy_path / f"y_{self.split}_{self.split_ratio}.npy"
        
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"[{self.dataset_name}] Processed windowed data not found for split '{self.split}'.\n"
                f"Expected:\n"
                f"  {X_path}\n"
                f"  {y_path}\n"
                f"Pipeline may have failed during execution. Check logs above for errors."
            )
        
        self.X = np.load(X_path, allow_pickle=True)
        self.labels = np.load(y_path, allow_pickle=True)
        to_load_logic_features = self.define_features()
        print(f"[{self.dataset_name}] Loading additional logic features: {to_load_logic_features}")

        self.logic_features = {
                key: np.load(self.numpy_path / f"{key}_{self.split}_{self.split_ratio}.npy", allow_pickle=True) for key in to_load_logic_features
        }
        
        logger.info(f"[{self.dataset_name}] Loaded {len(self)} samples for split: {self.split}")
        logger.info(f"[{self.dataset_name}] Feature shape: {self.X.shape}, Labels shape: {self.labels.shape}, unique labels: {set(self.labels)}")
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get item from dataset.
        
        Returns:
            Tuple of (features, label)
        """
        x = self.X[idx]
        y = self.labels[idx]
        if self.data_mode == "torch":
            return x, y
        elif self.data_mode == "deepproblog":
            return x, y
        elif self.data_mode == "deeplog":
            phases_tensor = self.phases_tensor[idx]
            return torch.tensor(x, dtype=torch.float32), torch.tensor(phases_tensor, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    

    def _to_torch(self):
        """Convert dataset to PyTorch tensors."""
        self.X = self._to_dense_tensor(self.X)
        self.labels = torch.tensor(self.labels, dtype=torch.long)


    @staticmethod
    def _to_dense_tensor(X):
        dense = [
            w.toarray() if sp.issparse(w) else np.asarray(w, dtype=np.float32)
            for w in X
        ]
        return torch.tensor(np.stack(dense), dtype=torch.float32)

    def _to_deeplog(self):
        self._to_deepproblog()  # DeepLog uses the same logic as DeepProbLog but a different formatting.
        phases_flags = []
        for i in range(len(self)):
            data = self.data[i]
            flags = data['flags']
            phases_flags.append(list(flags.values()))
        self.phases_tensor = torch.tensor(phases_flags, dtype=torch.long)
        self.phases_tensor = torch.sum(self.phases_tensor, dim=1)  # Sum across flags to get phase representation
        # print(f"self.data[0]: {self.data[0]}, phases_tensor[0]: {self.phases_tensor[0]}")
        # print(f"self.data[1000]: {self.data[1000]}, phases_tensor[1000]: {self.phases_tensor[1000]}")
        # print(f"self.data[12736]: {self.data[12736]}, phases_tensor[12736]: {self.phases_tensor[12736]}")
        unique_labels = set(self.labels.tolist())
        print(f"\nUnique labels in dataset: {unique_labels}\n")




    @abstractmethod
    def _to_deepproblog(self):
        """Convert dataset to DeepProbLog compatible format."""
        pass

    @abstractmethod
    def to_query(self):
        """Convert dataset to DeepProbLog query format."""
        pass


__all__ = [
    "AttackDataset",
]
