"""
DARPA 2000 LLDOS 1.0 dataset implementation.

This dataset includes two scenarios:
- s1_inside: Inside network traffic
- s1_dmz: DMZ network traffic

Download: Available from official DARPA repositories
"""

from collections import defaultdict
import os
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np


from deepproblog.query import Query
from problog.logic import Term, Constant

from src.datasets.base import (
    AttackDataset,
    logger,
)
from src.feature_engineering.features import BASE_FEATURES, PORT_AWARE_FEATURES, DPL_FEATURES

from src.datasets.preprocess.pcap_to_zeek import run_zeek, process_darpa
from src.datasets.preprocess.zeek_conn_to_csv import zeek_to_csv_darpa
from src.datasets.preprocess.label_flows import label_darpa_flows
from src.datasets.features.statistical_features import compute_behavioral_features


class DARPADataset(AttackDataset):
    """
    DARPA 2000 LLDOS 1.0 dataset.
    Handles raw PCAP processing, flow extraction, and feature engineering.
    
    Can be wrapped for specific use cases:
        LSTM:  lstm_ds = LSTMWrapper(DARPADataset(...))
        DeepProbLog: dpl_ds = DeepProbLogWrapper(DARPADataset(...))
    
    Or use factory functions for convenience:
        lstm_ds = DARPALSTMDataset(...)
        dpl_ds = DARPADeepProbLogDataset(...)
    """
    
    dataset_name = "darpa"
    data_folder = "darpa"
    num_attack_phases = 3  # DARPA dataset has 3 attack phases

    # DARPA datasets are typically available from:
    # https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0.html
    download_urls = {'s1_inside': 'https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0/data_and_labeling/LLS_DDOS_1.0.tar.gz',
                    's1_dmz': 'https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0/data_and_labeling/LLS_DDOS_1.0.tar.gz'}

    VALID_SCENARIOS = ["s1_inside", "s1_dmz"]
    
    def __init__(self, *args, **kwargs):
        if kwargs.get('scenario') not in self.VALID_SCENARIOS:
            raise ValueError(
                f"Invalid scenario: {kwargs.get('scenario')}. "
                f"Must be one of {self.VALID_SCENARIOS}"
            )
        super().__init__(*args, **kwargs)
    
    def _check_unzipped_downloaded_dataset(self) -> bool:
        unzipped_dataset_dir = self.raw_path / "data_and_labeling"
        target_dir = self.raw_path / "data_and_labeling" / f"tcpdump_{self.scenario.split('_')[-1]}"
        unzipped_full_file = target_dir / f"LLS_DDOS_1.0-{self.scenario.split('_')[-1]}.dump"
        unzipped_phase_files = list(target_dir.glob("phase-*-tcpdump-out-dump"))
        print(unzipped_full_file.exists())
        print(len(unzipped_phase_files))
        if unzipped_full_file.exists() and len(unzipped_phase_files) == 5:
            logger.info(f"Found DARPA dataset in unzipped form: {unzipped_dataset_dir}")
            return True
    

    def _check_zipped_downloaded_dataset(self) -> bool:
        zipped_file = self.raw_path / "original_data.tar.gz"
        if zipped_file.exists():
            logger.info(f"Found DARPA dataset archive: {zipped_file}")
            return True
        return False


    def _download_dataset(self):
        """
        Download DARPA dataset if not already present.
        Note: DARPA datasets are often large and may require manual download.
        """
        url = self.download_urls.get(self.scenario)
        if not url:
            raise ValueError(f"No download URL for scenario {self.scenario}")
        
        if self._check_unzipped_downloaded_dataset():
            logger.info(f"DARPA dataset already unzipped, skipping download, but cleaning it up")
            self._cleanup_downloaded_dataset()
            return
        elif self._check_zipped_downloaded_dataset():
            logger.info(f"DARPA dataset already downloaded as archive, skipping download, but extracting it")
            self._extract_dataset()
            self._cleanup_downloaded_dataset()
            return
        else:
            # Use wget or curl to download the dataset
            logger.info(f"Downloading DARPA dataset from {url} to {self.raw_path}")
            try:
                subprocess.run(["curl", "-o", "original_data.tar.gz", url], cwd=str(self.raw_path), check=True)
                logger.info(f"Downloaded DARPA dataset to {self.raw_path}")
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to download DARPA dataset: {e}")
                raise RuntimeError(f"Failed to download DARPA dataset: {e}")
            self._extract_dataset()
            self._cleanup_downloaded_dataset()
            

    def _extract_dataset(self):
        # Unzip the downloaded tar.gz file
        try:
            subprocess.run(["tar", "-xzf", str(self.raw_path / "original_data.tar.gz"), "-C", str(self.raw_path)], check=True)
            logger.info(f"Extracted DARPA dataset to {self.raw_path}")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to extract DARPA dataset: {e}")
            raise RuntimeError(f"Failed to extract DARPA dataset: {e}")


    def _cleanup_downloaded_dataset(self):
        # Move the extracted files to the expected raw_path structure
        target_dir = self.raw_path / "data_and_labeling" / f"tcpdump_{self.scenario.split('_')[-1]}"
        found_files = list(target_dir.glob("*-tcpdump-out-dump"))
        for file in found_files:
            shutil.move(str(file), str(self.raw_path / file.name))
        shutil.move(str(target_dir / f"LLS_DDOS_1.0-{self.scenario.split('_')[-1]}.dump"), str(self.raw_path / f"LLS_DDOS_1.0-{self.scenario.split('_')[-1]}.dump"))
        # Delete the original tar.gz file and extracted directory
        os.remove(str(self.raw_path / "original_data.tar.gz"))
        shutil.rmtree(str(self.raw_path / "data_and_labeling"))


    def _validate_raw_data(self) -> bool:
        """Check if DARPA raw PCAP files exist."""
        # Check for at least one phase PCAP file
        to_be_found_phase_files = [self.raw_path / f"phase-{i}-tcpdump-out-dump" for i in range(1, 6)]
        found_phase_files = list(self.raw_path.glob("phase-*-tcpdump-out-dump"))
        if not set(found_phase_files) == set(to_be_found_phase_files):
            logger.warning(f"Expected DARPA phase files: {to_be_found_phase_files}, but found: {found_phase_files}")
            return False
        
        if not (self.raw_path / f"LLS_DDOS_1.0-{self.scenario.split('_')[-1]}.dump").exists():
            logger.warning(f"Expected DARPA full PCAP file: {self.raw_path / f'LLS_DDOS_1.0-{self.scenario.split('_')[-1]}.dump'} not found")
            return False
        
        logger.info(f"Found {len(found_phase_files)} DARPA phase files and full PCAP file in {self.raw_path}")
        return True
    
    def _run_preprocessing(self):
        """
        Run Zeek processing on PCAP files to extract flow records.
        
        Steps:
        1. Convert PCAP files to Zeek conn.log using pcap_to_zeek
        2. Convert conn.log to CSV using zeek_conn_to_csv
        3. Label flows using attack metadata with label_flows
        """
        logger.info(f"[{self.dataset_name}] Preprocessing {self.scenario}")
        
        # Step 1: PCAP to Zeek
        self._run_pcap_to_zeek()
        
        # Step 2: Zeek logs to CSV
        self._run_zeek_to_csv()
        
        # Step 3: Label flows
        self._run_label_flows()

        # Step 4: Clean up intermediate files
        self._clean_up_intermediate_files()

    
    def _run_pcap_to_zeek(self):
        """Convert PCAP files to Zeek conn.log files."""
        
        if (self.zeek_dir / "all_conn.log").exists() and (self.zeek_dir / "phase1_conn.log").exists():
            logger.info(f"Zeek logs already exist, skipping pcap_to_zeek")
            return
        
        logger.info(f"Converting PCAP files to Zeek logs in {self.zeek_dir}")
        process_darpa(self.raw_path, self.zeek_dir)
    
    def _run_zeek_to_csv(self):
        """Convert Zeek conn.log to CSV format."""
        
        if (self.flows_dir / "all_flows.csv").exists():
            logger.info(f"CSV flows already exist, skipping zeek_conn_to_csv")
            return
        
        logger.info(f"Converting Zeek logs to CSV in {self.flows_dir}")
        zeek_to_csv_darpa(
            zeek_dir=self.zeek_dir,
            flows_dir=self.flows_dir,
            overwrite=True
        )
    
    def _run_label_flows(self):
        """Label flows with attack phase information."""

        if (self.data_scenario_path / "all_flows_labeled.csv").exists():
            logger.info(f"Labeled flows already exist, skipping label_flows")
            return
        
        logger.info(f"Labeling flows in {self.data_scenario_path}")
        label_darpa_flows(flows_dir=self.flows_dir,
                        out_dir=self.data_scenario_path,
                        overwrite=False)

    def _to_deepproblog(self):
        """Convert dataset to DeepProbLog compatible format."""
        print("Building DARPA 2000 dataset with multi-step logic...")
        data = []

        # DARPA specific
        flags_map = {}
        for i in range(1, self.num_attack_phases+1):
            key = f"phase{i}"
            flags_map[key] = [1 if j < i else 0 for j in range(1, self.num_attack_phases)]

        # Running history
        attacker_phase_history = defaultdict(set)  # attacker_ip -> set of phases seen so far
        compromised_flag = False

        # Sort temporally
        times = self.logic_features["start_time"].astype(float)
        time_order = np.argsort(times)

        for sorted_i in time_order:
            # Load logic features
            src_ip = self.logic_features["src_ip"][sorted_i]
            dst_ip = self.logic_features["dst_ip"][sorted_i]
            dport = self.logic_features["dport"][sorted_i]

            prot_map = {"icmp": 1, "tcp": 6, "udp": 17}
            protocol = str(self.logic_features["proto"][sorted_i])
            protocol = prot_map.get(protocol, 0) # default to 0 if unknown

            local_orig = str(self.logic_features["local_orig"][sorted_i]) # T or F
            local_resp = str(self.logic_features["local_resp"][sorted_i]) # T or F
            local_orig = 1 if local_orig == "T" else 0
            local_resp = 1 if local_resp == "T" else 0

            # Determine label
            curr_phase = self.labels[sorted_i]
            if curr_phase == 0:
                label = "benign"
            else:
                label = f"phase{curr_phase}"
            
            print(f"Processing flow {sorted_i}/{len(self)}: src={src_ip}, dst={dst_ip}, dport={dport}, protocol={protocol}, local_orig={local_orig}, local_resp={local_resp}, phase={curr_phase}, label={label}", end="\r")

            # Phase flags based on history
            src_history = attacker_phase_history[src_ip]
            dst_history = attacker_phase_history[dst_ip]
            history = src_history.union(dst_history)

            flags = {
                p: int(p in history)
                for p in range(1, self.num_attack_phases) # flags for phases 1 to 4
            }

            # Attack phases should not have their own flag set
            if curr_phase != 0 and curr_phase != self.num_attack_phases: 
                flags[curr_phase] = 0
            
            # If already compromised, and not phase 4, set all flags
            if compromised_flag and curr_phase != (self.num_attack_phases - 1): 
                flags = {p: 1 for p in range(1, self.num_attack_phases)} 

            # Sanity check
            if curr_phase != 0:
                expected_flags = flags_map.get(label, [0 for _ in range(1, self.num_attack_phases)])
                curr_flags = [flags.get(p, 0) for p in range(1, self.num_attack_phases)]
                if curr_flags != expected_flags:
                    raise ValueError(f"Sanity check failed for flow with label {label}: expected {expected_flags}, got {flags}!")

            # Store data
            data.append({
                "dpl_index": int(sorted_i),
                "orig_index": int(self.logic_features["orig_index"][sorted_i]),
                "phase": int(curr_phase),
                "label": label,
                "flags": flags,
                "local_orig": local_orig,
                "local_resp": local_resp,
                "dport": dport,
                "protocol": protocol,
            })

            # Update history
            attacker_phase_history[src_ip].add(curr_phase)

            if curr_phase == (self.num_attack_phases - 1):  # phase4
                compromised_flag = True

        print()

        # Restore original shuffled order
        data_sorted = data
        data = [None] * len(data_sorted)
        for new_pos, original_pos in enumerate(time_order):
            data[original_pos] = data_sorted[new_pos]

        self.data = data

        print(f"[✓] Converted dataset into DeepProbLog compatible processing with {len(self.data)} samples.")
    

    def to_query(self, i):  
        ex = self.data[i]
        flags = ex["flags"]

        X = Term("X")

        sub = {
            X: Term("tensor", Term(self.split_name, Constant(i)))
        }

        query_term = Term(
            "multi_step",
            X,
            Constant(flags.get(1, 0)),
            Constant(flags.get(2, 0)),
            Constant(flags.get(3, 0)),
            Constant(flags.get(4, 0)),
            Constant(ex["local_orig"]),
            Constant(ex["local_resp"]),
            Constant(ex["dport"]),
            Constant(ex["protocol"]),
            Term(ex["label"]),
        )

        q = Query(query=query_term, substitution=sub, p=1.0)

        if self.save_queries:
            self._query_buffer.append(str(q))

        return q

