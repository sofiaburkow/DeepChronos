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

from src.datasets.preprocess.mergecap import convert_and_copy_pcap_files
from src.datasets.preprocess.pcap_to_zeek import process_ait
from src.datasets.preprocess.zeek_conn_to_csv import zeek_to_csv_ait
from src.datasets.preprocess.label_flows import label_ait_flows


class AITDataset(AttackDataset):
    """
   AITv2 dataset.
    Handles raw PCAP processing, flow extraction, and feature engineering.
    
    Can be wrapped for specific use cases:
        LSTM:  lstm_ds = LSTMWrapper(AITDataset(...))
        DeepProbLog: dpl_ds = DeepProbLogWrapper(AITDataset(...))
    
    Or use factory functions for convenience:
        lstm_ds = AITLSTMDataset(...)
        dpl_ds = AITDeepProbLogDataset(...)
    """
    
    dataset_name = "ait"
    data_folder = "ait"
    num_attack_phases = 4
    
    # AIT datasets are typically available from:
    # https://zenodo.org/records/5789064
    download_urls = {'fox': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/fox.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/fox_netflows.zip',
                            },
                    'harrison': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/harrison.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/harrison_netflows.zip',
                            },
                    'russellmitchell': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/russellmitchell.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/russellmitchell_netflows.zip',
                            },
                    'santos': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/santos.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/santos_netflows.zip',
                            },
                    'shaw': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/shaw.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/shaw_netflows.zip',
                            },
                    'wardbeck': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/wardbeck.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/wardbeck_netflows.zip',
                            },
                    'wheeler': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/wheeler.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/wheeler_netflows.zip',
                            },
                    'wilson': {
                                'full_zip': 'https://zenodo.org/records/5789064/files/wilson.zip',
                                'netflows': 'https://zenodo.org/records/6610489/files/wilson_netflows.zip',
                            },
                    }

    VALID_SCENARIOS = list(download_urls.keys())

    sensor_hosts = ["cloud_share", "inet-firewall", "internal_share", "intranet_server", "mail", "vpn", "webserver", "attacker_0"]
    netflow_files = ["tcp_complete.csv", "tcp_nocomplete.csv", "udp_complete.csv"]

    times = {
        "fox": {
            "sim_start": pd.Timestamp("2022-01-15 00:00"),
            "sim_end": pd.Timestamp("2022-01-20 00:00"),
            "attack_start": pd.Timestamp("2022-01-18 11:59"),
            "attack_end": pd.Timestamp("2022-01-18 13:15"),
        },
        "harrison": {
            "sim_start": pd.Timestamp("2022-02-04 00:00"),
            "sim_end": pd.Timestamp("2022-02-09 00:00"),
            "attack_start": pd.Timestamp("2022-02-08 07:07"),
            "attack_end": pd.Timestamp("2022-02-08 08:38"),
        },
        "russellmitchell": {
            "sim_start": pd.Timestamp("2022-01-21 00:00"),
            "sim_end": pd.Timestamp("2022-01-25 00:00"),
            "attack_start": pd.Timestamp("2022-01-24 03:01"),
            "attack_end": pd.Timestamp("2022-01-24 04:39"),
        },
        "santos": {
            "sim_start": pd.Timestamp("2022-01-14 00:00"),
            "sim_end": pd.Timestamp("2022-01-18 00:00"),
            "attack_start": pd.Timestamp("2022-01-17 11:15"),
            "attack_end": pd.Timestamp("2022-01-17 11:59"),
        },
        "shaw": {
            "sim_start": pd.Timestamp("2022-01-25 00:00"),
            "sim_end": pd.Timestamp("2022-01-31 00:00"),
            "attack_start": pd.Timestamp("2022-01-29 14:37"),
            "attack_end": pd.Timestamp("2022-01-29 15:21"),
        },
        "wardbeck": {
            "sim_start": pd.Timestamp("2022-01-19 00:00"),
            "sim_end": pd.Timestamp("2022-01-24 00:00"),
            "attack_start": pd.Timestamp("2022-01-23 12:10"),
            "attack_end": pd.Timestamp("2022-01-23 12:56"),
        },
        "wheeler": {
            "sim_start": pd.Timestamp("2022-01-26 00:00"),
            "sim_end": pd.Timestamp("2022-01-31 00:00"),
            "attack_start": pd.Timestamp("2022-01-30 07:35"),
            "attack_end": pd.Timestamp("2022-01-30 17:53"),
        },
        "wilson": {
            "sim_start": pd.Timestamp("2022-02-03 00:00"),
            "sim_end": pd.Timestamp("2022-02-09 00:00"),
            "attack_start": pd.Timestamp("2022-02-07 10:57"),
            "attack_end": pd.Timestamp("2022-02-07 11:49"),
        },
    }
    
    def __init__(self, *args, **kwargs):
        if kwargs.get('scenario') not in self.VALID_SCENARIOS:
            raise ValueError(
                f"Invalid scenario: {kwargs.get('scenario')}. "
                f"Must be one of {self.VALID_SCENARIOS}"
            )
        super().__init__(*args, **kwargs)
    

    def _check_zipped_downloaded_dataset(self) -> bool:
        zipped_file_full = self.raw_path / f"{self.scenario}.zip"
        zipped_file_netflows = self.raw_path / f"{self.scenario}_netflows.zip"
        if zipped_file_full.exists() and zipped_file_netflows.exists():
            logger.info(f"Found AIT dataset archives: {zipped_file_full} and {zipped_file_netflows}")
            return True
        return False


    def _download_dataset(self):
        """
        Download AIT dataset if not already present.
        Note: AIT datasets are often large and may require manual download.
        """
        urls = self.download_urls.get(self.scenario)
        if not urls:
            raise ValueError(f"No download URLs for scenario {self.scenario}")

        if self._check_zipped_downloaded_dataset():
            logger.info(f"AIT dataset already downloaded as archive, skipping download, but extracting it")
            self._extract_dataset()
            self._cleanup_downloaded_dataset()
            return
        else:
            # Use wget or curl to download the dataset
            logger.info(f"Downloading AIT full dataset from {urls['full_zip']} to {self.raw_path}")
            try:
                subprocess.run(["curl", "-o", f"{self.scenario}.zip", urls['full_zip']], cwd=str(self.raw_path), check=True)
                logger.info(f"Downloaded AIT dataset to {self.raw_path}")
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to download AIT dataset: {e}")
                raise RuntimeError(f"Failed to download AIT dataset: {e}")
            logger.info(f"Downloading AIT netflows dataset from {urls['netflows']} to {self.raw_path}")
            try:
                subprocess.run(["curl", "-o", f"{self.scenario}_netflows.zip", urls['netflows']], cwd=str(self.raw_path), check=True)
                logger.info(f"Downloaded AIT netflows dataset to {self.raw_path}")
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to download AIT netflows dataset: {e}")
                raise RuntimeError(f"Failed to download AIT netflows dataset: {e}")
            self._extract_dataset()
            self._cleanup_downloaded_dataset()
            

    def _extract_dataset(self):
        # Unzip the downloaded tar.gz file
        logger.info(f"Extracting AIT full dataset to {self.raw_path}. This may take a while...")
        try:
            subprocess.run(["unzip", "-o", "-q", f"{self.scenario}.zip", "-d", f"{self.scenario}"], check=True, cwd=str(self.raw_path))
            logger.info(f"Extracted AIT full dataset to {self.raw_path}.")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to extract AIT dataset: {e}")
            raise RuntimeError(f"Failed to extract AIT dataset: {e}")
        logger.info(f"Extracting AIT netflows dataset to {self.raw_path}.")
        try:
            subprocess.run(["unzip", "-o", "-q", f"{self.scenario}_netflows.zip", "-d", "netflows"], check=True, cwd=str(self.raw_path))
            logger.info(f"Extracted AIT netflows dataset to {self.raw_path}.")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to extract AIT netflows dataset: {e}")
            raise RuntimeError(f"Failed to extract AIT netflows dataset: {e}")


    def _cleanup_downloaded_dataset(self):
        # Move the extracted files to the expected raw_path structure
        input_dir = self.raw_path / self.scenario
        output_dir = self.raw_path / "pcaps"
        os.makedirs(output_dir, exist_ok=True)
        convert_and_copy_pcap_files(input_dir=input_dir, output_dir=output_dir)
        # Delete the original .zip file and extracted directory
        os.remove(str(self.raw_path / f"{self.scenario}.zip"))
        os.remove(str(self.raw_path / f"{self.scenario}_netflows.zip"))
        shutil.rmtree(str(input_dir), ignore_errors=True)


    def _validate_raw_data(self) -> bool:
        """Check if AIT raw PCAP and netflow files exist."""
        to_be_found_pcap_files = [self.raw_path / "pcaps" / f"log_{host}.pcap" for host in self.sensor_hosts]
        found_pcap_files = list((self.raw_path / "pcaps").glob("log_*.pcap"))
        if not set(found_pcap_files) == set(to_be_found_pcap_files):
            logger.warning(f"Expected AIT pcap files: {to_be_found_pcap_files}, but found: {found_pcap_files}")
            return False
        to_be_found_netflow_files = [self.raw_path / "netflows" / netflow for netflow in self.netflow_files]
        found_netflow_files = list((self.raw_path / "netflows").glob("*.csv"))
        if not set(found_netflow_files) == set(to_be_found_netflow_files):
            logger.warning(f"Expected AIT netflow files: {to_be_found_netflow_files}, but found: {found_netflow_files}")
            return False
        logger.info(f"Found {len(found_pcap_files)} AIT pcap files and {len(found_netflow_files)} AIT netflow files in {self.raw_path}")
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
        to_be_found_zeek_logs = [self.zeek_dir / f"log_{host}_conn.log" for host in self.sensor_hosts]
        found_zeek_logs = list(self.zeek_dir.glob("log_*_conn.log"))
        if set(found_zeek_logs) == set(to_be_found_zeek_logs):
            logger.info(f"Zeek logs already exist, skipping pcap_to_zeek")
            return
        
        logger.info(f"Converting PCAP files to Zeek logs in {self.zeek_dir}")
        process_ait((self.raw_path / "pcaps"), self.zeek_dir)
    
    def _run_zeek_to_csv(self):
        """Convert Zeek conn.log to CSV format."""
        to_be_found_csv_flows = [self.flows_dir / f"log_{host}_flows.csv" for host in self.sensor_hosts]
        found_csv_flows = list(self.flows_dir.glob("log_*_flows.csv"))
        if set(found_csv_flows) == set(to_be_found_csv_flows):
            logger.info(f"CSV flows already exist, skipping zeek_conn_to_csv")
            return        
        logger.info(f"Converting Zeek logs to CSV in {self.flows_dir}")
        zeek_to_csv_ait(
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
        label_ait_flows(flows_dir=self.flows_dir,
                        labels_dir=self.raw_path / "netflows",
                        out_dir=self.data_scenario_path,
                        overwrite=False)
        
        trimmed_df = self._trim_flows_to_simulation_time()
        trimmed_clean_df = self._remove_duplicates(trimmed_df)
        labeled_df = self._label_flows_with_attack_phases(trimmed_clean_df)

    def _trim_flows_to_simulation_time(self):
        """Trim flows to the simulation time window."""
        sim_start = self.times[self.scenario]["sim_start"]
        sim_end = self.times[self.scenario]["sim_end"]
        labeled_flows_file = self.data_scenario_path / "all_flows_labeled_unprocessed.csv"
        if not labeled_flows_file.exists():
            raise FileNotFoundError(f"Labeled flows file {labeled_flows_file} does not exist.")
        df_all_sensors = pd.read_csv(labeled_flows_file)
        df_all_sensors["start_time_dt"] = pd.to_datetime(df_all_sensors["start_time"], unit="s")
        df_all_sensors["end_time_dt"] = pd.to_datetime(df_all_sensors["end_time"], unit="s")
        print(f"Full dataset time range: {df_all_sensors['start_time_dt'].min()} to {df_all_sensors['end_time_dt'].max()}")
        print("Total flows in combined dataset:", len(df_all_sensors))
        # Trim to simulation period
        df_sim = df_all_sensors[(df_all_sensors["start_time_dt"] >= sim_start) & (df_all_sensors["end_time_dt"] <= sim_end)]
        print(f"Simulation period: {sim_start} to {sim_end}")
        print(f"Total flows in simulation period: {len(df_sim)}")
        return df_sim

    def _remove_duplicates(self, df):
        df_netflows = pd.read_csv(self.raw_path / "netflows" / "all_netflows.csv")
        df_netflows_labels_counts = df_netflows["label"].value_counts()
        netflows_labels = df_netflows["label"].unique()
        observed_labels = set()
        observed_labels_counts = {}
        for label in df["label"].unique():
            observed_labels.add(label)
            observed_labels_counts[label] = len(df[df["label"] == label])
        logger.info(f"Unique labels observed across all sensors: {list(observed_labels)}")
        missing_labels = [label for label in netflows_labels if label not in observed_labels]
        logger.info(f"Labels in netflows but not observed: {missing_labels}")
        df_sim_no_duplicates = df.drop_duplicates(subset=["flow_hash", "sensor_host"]).drop(columns=["flow_hash", "start_hash", "end_hash"])
        logger.info(f"Removed duplicates: dataframe shape before {df.shape}, while new shape is {df_sim_no_duplicates.shape}.")
        df_sim_no_duplicates.to_csv((self.data_scenario_path / "all_flows_labeled_sim.csv"), index=False)
        # Labeling the flows with attack phases
        return df_sim_no_duplicates

    def _label_flows_with_attack_phases(self, df):
        # From netflows labeling file:
        benign_tcp_complete_labels = ["browsing/update", "benign_share", "mail", "monitoring", "HTTP(S) intra", "HTTP(S) DMZ", "SSH", "proxy", "HTTPS", "HTTP", "DNS", "update/command on unassigned port"]
        benign_tcp_nocomplete_labels = ["broken flow - benign"]
        benign_udp_labels = ["NTP", "bootp", "OpenVPN", "STUN VoIP", "NetBIOS", "QUIC", "mDNS", "mDNSv6", "GoogleDNS", "systemd-resolver (local)", "benign DNS", "benign DNS - attacker requesting updates"]

        benign_labels = benign_tcp_complete_labels + benign_tcp_nocomplete_labels + benign_udp_labels + ["benign"]
        # From netflows labeling file:

        # foothold_labels = ["vpn_connect", "traceroute", "host_discover_local", "host_discover_dmz", "dns_brute_force_start", "service_scan", "wpscan", "dirb_scan", "upload_rce_shell", "host_recon_commands", "online_cracking", "run_cracking"]
        # pwd_cracking_labels = ["Password cracking"]
        # check_labels = ["check_df", "read_passwd", "check_id", "check_last", "read_resolv", "dump_wp_users", "check_who", "check_wp_config", "clear", "list_l", "check_netstat_l", "check_user_id", "check_uptime", "check_netstat_t", "read_group", "list_web_dir", "check_uname_r", "check_ps_a", "check_uname_a", "check_pwd", "check_network_config", "check_whoami", "list_home", "list_www", "check_meminfo", "check_netstat_nat", "check_date", "check_release", "read_profile"]

        exfil = ['data exfiltration']
        recon = ['dns_brute_force_start', 'host_discover_local', 'host_discover_dmz', 'service_scan', 'wpscan', 'dirb_scan']
        exploit = ['upload_rce_shell', 'check_user_id', 'check_netstat_t', 'read_resolv', 'check_network_config', 'check_ps_a', 'check_release', 'read_group', 'read_passwd', 'check_date', 'list_web_dir', 'check_wp_config', 'dump_wp_users', 'read_profile']
        cracking = ['online_cracking']

        msa_labels = recon + exploit + cracking + exfil

        df_attack_period = df[(df['start_time_dt'] >= self.times[self.scenario]["attack_start"]) & (df['end_time_dt'] <= self.times[self.scenario]["attack_end"])]

        df_msa = df_attack_period[df_attack_period["label"].isin(msa_labels)]

        phase_bounds_msa = (
            df_msa
            .groupby('label')['start_time_dt']
            .agg(['min', 'max'])
            .sort_values('min')
        )
        phase_bounds_msa_no_exfil = (
            df_msa[df_msa['label'] != 'data exfiltration']
            .groupby('label')['start_time_dt']
            .agg(['min', 'max'])
            .sort_values('min')
        )

        def label_phase(label):
            if label in exfil:
                return 1
            if label in recon:
                return 2
            elif label in exploit:
                return 3
            elif label in cracking:
                return 4
            else: # benign or unknown
                return 0
            
        df["phase"] = df["label"].apply(label_phase)
        label_counts = df["phase"].value_counts()
        print("Phase distribution:")
        print(label_counts)
        df.to_csv((self.data_scenario_path / "all_flows_labeled.csv"), index=False)

        return df

    
    def _clean_up_intermediate_files(self):
        """Optionally clean up intermediate files to save space."""
        if self.raw_path.exists():
            shutil.rmtree(self.raw_path)
            logger.info(f"[{self.dataset_name}] Cleaned up raw data at {self.raw_path}")
        if self.interim_path.exists():
            shutil.rmtree(self.interim_path)
            logger.info(f"[{self.dataset_name}] Cleaned up interim data at {self.interim_path}")
        found_csv_files = list(self.data_scenario_path.glob("*.csv"))
        csvs_to_clean = [f for f in found_csv_files if f.name not in ["all_flows_labeled.csv"]]
        for csv_file in csvs_to_clean:
            shutil.rmtree(csv_file, ignore_errors=True)

    def _to_deepproblog(self):
        print("Converting dataset into DeepLog compatible processing...")
        data = []

        # AIT specific
        flags_map = {}
        for i in range(1, self.num_attack_phases+1):
            key = f"phase{i}"
            flags_map[key] = [1 if j < i else 0 for j in range(1, self.num_attack_phases)]

        # Running history
        attacker_phase_history = defaultdict(set)  # attacker_ip -> set of phases seen so far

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

            print(f"Processing flow {sorted_i}/{len(self)}: src={src_ip}, dst={dst_ip}, dport={dport}, protocol={protocol}, phase={curr_phase}, label={label}", end="\r")

            # Phase flags based on history
            src_history = attacker_phase_history[src_ip]
            dst_history = attacker_phase_history[dst_ip]
            history = src_history.union(dst_history)

            if curr_phase == 0:
                flags = {
                    p: int(p in history)
                    for p in range(1, self.num_attack_phases)
                }
            else:
                flags = {
                    p: 1 if p < curr_phase else 0
                    for p in range(1, self.num_attack_phases)
                }
            
            # Sanity check
            if curr_phase != 0:
                expected_flags = flags_map.get(label, [0 for _ in range(1, self.num_attack_phases)])
                curr_flags = [flags.get(p, 0) for p in range(1, self.num_attack_phases)]
                if curr_flags != expected_flags:
                    raise ValueError(f"Sanity check failed for flow with label {label}: expected {expected_flags}, got {curr_flags}")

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
            if curr_phase != 0:
                attacker_phase_history[src_ip].add(curr_phase)

            if curr_phase == 2:
                attacker_phase_history[src_ip].add(1)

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
