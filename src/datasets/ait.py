"""
AIT Log Data Set V2 (AIT-LDS V2) implementation.

Each scenario (e.g. santos, fox) provides pcaps per sensor host and labeled netflows.
Processing reproduces the original pipeline: one pcap per sensor host (captures concatenated
in first-packet order, see preprocess/mergecap.py), src/flow_processing (Zeek, CSV, labels)
followed by notebooks/data_processing/ait.ipynb (trim to the simulation period, remove
duplicates, map labels to attack phases).

Flows with equal start times are ordered as in the original data when a reference is available
for the scenario (santos), on any machine; see preprocess/legacy_order.py.

Download: https://zenodo.org/records/5789064 (pcaps) and https://zenodo.org/records/6610489 (netflows).
To reuse local copies, place (or symlink) any of these in <data_root>/ait/<scenario>/raw/:
    <scenario>.zip, <scenario>_netflows.zip, or the extracted <scenario>/ directory.
"""

import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.base import AttackDataset, logger
from src.datasets.preprocess.label_flows import label_ait_flows
from src.datasets.preprocess.mergecap import assemble_host_pcaps, assembly_is_current
from src.datasets.preprocess.pcap_to_zeek import process_ait
from src.datasets.preprocess.zeek_conn_to_csv import zeek_to_csv_ait
from src.utils.locks import replace_atomically


# Mapping of AIT netflow labels to the attack phases of the paper (from ait.ipynb).
EXFIL_LABELS = ["data exfiltration"]
RECON_LABELS = ["dns_brute_force_start", "host_discover_local", "host_discover_dmz", "service_scan", "wpscan", "dirb_scan"]
EXPLOIT_LABELS = [
    "upload_rce_shell", "check_user_id", "check_netstat_t", "read_resolv", "check_network_config",
    "check_ps_a", "check_release", "read_group", "read_passwd", "check_date", "list_web_dir",
    "check_wp_config", "dump_wp_users", "read_profile",
]
CRACKING_LABELS = ["online_cracking"]


def label_phase(label: str) -> int:
    """Attack phase of an AIT label: 1 exfiltration, 2 recon, 3 exploit, 4 cracking, 0 benign."""
    if label in EXFIL_LABELS:
        return 1
    if label in RECON_LABELS:
        return 2
    if label in EXPLOIT_LABELS:
        return 3
    if label in CRACKING_LABELS:
        return 4
    return 0


def _fetch(url: str, destination: Path):
    logger.info(f"Downloading {url} -> {destination}")
    replace_atomically(
        destination, lambda tmp: subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-o", str(tmp), url], check=True)
    )


def _unzip(archive: Path, destination: Path):
    """Extract into a temporary folder, renamed to destination once complete."""
    logger.info(f"Extracting {archive} -> {destination} (this may take a while)")

    def extract(tmp: Path):
        tmp.mkdir(parents=True)
        subprocess.run(["unzip", "-o", "-q", str(archive), "-d", str(tmp)], check=True)

    replace_atomically(destination, extract)


class AITDataset(AttackDataset):
    """AIT-LDS V2: 4 attack phases (exfiltration, recon, exploit, cracking)."""

    dataset_name = "ait"
    data_folder = "ait"
    num_attack_phases = 4
    PORT_ATTRIBUTES = {"dns_port": (53, 53), "http_port": (80, 80), "https_port": (443, 443)}

    # 2: captures concatenated in first-packet order, stable sorts with the tie reference
    # 3: behavioral features computed in the original order of equal-time flows, Zeek with -D
    PIPELINE_VERSION = 3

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

    # Simulation and attack periods per scenario (from ait.ipynb)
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
        scenario = kwargs.get("scenario", args[0] if args else None)
        if scenario not in self.VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario: {scenario}. Must be one of {self.VALID_SCENARIOS}")
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Raw data
    # ------------------------------------------------------------------

    @property
    def pcap_dir(self) -> Path:
        return self.raw_path / "pcaps"

    @property
    def netflows_dir(self) -> Path:
        return self.raw_path / "netflows"

    def _pcaps_present(self) -> bool:
        """One pcap per sensor host, assembled by the current version of preprocess/mergecap.py."""
        return assembly_is_current(self.pcap_dir, self.sensor_hosts)

    def _netflows_present(self) -> bool:
        return all((self.netflows_dir / name).exists() for name in self.netflow_files)

    def _validate_raw_data(self) -> bool:
        ok = self._pcaps_present() and self._netflows_present()
        if not ok:
            logger.info(f"[ait] Raw pcaps/netflows incomplete in {self.raw_path}")
        return ok

    def _extracted_root(self):
        """Directory of the extracted full dataset (the one containing gather/), if any."""
        for candidate in (self.raw_path / self.scenario, self.raw_path / self.scenario / self.scenario):
            if (candidate / "gather").is_dir():
                return candidate
        return None

    def _download_dataset(self):
        """Obtain pcaps and netflows, reusing local archives / extracted data when present."""
        urls = self.download_urls[self.scenario]
        self.raw_path.mkdir(parents=True, exist_ok=True)

        if not self._netflows_present():
            archive = self.raw_path / f"{self.scenario}_netflows.zip"
            if not archive.exists():
                _fetch(urls["netflows"], archive)
            _unzip(archive, self.netflows_dir)

        if not self._pcaps_present():
            root = self._extracted_root()
            if root is None:
                archive = self.raw_path / f"{self.scenario}.zip"
                if not archive.exists():
                    _fetch(urls["full_zip"], archive)
                _unzip(archive, self.raw_path / self.scenario)
                root = self._extracted_root()
                if root is None:
                    raise RuntimeError(f"No gather/ directory found after extracting {archive}")
            # One pcap per sensor host: its captures concatenated in first-packet order
            self.pcap_dir.mkdir(parents=True, exist_ok=True)
            assemble_host_pcaps(input_dir=root, output_dir=self.pcap_dir, hosts=self.sensor_hosts)

    # ------------------------------------------------------------------
    # Preprocessing: pcaps -> labeled flows
    # ------------------------------------------------------------------

    def _run_preprocessing(self):
        labeled_dir = self.interim_path / "labeled"
        labeled_dir.mkdir(parents=True, exist_ok=True)

        # 1. pcap -> Zeek conn.log (one per sensor host)
        expected_logs = [self.zeek_dir / f"log_{host}_conn.log" for host in self.sensor_hosts]
        if not all(p.exists() for p in expected_logs):
            logger.info(f"[ait] Running Zeek on {self.pcap_dir}")
            process_ait(self.pcap_dir, self.zeek_dir)

        # 2. conn.log -> CSV (<host>_flows.csv)
        zeek_to_csv_ait(zeek_dir=self.zeek_dir, flows_dir=self.flows_dir, overwrite=False)

        # 3. Match Zeek flows with the netflow labels
        label_ait_flows(
            flows_dir=self.flows_dir,
            labels_dir=self.netflows_dir,
            out_dir=labeled_dir,
            overwrite=True,
            sort_flows=lambda df: self._sort_flows(df, "labeled"),
            sensor_hosts=self.sensor_hosts,
        )

        # 4. Steps of notebooks/data_processing/ait.ipynb
        df_sim = self._trim_flows_to_simulation_time(labeled_dir / "all_flows_labeled_unprocessed.csv")
        sim_path = labeled_dir / "all_flows_labeled_sim.csv"
        self._remove_duplicates(df_sim).to_csv(sim_path, index=False)
        self._label_flows_with_attack_phases(sim_path)

    def _trim_flows_to_simulation_time(self, unprocessed_path: Path) -> pd.DataFrame:
        sim_start = self.times[self.scenario]["sim_start"]
        sim_end = self.times[self.scenario]["sim_end"]
        df = pd.read_csv(unprocessed_path)
        df["start_time_dt"] = pd.to_datetime(df["start_time"], unit="s")
        df["end_time_dt"] = pd.to_datetime(df["end_time"], unit="s")
        df_sim = df[(df["start_time_dt"] >= sim_start) & (df["end_time_dt"] <= sim_end)]
        logger.info(f"[ait] Trimmed to simulation period {sim_start} - {sim_end}: {len(df)} -> {len(df_sim)} flows")
        return df_sim

    @staticmethod
    def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """Keep one entry per flow hash and sensor host."""
        out = df.drop_duplicates(subset=["flow_hash", "sensor_host"]).drop(
            columns=["flow_hash", "start_hash", "end_hash"]
        )
        logger.info(f"[ait] Removed duplicates: {df.shape} -> {out.shape}")
        return out

    def _label_flows_with_attack_phases(self, sim_path: Path) -> pd.DataFrame:
        # As in the notebook, the phases are added to the re-loaded CSV
        df = pd.read_csv(sim_path)
        df["phase"] = df["label"].apply(label_phase)
        logger.info(f"[ait] Phase distribution: {df['phase'].value_counts().sort_index().to_dict()}")
        replace_atomically(self.labeled_flows_path, lambda tmp: df.to_csv(tmp, index=False))
        return df

    # ------------------------------------------------------------------
    # Context of the flows for the logic programs
    # ------------------------------------------------------------------

    def _phase_flags(self) -> np.ndarray:
        """
        As the original pipeline (FlowDPLDataset in flow_datasets.py). Benign flow: the phases of
        the earlier attack flows from its source or its destination. Attack flow: the phases
        before its own, from its label.
        """
        source, destination = self.logic_features["src_ip"], self.logic_features["dst_ip"]
        seen = defaultdict(set)  # ip -> phases of its earlier attack flows
        flags = np.zeros((len(self), self.num_attack_phases + 1), dtype=bool)  # by phase number
        for i in self._time_order():
            phase = int(self.labels[i])
            if phase == 0:
                flags[i, list(seen[source[i]] | seen[destination[i]])] = True
                continue
            flags[i, 1:phase] = True
            seen[source[i]].add(phase)
            if phase == 2:  # the source of a phase 2 flow also counts as seen in phase 1
                seen[source[i]].add(1)
        return flags[:, 1 : self.num_attack_phases]
