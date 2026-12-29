"""
AIT Log Data Set V2 (AIT-LDS V2) implementation.

Each scenario (e.g. santos, fox) provides pcaps per sensor host and labeled netflows.
Processing reproduces the original pipeline: Zeek on the captures of each sensor host (one after
the other in first-packet order, see preprocess/captures.py), src/flow_processing (CSV, labels)
followed by notebooks/data_processing/ait.ipynb (trim to the simulation period, remove
duplicates, map labels to attack phases).

attacker_0 has two recordings that overlap in time. In santos and fox, Zeek reads them one after the
other, as in the paper's data. In the other scenarios it reads each on its own: one after the other,
Zeek would log the traffic in both up to several times (see run_zeek_on_recordings).

Flows with equal start times are ordered as in the original data when a reference is available
for the scenario (santos and fox), on any machine; see preprocess/legacy_order.py.

Download: https://zenodo.org/records/5789064 (pcaps) and https://zenodo.org/records/6610489 (netflows).

Every flow has two labels: the original one (columns label, phase), of the published netflows and of
the paper, and the corrected one (label_corrected, phase_corrected, with its label_evidence), from what
the attacker did (see preprocess/corrected_labels.py). AITDataset(label_set="corrected") uses the second.

The pcaps (7-27 GB per scenario) are not kept: the captures of one sensor host at a time are read
from the archive on Zenodo, given to Zeek and deleted. What stays is the Zeek logs (about 100 MB).
To use local copies instead, place (or symlink) any of these in <data_root>/ait/<scenario>/raw/;
they are never deleted, unless cleanup=True:
    <scenario>.zip, <scenario>_netflows.zip, or the extracted <scenario>/ directory.
"""

import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.base import AttackDataset, logger
from src.datasets.history import appeared_before
from src.datasets.preprocess.captures import CaptureArchive, capture_files_by_host
from src.datasets.preprocess.corrected_labels import correct_labels, read_attack_steps, read_dns_queries
from src.datasets.preprocess.label_flows import label_ait_flows
from src.datasets.preprocess.pcap_to_zeek import run_zeek_on_recordings
from src.datasets.preprocess.zeek_conn_to_csv import zeek_to_csv_ait
from src.utils.locks import replace_atomically, write_text_atomically


# Mapping of AIT netflow labels to the attack phases of the paper (from ait.ipynb): the original labels.
# The corrected ones do not start from these labels, see preprocess/corrected_labels.py.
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
    """Download a file with curl; the destination appears only once the download is complete."""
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
    LABEL_SETS = {"original": "phase", "corrected": "phase_corrected"}
    PORT_ATTRIBUTES = {"dns_port": (53, 53), "http_port": (80, 80), "https_port": (443, 443)}

    # Sizes in bytes for the signs of the attack (_sign_attributes), chosen on santos only. There the hidden
    # program that the attacker uploads has 506,567, the other web requests of the attack at most 34,609; most
    # DNS queries of the leak have 266 to 268, the other DNS queries of the attack at most 129. The rest of the
    # leak has no size in the Zeek logs (copies without an answer): leak_pair recognises it
    LARGE_UPLOAD = 100_000
    LONG_QUERY = 200

    # The signs v2 add these. In harrison the queries of the leak are shorter, 151 to 200 bytes, so its leak query
    # starts at 150: this one was not chosen on santos only. The answers to the attacker's commands on the hacked
    # server have about 507,000 bytes. A scan opens many connections, or reaches many machines, in a minute
    LEAK_QUERY = 150
    BIG_ANSWER = 400_000
    SCAN_CONNECTIONS = 100
    SCAN_TARGETS = 20
    VPN_PORT = 1194

    # 2: captures concatenated in first-packet order, stable sorts with the tie reference
    # 3: behavioral features computed in the original order of equal-time flows, Zeek with -D
    # 4: corrected labels next to the original ones
    PIPELINE_VERSION = 4

    # Version of the Zeek logs. They need the captures again (hours of download), so a new
    # PIPELINE_VERSION keeps them; bump this one when the logs themselves must change.
    LOGS_VERSION = 1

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
    PAPER_SCENARIOS = ("santos", "fox")     # built exactly as the paper's data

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
        """The arguments of AttackDataset; the scenario must be one of VALID_SCENARIOS."""
        scenario = kwargs.get("scenario", args[0] if args else None)
        if scenario not in self.VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario: {scenario}. Must be one of {self.VALID_SCENARIOS}")
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Raw data
    # ------------------------------------------------------------------

    @property
    def netflows_dir(self) -> Path:
        """Folder of the netflow CSVs, which carry the labels of the AIT authors."""
        return self.raw_path / "netflows"

    @property
    def _attack_log(self) -> Path:
        """The attacker's own log: when each step of the attack started."""
        return self.raw_path / "attacks.log"

    @property
    def _captures_record(self) -> Path:
        """The captures behind the Zeek logs, per sensor host in the order Zeek read them."""
        return self.zeek_dir / "captures.json"

    def _zeek_log(self, host: str) -> Path:
        """The Zeek log with the connections that one sensor host recorded."""
        return self.zeek_dir / f"log_{host}_conn.log"

    def _derived_outputs(self) -> list[Path]:
        """Without the Zeek logs, which have their own version."""
        return [self.flows_dir, self.interim_path / "labeled", self.labeled_flows_path,
                self.behavioral_path, self.processed_path]

    def _netflows_present(self) -> bool:
        """Whether all netflow CSVs are there."""
        return all((self.netflows_dir / name).exists() for name in self.netflow_files)

    def _validate_raw_data(self) -> bool:
        """The netflows. The captures are read later, only for the sensor hosts without a Zeek log."""
        return self._netflows_present()

    def _download_dataset(self):
        """Obtain the netflows, reusing a local archive when present."""
        self.raw_path.mkdir(parents=True, exist_ok=True)
        archive = self.raw_path / f"{self.scenario}_netflows.zip"
        if not archive.exists():
            _fetch(self.download_urls[self.scenario]["netflows"], archive)
        _unzip(archive, self.netflows_dir)

    def _archive(self) -> CaptureArchive:
        """The archive of the full dataset: the local copy, or the one on Zenodo."""
        local = self.raw_path / f"{self.scenario}.zip"
        return CaptureArchive(local if local.exists() else self.download_urls[self.scenario]["full_zip"])

    def _obtain_attack_log(self):
        """2 KB of the full dataset."""
        if self._attack_log.exists():
            return
        name, root = "gather/attacker_0/logs/attacks.log", self._extracted_root()
        content = (root / name).read_bytes() if root is not None else self._archive().read(name)
        replace_atomically(self._attack_log, lambda tmp: tmp.write_bytes(content))

    def _extracted_root(self):
        """Directory of the extracted full dataset (the one containing gather/), if any."""
        for candidate in (self.raw_path / self.scenario, self.raw_path / self.scenario / self.scenario):
            if (candidate / "gather").is_dir():
                return candidate
        return None

    # ------------------------------------------------------------------
    # Captures -> Zeek logs, one sensor host at a time
    # ------------------------------------------------------------------

    def _make_zeek_logs(self):
        """
        Zeek log of every sensor host that has none. Captures that are not on disk are read from the
        archive, and deleted once Zeek has read them. If the process stops, the next one starts
        from the last complete capture.
        """
        record = json.loads(self._captures_record.read_text()) if self._captures_record.exists() else {}
        if record.get("version", self.LOGS_VERSION) != self.LOGS_VERSION:
            shutil.rmtree(self.zeek_dir)
            shutil.rmtree(self.flows_dir, ignore_errors=True)
            record = {}
        hosts = [host for host in self.sensor_hosts if not self._zeek_log(host).exists()]
        if not hosts:
            return

        root = self._extracted_root()
        if root is not None:        # local captures, already extracted: read in place
            captures, temporary = capture_files_by_host(root), None
        else:
            archive = self._archive()
            root = temporary = self.interim_path / "captures"
        for host in hosts:
            logger.info(f"[ait/{self.scenario}] {host}: captures -> Zeek log")
            files = captures.get(host) if temporary is None else archive.extract_captures(host, temporary)
            if not files:
                raise FileNotFoundError(f"No captures of {host} under {root}/gather")
            run_zeek_on_recordings(self._recordings(files), self.zeek_dir, self._zeek_log(host).name,
                                   dns_name=f"log_{host}_dns.log.gz")
            record = {"version": self.LOGS_VERSION, "hosts": record.get("hosts", {})}
            record["hosts"][host] = [str(file.relative_to(root)) for file in files]
            write_text_atomically(self._captures_record, json.dumps(record, indent=2))
            if temporary is not None:
                shutil.rmtree(temporary)

    def _recordings(self, files: list[Path]) -> list[list[Path]]:
        """
        The captures of a host that Zeek reads one after the other. The captures in one folder follow
        each other (one recording, cut at 1 GB); those of different folders are different recordings.
        """
        if self.scenario in self.PAPER_SCENARIOS:
            return [files]
        recordings = defaultdict(list)
        for file in files:
            recordings[file.parent].append(file)
        return list(recordings.values())

    # ------------------------------------------------------------------
    # Preprocessing: pcaps -> labeled flows
    # ------------------------------------------------------------------

    def _run_preprocessing(self):
        """From the captures to the flows with their attack phases (step by step below)."""
        labeled_dir = self.interim_path / "labeled"
        labeled_dir.mkdir(parents=True, exist_ok=True)

        # 1. pcaps -> Zeek conn.log (one per sensor host)
        self._make_zeek_logs()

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

        # 4. Steps of notebooks/data_processing/ait.ipynb, and the corrected labels
        self._obtain_attack_log()
        df_sim = self._trim_flows_to_simulation_time(labeled_dir / "all_flows_labeled_unprocessed.csv")
        sim_path = labeled_dir / "all_flows_labeled_sim.csv"
        self._remove_duplicates(df_sim).to_csv(sim_path, index=False)
        self._label_flows_with_attack_phases(sim_path)

    def _trim_flows_to_simulation_time(self, unprocessed_path: Path) -> pd.DataFrame:
        """Keep the flows that start and end within the simulated days of the scenario."""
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
        """
        Add the phase of every flow and save the flows: column "phase" from the labels of the AIT
        authors, and the columns of the corrected labels (see preprocess/corrected_labels.py).
        """
        # As in the notebook, the phases are added to the re-loaded CSV
        df = pd.read_csv(sim_path)
        df["phase"] = df["label"].apply(label_phase)
        queries = [read_dns_queries(self._zeek_log(host), self.zeek_dir / f"log_{host}_dns.log.gz").assign(sensor_host=host)
                   for host in self.sensor_hosts]
        df = df.join(correct_labels(df, read_attack_steps(self._attack_log), pd.concat(queries, ignore_index=True)))
        for label_set, column in self.LABEL_SETS.items():
            logger.info(f"[ait] Phases, {label_set} labels: {df[column].value_counts().sort_index().to_dict()}")
        replace_atomically(self.labeled_flows_path, lambda tmp: df.to_csv(tmp, index=False))
        return df

    def _clean_up_intermediate_files(self):
        """
        Delete what can be made again in minutes from the files that stay: the Zeek logs, the
        archive of the netflows and the attacker's log (about 100 MB). Local copies of the captures
        are deleted too; of symlinks, only the link.
        """
        keep = {self.zeek_dir, self.raw_path / f"{self.scenario}_netflows.zip", self._attack_log}
        for folder in (self.raw_path, self.interim_path):
            for path in folder.iterdir() if folder.is_dir() else ():
                if path in keep:
                    continue
                if path.is_symlink() or path.is_file():
                    path.unlink()
                else:
                    shutil.rmtree(path)
                logger.info(f"[ait/{self.scenario}] Removed {path}")

    # ------------------------------------------------------------------
    # Context of the flows for the logic programs
    # ------------------------------------------------------------------

    def _sign_attributes(self) -> dict[str, np.ndarray]:
        """
        Of the flow itself:
            large_upload    the source sent more than LARGE_UPLOAD bytes
            long_query      ... more than LONG_QUERY, for DNS (signs v1)
            leak_query      ... more than LEAK_QUERY, for DNS (signs v2)
            no_size         Zeek has no count of the bytes that the source sent
            big_answer      the destination sent more than BIG_ANSWER bytes
            vpn_port        the flow goes to the port of the VPN
            scan            in the last 60 s the source opened more than SCAN_CONNECTIONS connections, or reached
                            more than SCAN_TARGETS machines

        From the attack flows in the history. The victim is the machine that received an exploit, the attacker
        the machine that opened a VPN connection of the recon:
            leak_pair       there was a leak between the same two addresses
            exploit_pair    there was an exploit between the same two addresses
            from_victim     the source is the victim
            to_victim       the destination is the victim
            to_attacker     the destination is the attacker
        """
        meta, known = self.flow_meta, self._known_at()
        sent, answered = self._flow_bytes("orig_bytes"), self._flow_bytes("resp_bytes")
        start, source, target = meta["start_time"].to_numpy(float), meta["src_ip"].to_numpy(), meta["dst_ip"].to_numpy()
        pairs = (meta["src_ip"] + ">" + meta["dst_ip"]).to_numpy()
        vpn_port = meta["dport"].to_numpy() == self.VPN_PORT
        leaks, exploits = self.flow_phases == 1, self.flow_phases == 3
        connects = (self.flow_phases == 2) & vpn_port & (meta["proto"].astype(str) == "udp").to_numpy()
        return {
            "large_upload": sent > self.LARGE_UPLOAD,
            "long_query": sent > self.LONG_QUERY,
            "leak_query": sent > self.LEAK_QUERY,
            "no_size": sent == 0,
            "big_answer": answered > self.BIG_ANSWER,
            "vpn_port": vpn_port,
            "scan": ((meta["connections_per_src_60s"] > self.SCAN_CONNECTIONS)
                     | (meta["unique_targets_60s"] > self.SCAN_TARGETS)).to_numpy(),
            "leak_pair": appeared_before(pairs, start, pairs[leaks], known[leaks]),
            "exploit_pair": appeared_before(pairs, start, pairs[exploits], known[exploits]),
            "from_victim": appeared_before(source, start, target[exploits], known[exploits]),
            "to_victim": appeared_before(target, start, target[exploits], known[exploits]),
            "to_attacker": appeared_before(target, start, source[connects], known[connects]),
        }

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
