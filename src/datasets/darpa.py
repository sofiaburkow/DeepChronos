"""
DARPA 2000 LLDOS 1.0 dataset implementation.

Scenarios:
- s1_inside: inside network traffic
- s1_dmz: DMZ network traffic

Raw data: the full tcpdump plus one tcpdump per attack phase. The repository ships them
as data/raw/darpa2000/<scenario>.tar.gz (the inputs of the original pipeline); otherwise
they are downloaded from the MIT Lincoln Laboratory archive.
"""

import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.datasets.base import AttackDataset, logger
from src.datasets.preprocess.label_flows import label_darpa_flows
from src.datasets.preprocess.pcap_to_zeek import process_darpa
from src.datasets.preprocess.zeek_conn_to_csv import zeek_to_csv_darpa
from src.utils.locks import replace_atomically
from src.utils.variables import PATH_REPO


BUNDLED_RAW_DIR = PATH_REPO / "data" / "raw" / "darpa2000"


class DARPADataset(AttackDataset):
    """DARPA 2000 LLDOS 1.0: 5 attack phases."""

    dataset_name = "darpa"
    data_folder = "darpa"
    num_attack_phases = 5
    PORT_ATTRIBUTES = {"sadmind_port": (111, 111), "telnet_port": (23, 23),
                       "privileged_port": (0, 1023), "non_privileged_port": (1024, 65535)}

    # https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0.html
    download_urls = {
        "s1_inside": "https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0/data_and_labeling/LLS_DDOS_1.0.tar.gz",
        "s1_dmz": "https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0/data_and_labeling/LLS_DDOS_1.0.tar.gz",
    }

    VALID_SCENARIOS = ["s1_inside", "s1_dmz"]

    def __init__(self, *args, **kwargs):
        scenario = kwargs.get("scenario", args[0] if args else None)
        if scenario not in self.VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario: {scenario}. Must be one of {self.VALID_SCENARIOS}")
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Raw data
    # ------------------------------------------------------------------

    @property
    def _sensor(self) -> str:
        return self.scenario.split("_")[-1]  # inside / dmz

    @property
    def _full_dump(self) -> Path:
        return self.raw_path / f"LLS_DDOS_1.0-{self._sensor}.dump"

    def _phase_dumps(self) -> list[Path]:
        return [self.raw_path / f"phase-{i}-tcpdump-out-dump" for i in range(1, self.num_attack_phases + 1)]

    def _validate_raw_data(self) -> bool:
        return self._full_dump.exists() and all(p.exists() for p in self._phase_dumps())

    def _download_dataset(self):
        self.raw_path.mkdir(parents=True, exist_ok=True)
        bundled = BUNDLED_RAW_DIR / f"{self.scenario}.tar.gz"
        if bundled.exists():
            logger.info(f"[darpa] Extracting bundled raw data {bundled}")
            # Into a temporary folder, then each dump moved in whole: a dump is never partial
            with tempfile.TemporaryDirectory(dir=self.raw_path) as tmp:
                subprocess.run(["tar", "-xzf", str(bundled), "-C", tmp, "--strip-components=1"], check=True)
                for file in Path(tmp).iterdir():
                    replace_atomically(self.raw_path / file.name, lambda dst, src=file: os.replace(src, dst))
            return

        archive = self.raw_path / "LLS_DDOS_1.0.tar.gz"
        if not archive.exists():
            url = self.download_urls[self.scenario]
            logger.info(f"[darpa] Downloading {url}")
            replace_atomically(
                archive, lambda tmp: subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-o", str(tmp), url], check=True)
            )
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(self.raw_path)], check=True)
        source = self.raw_path / "data_and_labeling" / f"tcpdump_{self._sensor}"
        for file in list(source.glob("phase-*-tcpdump-out-dump")) + [source / self._full_dump.name]:
            replace_atomically(self.raw_path / file.name, lambda dst, src=file: shutil.move(str(src), str(dst)))
        shutil.rmtree(self.raw_path / "data_and_labeling", ignore_errors=True)

    # ------------------------------------------------------------------
    # Preprocessing: pcaps -> labeled flows (src/flow_processing of the original pipeline)
    # ------------------------------------------------------------------

    def _run_preprocessing(self):
        expected_logs = [self.zeek_dir / "all_conn.log"] + [
            self.zeek_dir / f"phase{i}_conn.log" for i in range(1, self.num_attack_phases + 1)
        ]
        if not all(p.exists() for p in expected_logs):
            logger.info(f"[darpa] Running Zeek on {self.raw_path}")
            process_darpa(self.raw_path, self.zeek_dir)
        zeek_to_csv_darpa(zeek_dir=self.zeek_dir, flows_dir=self.flows_dir, overwrite=True)
        label_darpa_flows(flows_dir=self.flows_dir, out_dir=self.data_scenario_path, overwrite=True)

    # ------------------------------------------------------------------
    # Context of the flows for the logic programs
    # ------------------------------------------------------------------

    def _phase_flags(self) -> np.ndarray:
        """
        As the original pipeline (FlowDPLDataset in flow_datasets.py): the phases of the earlier
        flows from the source or the destination, without the flow's own phase (phases 1-4). Once
        a phase 4 flow has occurred the network counts as compromised: every phase is seen, for
        every later flow that is not phase 4.
        """
        source, destination = self.logic_features["src_ip"], self.logic_features["dst_ip"]
        last = self.num_attack_phases
        seen = defaultdict(set)  # ip -> phases of its earlier attack flows
        compromised = False
        flags = np.zeros((len(self), last + 1), dtype=bool)  # by phase number
        for i in self._time_order():
            phase = int(self.labels[i])
            if compromised and phase != last - 1:
                flags[i, 1:last] = True
            else:
                flags[i, list(seen[source[i]] | seen[destination[i]])] = True
                if phase != last:
                    flags[i, phase] = False
            if phase != 0:
                if flags[i, 1:last].tolist() != [p < phase for p in range(1, last)]:
                    raise ValueError(f"Window {i} of phase {phase}: seen phases {flags[i, 1:last]} do not precede it")
                seen[source[i]].add(phase)
                compromised = compromised or phase == last - 1
        return flags[:, 1:last]
