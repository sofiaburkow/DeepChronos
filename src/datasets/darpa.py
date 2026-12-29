"""
DARPA 2000 LLDOS 1.0 dataset implementation.

Scenarios:
- s1_inside: inside network traffic
- s1_dmz: DMZ network traffic

Raw data: the full tcpdump plus one tcpdump per attack phase, downloaded from the MIT Lincoln
Laboratory archive. They are the same files as the inputs of the original pipeline.
"""

import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.datasets.base import AttackDataset, logger
from src.datasets.history import appeared_before
from src.datasets.preprocess.label_flows import label_darpa_flows
from src.datasets.preprocess.pcap_to_zeek import process_darpa
from src.datasets.preprocess.zeek_conn_to_csv import zeek_to_csv_darpa
from src.utils.locks import replace_atomically


class DARPADataset(AttackDataset):
    """DARPA 2000 LLDOS 1.0: 5 attack phases."""

    dataset_name = "darpa"
    data_folder = "darpa"
    num_attack_phases = 5
    PORT_ATTRIBUTES = {"sadmind_port": (111, 111), "telnet_port": (23, 23),
                       "privileged_port": (0, 1023), "non_privileged_port": (1024, 65535)}

    # For the signs of the attack (_sign_attributes), chosen on s1_inside and s1_dmz, two recordings of one attack.
    # There the telnet logins that only test the break-in send 42 bytes, those of the install at least 217
    LONG_SESSION = 100          # bytes
    FLOOD = 500                 # connections in 60 s
    RSH_PORTS = (512, 514)

    COMPROMISED_AFTER = 4       # phase 5 comes from forged addresses, which have no history of their own

    # https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0.html
    download_urls = {
        "s1_inside": "https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0/data_and_labeling/LLS_DDOS_1.0.tar.gz",
        "s1_dmz": "https://archive.ll.mit.edu/ideval/data/2000/LLS_DDOS_1.0/data_and_labeling/LLS_DDOS_1.0.tar.gz",
    }

    VALID_SCENARIOS = ["s1_inside", "s1_dmz"]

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
    def _sensor(self) -> str:
        """Which network sensor recorded the scenario: "inside" or "dmz"."""
        return self.scenario.split("_")[-1]  # inside / dmz

    @property
    def _full_dump(self) -> Path:
        """The capture with all the traffic, benign and malicious."""
        return self.raw_path / f"LLS_DDOS_1.0-{self._sensor}.dump"

    def _phase_dumps(self) -> list[Path]:
        """One capture per attack phase, with the traffic of that phase only."""
        return [self.raw_path / f"phase-{i}-tcpdump-out-dump" for i in range(1, self.num_attack_phases + 1)]

    def _validate_raw_data(self) -> bool:
        """Whether all captures are there."""
        return self._full_dump.exists() and all(p.exists() for p in self._phase_dumps())

    def _download_dataset(self):
        """Download the archive of the scenario and keep its captures."""
        self.raw_path.mkdir(parents=True, exist_ok=True)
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
        """
        From the captures to the flows with their attack phases: a flow of the full capture belongs
        to phase i if it is also in the capture of phase i.
        """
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

    def _sign_attributes(self) -> dict[str, np.ndarray]:
        """
        Of the flow itself:
            rsh_port        the destination port is one of the remote shell (RSH_PORTS)
            no_answer       the destination sent nothing
            long_session    the source sent more than LONG_SESSION bytes
            flood           more than FLOOD connections to the destination, or from the source, in the last 60 s

        From the attack flows in the history. The attacker is the outside machine of a sweep, a probe or a
        break-in (phases 1 to 3), the victim the inside machine of a break-in:
            from_attacker, to_attacker      the source, or the destination, is the attacker
            from_victim, to_victim          the source, or the destination, is the victim
        """
        meta, known, phases = self.flow_meta, self._known_at(), self.flow_phases
        start, source, target = meta["start_time"].to_numpy(float), meta["src_ip"].to_numpy(), meta["dst_ip"].to_numpy()
        port = meta["dport"].to_numpy()
        inbound = ((meta["local_orig"].astype(str) == "F") & (meta["local_resp"].astype(str) == "T")).to_numpy()
        attacks, breaks_in = inbound & (phases >= 1) & (phases <= 3), inbound & (phases == 3)
        return {
            "rsh_port": (port >= self.RSH_PORTS[0]) & (port <= self.RSH_PORTS[1]),
            "no_answer": self._flow_bytes("resp_bytes") == 0,
            "long_session": self._flow_bytes("orig_bytes") > self.LONG_SESSION,
            "flood": (meta[["connections_per_dst_60s", "connections_per_src_60s"]].max(axis=1) > self.FLOOD).to_numpy(),
            "from_attacker": appeared_before(source, start, source[attacks], known[attacks]),
            "to_attacker": appeared_before(target, start, source[attacks], known[attacks]),
            "from_victim": appeared_before(source, start, target[breaks_in], known[breaks_in]),
            "to_victim": appeared_before(target, start, target[breaks_in], known[breaks_in]),
        }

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
