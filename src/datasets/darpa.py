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
    # Symbolic representation (DeepProbLog / DeepLog), revisited in step 2
    # ------------------------------------------------------------------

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
        # TODO(step 2): revisit together with the DeepLog port.
        from deepproblog.query import Query
        from problog.logic import Constant, Term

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

