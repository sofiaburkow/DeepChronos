"""
Every AIT scenario built in data/ait: the flows against their sources (netflow labels, captures) and
the windows. Scenarios that are not built are skipped, nothing is downloaded.
"""

import json
import re
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.datasets.ait import AITDataset, label_phase
from src.datasets.features.features import FEATURE_GROUPS
from src.utils.variables import DEFAULT_DATASETS_FOLDER


WITHOUT_CRACKING = {"wheeler"}      # no netflow of this scenario has the label online_cracking


@pytest.fixture(scope="module", params=AITDataset.VALID_SCENARIOS)
def scenario(request):
    folder = DEFAULT_DATASETS_FOLDER / "ait" / request.param
    if not (folder / "processed/w100").exists():  # before the dataset is created, which would build it
        pytest.skip("scenario not built")
    return request.param


@pytest.fixture(scope="module")
def splits(scenario):
    return {s: AITDataset(scenario=scenario, split=s, window_size=100, data_mode="deeplog") for s in ("train", "test")}


@pytest.fixture(scope="module")
def flows(splits):
    return pd.read_csv(splits["train"].labeled_flows_path, low_memory=False)


@pytest.fixture(scope="module")
def netflows(splits, scenario):
    """Label, phase and start time of the published netflows, within the simulation period."""
    period = AITDataset.times[scenario]
    parts = []
    with zipfile.ZipFile(splits["train"].raw_path / f"{scenario}_netflows.zip") as archive:
        for name in AITDataset.netflow_files:
            columns = pd.read_csv(archive.open(name), nrows=0).columns
            start = next(c for c in columns if re.sub(r"^(#\d+#|#)|:\d+$", "", c) in ("first", "c_first_abs"))
            part = pd.read_csv(archive.open(name), usecols=[start, "label"]).rename(columns={start: "start"})
            parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["start"] = pd.to_datetime(df["start"].astype(float), unit="ms")
    df["phase"] = df["label"].map(label_phase)
    return df[df["start"].between(period["sim_start"], period["sim_end"])]


def test_flows_of_every_sensor_in_the_simulation_period(flows, scenario):
    assert set(flows["sensor_host"]) == set(AITDataset.sensor_hosts)
    period = AITDataset.times[scenario]
    assert flows["start_time"].is_monotonic_increasing
    assert pd.to_datetime(flows["start_time"].iloc[0], unit="s") >= period["sim_start"]
    assert pd.to_datetime(flows["end_time"].max(), unit="s") <= period["sim_end"]
    # No capture is missing: every sensor has flows on every day of the simulation. The capture of the
    # attacker's machine stops after the attacks, so there the days until the last attack count
    day = ((flows["start_time"] - period["sim_start"].timestamp()) // 86400).astype(int)
    expected = dict.fromkeys(AITDataset.sensor_hosts, (period["sim_end"] - period["sim_start"]).days)
    expected["attacker_0"] = day[flows["phase"] > 0].max() + 1
    assert flows.assign(day=day).groupby("sensor_host")["day"].nunique().to_dict() == expected


def test_captures_follow_each_other(splits, scenario):
    """Zeek read the rotating captures of a sensor in time order (their names end with their start)."""
    record = splits["train"]._captures_record
    if not record.exists():
        pytest.skip("logs made before captures.json")
    hosts = json.loads(record.read_text())["hosts"]
    assert set(hosts) == set(AITDataset.sensor_hosts)
    for host, files in hosts.items():
        starts = [int(m.group(1)) for m in (re.search(r"\.pcap\.(\d+)$", f) for f in files) if m]
        assert starts == sorted(starts), host


def test_no_connection_is_counted_twice(flows, scenario):
    """At one sensor, the flows of the same addresses, ports and protocol follow each other in time."""
    connection = ["sensor_host", "src_ip", "sport", "dst_ip", "dport", "proto"]
    df = flows.sort_values("start_time", kind="stable")
    latest_end = df.groupby(connection)["end_time"].cummax()
    previous_end = latest_end.groupby([df[c] for c in connection]).shift()
    overlapping = df["sensor_host"][df["start_time"] < previous_end].value_counts().to_dict()
    # santos and fox read the two overlapping recordings of the attacker as the paper did
    allowed = 1000 if scenario in AITDataset.PAPER_SCENARIOS else 5
    assert set(overlapping) <= {"attacker_0"} and overlapping.get("attacker_0", 0) <= allowed, overlapping


def test_attack_flows_match_the_netflow_labels(flows, netflows, scenario):
    """Zeek and tstat cut the traffic into flows on their own: nearly the same number per phase."""
    ours, published = flows["phase"].value_counts(), netflows["phase"].value_counts()
    phases = {1, 2, 3} if scenario in WITHOUT_CRACKING else {1, 2, 3, 4}
    assert set(ours.index) == set(published.index) == {0} | phases
    for phase in phases:
        assert ours[phase] == pytest.approx(published[phase], rel=0.02, abs=2), f"phase {phase}"


def test_phases_start_in_order(flows):
    first = flows[flows["phase"] > 0].groupby("phase")["start_time"].min()
    assert first.is_monotonic_increasing


def test_windows_and_features(splits, flows):
    train, test = splits["train"], splits["test"]
    assert np.isfinite(train.flow_features).all()
    assert train.flow_features.min() >= 0 and train.flow_features.max() <= 1 + 1e-6
    assert len(train.flow_features) == len(flows)
    ends = np.concatenate([train.flow_idx, test.flow_idx])
    assert np.array_equal(np.sort(ends), np.arange(99, len(flows)))     # every window once, in one split
    assert set(test.labels.tolist()) == set(flows["phase"])
    assert len(test) / len(ends) == pytest.approx(0.3, abs=0.001)
    numeric = [f for f in FEATURE_GROUPS.features("base") if f.endswith("_60s")]
    behavioral = pd.read_csv(train.behavioral_path, usecols=numeric)
    assert behavioral.notna().all().all() and (behavioral["connections_per_src_60s"] >= 1).all()



# ----------------------------------------------------------------------
# Corrected labels (rules and small cases: tests/test_corrected_labels.py)
# ----------------------------------------------------------------------

def test_corrected_labels_follow_the_attack(flows, scenario):
    attack = flows[flows["phase_corrected"] > 0]
    assert set(flows["phase_corrected"]) == {0, 1, 2, 3, 4}     # in every scenario, also without cracking
    assert ((flows["label_evidence"] == "-") == (flows["phase_corrected"] == 0)).all()
    assert attack.groupby("phase_corrected")["start_time"].min().is_monotonic_increasing
    period, started = AITDataset.times[scenario], pd.to_datetime(attack["start_time"], unit="s")
    after_leak = started[attack["phase_corrected"] > 1]
    minute = pd.Timedelta(minutes=1)
    assert after_leak.between(period["attack_start"] - minute, period["attack_end"] + minute).all()


def test_corrected_leak_at_every_sensor_that_it_crosses(flows):
    leak = flows[flows["phase_corrected"] == 1]
    assert flows.loc[flows["phase"] == 1, "phase_corrected"].eq(1).all()        # nothing of the original is lost
    counts = leak["sensor_host"].value_counts()
    assert set(counts.index) == {"internal_share", "inet-firewall", "attacker_0"}
    assert counts.max() / counts.min() < 1.01


def test_corrected_commands_are_seen_three_times(flows):
    """Each command to the hacked server: on the attacker's machine, at the VPN server and at the server."""
    commands = flows[flows["phase_corrected"] == 3].groupby("label_corrected")["sensor_host"].agg(sorted)
    assert len(commands) >= 5
    assert commands.map(lambda sensors: sensors == ["attacker_0", "intranet_server", "vpn"]).all(), commands.to_dict()


def test_label_sets_share_windows_and_split(splits, scenario):
    for window in (100, 10):
        for split in ("train", "test"):
            original = splits[split] if window == 100 else AITDataset(scenario=scenario, split=split, window_size=window)
            corrected = AITDataset(scenario=scenario, split=split, window_size=window, data_mode="deeplog",
                                   label_set="corrected")
            assert np.array_equal(original.t, corrected.t)
            assert np.array_equal(original.flow_features, corrected.flow_features)
            assert set(corrected.labels.tolist()) == {0, 1, 2, 3, 4}
            # The split is drawn on the original labels, and still gives every corrected class about its share
            of_split = np.bincount(corrected.labels, minlength=5) / np.bincount(corrected.flow_phases[window - 1:], minlength=5)
            assert of_split == pytest.approx(0.7 if split == "train" else 0.3, abs=0.2)
