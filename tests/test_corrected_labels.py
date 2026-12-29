"""The corrected labels of the AIT flows (src/datasets/preprocess/corrected_labels.py) on a small attack."""

import gzip

import pandas as pd
import pytest

from src.datasets import AITDataset, DARPADataset
from src.datasets.preprocess.corrected_labels import correct_labels, read_attack_steps, read_dns_queries
from src.run.train_and_test import run_name
from src.utils.settings import get_arguments


START = pd.Timestamp("2022-01-17 11:15:00+00:00").timestamp()
ATTACKER, TUNNEL, VPN = "10.229.2.216", "10.9.0.6", "172.21.128.119"        # santos
COMPANY, INTRANET, SHARE, MAIL = "10.229.0.4", "192.168.104.155", "192.168.104.218", "172.21.129.224"
RESOLVER, COMPANY_DNS, GITHUB = "10.229.255.254", "192.168.104.1", "140.82.121.4"

LOG = """2022-01-17 09:48:02.176238+00:00 dnsteal_stop
2022-01-17 11:15:00+00:00 vpn_connect
2022-01-17 11:16:00+00:00 service_scan

2022-01-17 11:17:00+00:00 upload_rce_shell
2022-01-17 11:18:00+00:00 check_whoami
2022-01-17 11:19:00+00:00 decide_crack_method
2022-01-17 11:19:00.100000+00:00 crack_wphash
2022-01-17 11:25:00+00:00 open_reverse_shell
2022-01-17 11:26:00+00:00 vpn_disconnect
"""

# seconds after START, sensor, source, port, destination, port, protocol, original label
# -> corrected label, phase, evidence
FLOWS = [
    # The leak crosses the file server and the firewall before it reaches the attacker, for days
    (-9000.0, "internal_share", SHARE, 5000, COMPANY_DNS, 53, "udp", "benign DNS", "data exfiltration", 1, "leak_query"),
    (-9000.0, "inet-firewall", COMPANY, 5001, RESOLVER, 53, "udp", "benign", "data exfiltration", 1, "leak_query"),
    (-9000.0, "attacker_0", RESOLVER, 5002, ATTACKER, 53, "udp", "data exfiltration", "data exfiltration", 1, "leak_query"),
    (-8000.0, "internal_share", SHARE, 5003, COMPANY_DNS, 53, "udp", "benign DNS", "benign DNS", 0, "-"),
    # The attacker's connection to the VPN, and the replies of the operating system at the end
    (0.5, "vpn", ATTACKER, 40000, VPN, 1194, "udp", "OpenVPN", "vpn_connect", 2, "attacker_address"),
    (661.0, "vpn", ATTACKER, 3, VPN, 3, "icmp", "benign", "benign", 0, "-"),
    # A scan: through the tunnel, its copy behind the VPN server, and directly at the company
    (70.0, "attacker_0", TUNNEL, 41000, INTRANET, 22, "tcp", "benign", "service_scan", 2, "attacker_tunnel"),
    (70.004, "intranet_server", VPN, 41000, INTRANET, 22, "tcp", "SSH", "service_scan", 2, "behind_vpn"),
    (71.0, "inet-firewall", ATTACKER, 41001, COMPANY, 80, "tcp", "service_scan", "service_scan", 2, "attacker_address"),
    # An employee at home in the same minute: another port, another target, or the same but much later
    (70.0, "intranet_server", VPN, 41999, INTRANET, 22, "tcp", "service_scan", "benign", 0, "-"),
    (70.0, "webserver", VPN, 41000, MAIL, 443, "tcp", "service_scan", "benign", 0, "-"),
    (75.0, "intranet_server", VPN, 41000, INTRANET, 22, "tcp", "HTTPS", "HTTPS", 0, "-"),
    # The attacker's machine for itself: DNS, clock, updates; the tool's website through the tunnel
    (72.0, "attacker_0", ATTACKER, 42000, RESOLVER, 53, "udp", "benign DNS - attacker requesting updates",
     "benign DNS - attacker requesting updates", 0, "-"),
    (72.0, "attacker_0", ATTACKER, 42001, "91.189.94.4", 123, "udp", "NTP", "NTP", 0, "-"),
    (72.0, "attacker_0", TUNNEL, 42002, "104.21.63.114", 443, "tcp", "benign", "benign", 0, "-"),
    # A command, whose original label is no attack phase. Its copy starts before the next step, but
    # is recorded after it: it is the same step
    (239.999, "attacker_0", TUNNEL, 43000, INTRANET, 443, "tcp", "benign", "check_whoami", 3, "attacker_tunnel"),
    (240.001, "intranet_server", VPN, 43000, INTRANET, 443, "tcp", "online_cracking", "check_whoami", 3, "behind_vpn"),
    (230.0, "intranet_server", VPN, 43001, INTRANET, 443, "tcp", "check_whoami", "benign", 0, "-"),
    # Cracking: the hacked server gets the tool and the passwords. Someone else also reads GitHub
    (241.0, "intranet_server", INTRANET, 44000, COMPANY_DNS, 53, "udp", "benign DNS", "crack_wphash", 4, "tool_download"),
    (241.1, "intranet_server", INTRANET, 44001, GITHUB, 443, "tcp", "browsing/update", "crack_wphash", 4, "tool_download"),
    (241.1, "inet-firewall", COMPANY, 44001, GITHUB, 443, "tcp", "browsing/update", "crack_wphash", 4, "tool_download"),
    (241.1, "inet-firewall", COMPANY, 44999, GITHUB, 443, "tcp", "browsing/update", "browsing/update", 0, "-"),
    (242.0, "intranet_server", INTRANET, 44002, ATTACKER, 80, "tcp", "online_cracking", "crack_wphash", 4, "attacker_address"),
    (400.0, "webserver", VPN, 45000, MAIL, 443, "tcp", "online_cracking", "benign", 0, "-"),
    # The reverse shell
    (601.0, "inet-firewall", COMPANY, 46000, ATTACKER, 16486, "tcp", "update/command on unassigned port",
     "open_reverse_shell", 4, "attacker_address"),
]
QUERIES = [(0, "3x6-.UEsDBBQA-.payroll_2016.xlsx.evil.biz"), (1, "3x6-.UEsDBBQA-.payroll_2016.xlsx.evil.biz"),
           (2, "3x7-.UEsDBBQA-.payroll_2016.xlsx.evil.biz"), (18, "github.com")]


@pytest.fixture
def attack(tmp_path):
    columns = ["start_time", "sensor_host", "src_ip", "sport", "dst_ip", "dport", "proto", "label"]
    flows = pd.DataFrame([f[:8] for f in FLOWS], columns=columns)
    flows["start_time"] += START
    flows["flow_id"] = [f"f{i}" for i in range(len(flows))]
    queries = pd.DataFrame([(flows["sensor_host"][i], f"f{i}", query, f"alias.github.com,{GITHUB}" if i == 18 else "-")
                            for i, query in QUERIES], columns=["sensor_host", "flow_id", "query", "answers"])
    (tmp_path / "attacks.log").write_text(LOG)
    return flows, read_attack_steps(tmp_path / "attacks.log"), queries


def test_every_kind_of_flow(attack):
    flows, *_ = attack
    before = flows.copy()
    corrected = correct_labels(*attack)
    expected = pd.DataFrame([f[8:] for f in FLOWS], columns=corrected.columns)
    wrong = (corrected != expected).any(axis=1)
    assert not wrong.any(), pd.concat([flows, corrected], axis=1)[wrong].to_string()
    pd.testing.assert_frame_equal(flows, before)        # the original labels are not touched


def test_the_order_of_the_flows_does_not_matter(attack):
    flows, steps, queries = attack
    shuffled = flows.sample(frac=1, random_state=0)
    corrected = correct_labels(shuffled, steps, queries).set_axis(shuffled.index).sort_index()
    pd.testing.assert_frame_equal(corrected, correct_labels(flows, steps, queries))


def test_attack_steps(attack, tmp_path):
    _, steps, _ = attack
    assert steps["step"].tolist()[0] == "vpn_connect"       # the leak has its own rule
    assert dict(zip(steps["step"], steps["phase"])) == {
        "vpn_connect": 2, "service_scan": 2, "upload_rce_shell": 3, "check_whoami": 3, "decide_crack_method": 4,
        "crack_wphash": 4, "open_reverse_shell": 4, "vpn_disconnect": 4}
    # A second connection to the VPN (wheeler) does not go back to reconnaissance
    (tmp_path / "again.log").write_text(LOG + "2022-01-17 21:00:00+00:00 vpn_connect\n")
    assert read_attack_steps(tmp_path / "again.log")["phase"].tolist()[-1] == 4
    (tmp_path / "short.log").write_text("2022-01-17 11:15:00+00:00 vpn_connect\n")
    with pytest.raises(ValueError, match="not the steps"):
        read_attack_steps(tmp_path / "short.log")


def test_dns_queries_have_the_flow_ids_of_the_csv(tmp_path):
    """flow_id is the number of the row in conn.log, without the lines of the header."""
    (tmp_path / "conn.log").write_text("#separator \\x09\n#fields\tts\tuid\n1.0\tCa\n2.0\tCb\n3.0\tCc\n#close\n")
    with gzip.open(tmp_path / "dns.log.gz", "wt") as f:
        f.write("#fields\tts\tuid\tquery\tanswers\n3.0\tCc\t3x6-.abc.evil.biz\t-\n2.0\tCb\texample.com\t1.2.3.4\n"
                "1.0\tCa\tgithub.com\t140.82.121.4\n4.0\tCz\t3x6-.no.flow\t-\n")
    queries = read_dns_queries(tmp_path / "conn.log", tmp_path / "dns.log.gz")
    assert dict(zip(queries["flow_id"], queries["query"])) == {"f2": "3x6-.abc.evil.biz", "f0": "github.com"}


def test_runs_on_different_labels_have_different_names():
    assert run_name("lstm_multiclass", 100, 123) == "lstm_multiclass_base_w100_seed123"     # as the finished runs
    assert run_name("lstm_multiclass", 100, 123, label_set="corrected") == "lstm_multiclass_base_w100_seed123_corrected"
    assert run_name("m", 10, 1, rules="python", label_set="corrected") == "m_base_w10_seed1_pyrules_corrected"
    assert get_arguments([]).label_set == "original"
    with pytest.raises(SystemExit):
        get_arguments(["--dataset", "darpa", "--data_label_set", "corrected"])


def test_unknown_label_sets_are_refused(tmp_path):
    for dataset, scenario, label_set in ((AITDataset, "santos", "new"), (DARPADataset, "s1_inside", "corrected")):
        with pytest.raises(ValueError, match="label_set"):
            dataset(scenario=scenario, label_set=label_set, data_dir=tmp_path)
    assert not list(tmp_path.iterdir())     # refused before it builds anything
