"""
Corrected labels of the AIT flows, next to the original ones.

The original label of a flow comes from the published netflows (Zenodo 6610489). Their notebook
(2_label_logs.ipynb) labels by time: every TCP flow in the time window of an attack step gets the
label of the step, unless a rule for normal traffic already caught it. It does not check who sent
the flow. So the original labels

    - call the attacker's flows benign: the stolen files on their way out of the file server and
      through the firewall, the final reverse shell, the DNS guesses, several commands; and the
      scans recorded on the attacker's machine, which the authors left out of the netflows, so
      that label_flows.py finds no label for them and writes benign;
    - call other people's flows attack: everybody on the VPN has the address of the VPN server, so
      the web traffic of the employees at home during an attack step got its label.

Here a flow is an attack if and only if the attacker sent it to the company, or caused it on a
machine of the company. Its evidence, in the column label_evidence, is one of

    leak_query        it carries a DNS query of DNSteal, the program that leaks the files;
    attacker_tunnel   on the attacker's machine, it goes through the attacker's VPN connection;
    attacker_address  its source or destination is the attacker's own address;
    behind_vpn        it is the copy of an attacker_tunnel flow at another sensor: same target, ports and
                      protocol, starting within MAX_DELAY seconds, from the address of the VPN server;
    tool_download     the hacked server downloads the cracking tool from GitHub, on the attacker's order.

The attacker's own log (attacks.log in the archive of the scenario) gives the attack step of the
flow, the last one that started before it, and so its phase (PHASE_STARTS). All the other flows are
benign (evidence "-"), also what the attacker's machine does for itself (clock, updates, DHCP) and
ICMP, which here only carries error messages of the operating systems.
"""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd


CORRECTED_COLUMNS = ("label_corrected", "phase_corrected", "label_evidence")

LEAK_LABEL, LEAK_PHASE = "data exfiltration", 1
# The attack steps that open the phases after the leak. The later steps stay in the phase, up to the
# next of these: phase 4 is the cracking of the password and its use (reverse shell, login as admin)
PHASE_STARTS = {"vpn_connect": 2, "upload_rce_shell": 3, "decide_crack_method": 4}

LEAK_PREFIXES = ("3x6-", "3x7-")            # first characters of every query of DNSteal
VPN_CLIENTS = "10.9.0."                     # addresses inside the VPN, in every scenario
PRIVATE = r"^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)"    # everything in the testbed
SYSTEM_UDP_PORTS = (53, 67, 123)            # DNS, DHCP and clock of the attacker's machine itself
TOOL_HOSTS = ("github.com", "codeload.github.com")
NO_EVIDENCE = "-"
MAX_DELAY = 2.0                             # seconds; 99.9% of the copies start within 0.03
AFTER_LAST_STEP = 60.0                      # seconds in which the last connections close

# Labels of normal traffic in the published netflows; "benign" is the default of label_flows.py
BENIGN_LABELS = {
    "benign", "benign DNS", "benign DNS - attacker requesting updates", "benign_share", "bootp",
    "broken flow - benign", "browsing/update", "DNS", "GoogleDNS", "HTTP", "HTTP(S) DMZ", "HTTP(S) intra",
    "HTTPS", "mail", "mDNS", "mDNSv6", "monitoring", "NetBIOS", "NTP", "OpenVPN", "proxy", "QUIC", "SSH",
    "STUN VoIP", "systemd-resolver (local)", "update/command on unassigned port",
}


# ----------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------

def read_attack_steps(path: Path) -> pd.DataFrame:
    """
    The steps after the leak in the attacker's log, in time order: start (epoch seconds), step, phase.
    Lines are like "2022-01-17 11:22:57.143740+00:00 upload_rce_shell".
    """
    rows = [line.split(maxsplit=2) for line in Path(path).read_text().splitlines() if line.strip()]
    steps = pd.DataFrame([(pd.Timestamp(f"{day} {time}").timestamp(), step.strip()) for day, time, step in rows],
                         columns=["start", "step"])
    steps = steps[~steps["step"].str.startswith("dnsteal")].sort_values("start", kind="stable").reset_index(drop=True)
    # wheeler connects to the VPN a second time, for the reverse shell: that does not go back to phase 2
    phases = steps["step"].map(PHASE_STARTS).ffill().cummax()
    if phases.isna().any() or set(phases) != set(PHASE_STARTS.values()):
        raise ValueError(f"{path}: not the steps of an attack, from vpn_connect on: {steps['step'].tolist()}")
    return steps.assign(phase=phases.astype(int))


def _zeek_rows(lines):
    """The rows of a Zeek log as dictionaries."""
    names = []
    for line in lines:
        if line.startswith("#"):
            names = line.rstrip("\n").split("\t")[1:] if line.startswith("#fields") else names
        elif line.strip():
            yield dict(zip(names, line.rstrip("\n").split("\t")))


def read_dns_queries(conn_log: Path, dns_log: Path) -> pd.DataFrame:
    """
    The DNS queries that the corrected labels need (leak and download of the tool) at one sensor:
    flow_id, query, answers. flow_id is the one of zeek_conn_to_csv.py, the row number in conn.log.
    """
    with gzip.open(dns_log, "rt", errors="replace") as f:
        rows = [(row["uid"], row["query"], row["answers"]) for row in _zeek_rows(f)
                if row["query"].startswith(LEAK_PREFIXES) or row["query"] in TOOL_HOSTS]
    wanted = {uid for uid, *_ in rows}
    flow_ids = {}
    with open(conn_log) as f:
        for i, row in enumerate(_zeek_rows(f)):
            if row["uid"] in wanted:
                flow_ids[row["uid"]] = f"f{i}"
    return pd.DataFrame([(flow_ids[uid], query, answers) for uid, query, answers in rows if uid in flow_ids],
                        columns=["flow_id", "query", "answers"])


# ----------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------

_TARGET = ["sport", "dst_ip", "dport", "proto"]


def _copied_from(flows: pd.DataFrame, originals: pd.DataFrame) -> pd.Series:
    """Row of originals with the same target, ports and protocol that starts closest, NaN beyond MAX_DELAY."""
    left = flows[_TARGET + ["start_time"]].rename_axis("row").reset_index().sort_values("start_time", kind="stable")
    right = originals[_TARGET + ["start_time"]].rename_axis("original").reset_index()
    right = right.sort_values("start_time", kind="stable")
    matched = pd.merge_asof(left, right, on="start_time", by=_TARGET, direction="nearest", tolerance=MAX_DELAY)
    return matched.set_index("row")["original"].reindex(flows.index)


def _single(values: pd.Series, what: str) -> str:
    """The value that all rows share; an error if there is more than one (what: its name in the error)."""
    if values.nunique() != 1:
        raise ValueError(f"Expected one {what}, found {values.value_counts().head().to_dict()}")
    return values.iloc[0]


def correct_labels(flows: pd.DataFrame, steps: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """
    Args:
        flows: the flows of all the sensors, with their original label.
        steps: output of read_attack_steps.
        queries: output of read_dns_queries of every sensor, with its sensor_host.

    Returns: the columns CORRECTED_COLUMNS, for the same rows.
    """
    flows = flows.reset_index(drop=True)
    source, target, sensor = flows["src_ip"], flows["dst_ip"], flows["sensor_host"]
    at_attacker = sensor == "attacker_0"
    under_attack = flows["start_time"].between(steps["start"].iloc[0], steps["start"].iloc[-1] + AFTER_LAST_STEP)
    evidence = pd.Series(NO_EVIDENCE, index=flows.index)
    step_time = flows["start_time"].copy()      # when the attacker acted: the time that gives the step

    def mark(rows, name):
        evidence[rows & (evidence == NO_EVIDENCE)] = name

    # The leak, at every sensor that it crosses
    keys = pd.MultiIndex.from_frame(flows[["sensor_host", "flow_id"]])
    leak = queries[queries["query"].str.startswith(LEAK_PREFIXES)]
    mark(keys.isin(pd.MultiIndex.from_frame(leak[["sensor_host", "flow_id"]])), "leak_query")
    attacker = _single(target[(evidence == "leak_query") & at_attacker], "address that receives the leak")

    # The attacker's machine: through the VPN, or directly from its own address
    private = {name: ips.str.match(PRIVATE) for name, ips in (("src", source), ("dst", target))}
    in_tunnel = source.str.startswith(VPN_CLIENTS) | target.str.startswith(VPN_CLIENTS)
    message = flows["proto"] == "icmp"
    mark(at_attacker & in_tunnel & private["src"] & private["dst"] & ~message, "attacker_tunnel")
    system = (flows["proto"] == "udp") & flows["dport"].isin(SYSTEM_UDP_PORTS)
    direct = ((source == attacker) & private["dst"]) | ((target == attacker) & private["src"])
    mark(under_attack & direct & (source != target) & ~system & ~message, "attacker_address")

    # The same flows at the other sensors, where they have the address of the VPN server. Its address
    # is the one that nearly all the copies have
    tunnel = flows[evidence == "attacker_tunnel"]
    copied = _copied_from(flows[~at_attacker], tunnel[tunnel["src_ip"].str.startswith(VPN_CLIENTS)])
    copied = copied.dropna()
    vpn_server = source[copied.index][~source[copied.index].str.startswith(VPN_CLIENTS)].mode()[0]
    copied = copied[(source[copied.index] == vpn_server) | source[copied.index].str.startswith(VPN_CLIENTS)]
    step_time[copied.index] = flows["start_time"].loc[copied.astype(int)].to_numpy()
    mark(flows.index.isin(copied.index), "behind_vpn")

    # The download of the cracking tool: the hacked server is the one that connects to the attacker
    at_intranet = sensor == "intranet_server"
    hacked = _single(source[(evidence == "attacker_address") & at_intranet & (target == attacker)], "hacked server")
    lookups = queries[queries["query"].isin(TOOL_HOSTS) & (queries["sensor_host"] == "intranet_server")]
    addresses = set(",".join(lookups["answers"]).split(",")) - {"-", ""}
    from_hacked = under_attack & at_intranet & (source == hacked)
    asked = keys.isin(pd.MultiIndex.from_frame(lookups[["sensor_host", "flow_id"]]))
    download = from_hacked & (asked | target.isin(addresses))
    mark(download, "tool_download")
    outside = flows[(sensor == "inet-firewall") & under_attack]
    copied = _copied_from(outside, flows[download & target.isin(addresses)]).dropna()
    mark(flows.index.isin(copied.index), "tool_download")

    # Step and phase of the attack flows. The others keep their label, unless it is an attack step
    label = flows["label"].where(flows["label"].isin(BENIGN_LABELS), "benign")
    phase = pd.Series(0, index=flows.index)
    attack = evidence != NO_EVIDENCE
    last = np.maximum(np.searchsorted(steps["start"], step_time[attack], side="right") - 1, 0)
    label[attack], phase[attack] = steps["step"].to_numpy()[last], steps["phase"].to_numpy()[last]
    leaked = evidence == "leak_query"
    label[leaked], phase[leaked] = LEAK_LABEL, LEAK_PHASE
    return pd.DataFrame(dict(zip(CORRECTED_COLUMNS, (label, phase.astype(int), evidence))))
