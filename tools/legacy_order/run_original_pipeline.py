"""
Run the original (main-branch) AIT pipeline and save the order of its final rows.

    label_flows.label_ait_flows -> notebooks/data_processing/ait.ipynb (trim, duplicates,
    phases) -> statistical_features -> windowing (sort, features, stratified split)

Meant to run on x86-64 with AVX2 and numpy 2.2.6 / pandas 2.3.3 / scikit-learn 1.7.2, the
setting in which the paper's data was built (see README.md for the Docker command). Needs only
these three packages and a checkout of the original code, the tag paper-original (--main-src).

Inputs (--work): flows/<host>_flows.csv with the host names of the main branch (inet_firewall,
attacker0), from Zeek conn.logs equal to those of Zeek 7.2 - 8.0, and netflows/ with the three
tstat CSVs of the scenario. Outputs, in --work: labeled/ (labeled/all_flows_labeled.csv after
the notebook steps), all_flows_behavioral.csv, final_rows.csv.gz (sensor_host, flow_id, label,
phase of every row of the windows, in order),
X_flows.npy (per-flow network input, base features) and t_{train,test}.npy (window starts).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--main-src", type=Path, required=True, help="checkout of the tag paper-original")
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--sim-start", default="2022-01-14 00:00")  # santos
parser.add_argument("--sim-end", default="2022-01-18 00:00")
parser.add_argument("--window", type=int, default=100)
args = parser.parse_args()

sys.path.insert(0, str(args.main_src))
from src.flow_processing.label_flows import label_ait_flows  # noqa: E402
from src.feature_engineering.statistical_features import behavioral_features  # noqa: E402
from src.feature_engineering.utils import sort_by_time, filter_features, process_features  # noqa: E402
from src.feature_engineering.features import BASE_FEATURES  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

# notebooks/data_processing/ait.ipynb
EXFIL = ["data exfiltration"]
RECON = ["dns_brute_force_start", "host_discover_local", "host_discover_dmz", "service_scan", "wpscan", "dirb_scan"]
EXPLOIT = [
    "upload_rce_shell", "check_user_id", "check_netstat_t", "read_resolv", "check_network_config",
    "check_ps_a", "check_release", "read_group", "read_passwd", "check_date", "list_web_dir",
    "check_wp_config", "dump_wp_users", "read_profile",
]
CRACKING = ["online_cracking"]


def label_phase(label):
    """The attack phase of a label, as in the original notebook (0: benign)."""
    if label in EXFIL:
        return 1
    if label in RECON:
        return 2
    elif label in EXPLOIT:
        return 3
    elif label in CRACKING:
        return 4
    else:
        return 0


W = args.work
t0 = time.time()
labeled = W / "labeled"
labeled.mkdir(exist_ok=True)
label_ait_flows(flows_dir=W / "flows", labels_dir=W / "netflows", out_dir=labeled, overwrite=True)

df = pd.read_csv(labeled / "all_flows_labeled_unprocessed.csv")
df["start_time_dt"] = pd.to_datetime(df["start_time"], unit="s")
df["end_time_dt"] = pd.to_datetime(df["end_time"], unit="s")
print("Total flows in combined dataset:", len(df))
df_sim = df[(df["start_time_dt"] >= pd.Timestamp(args.sim_start)) & (df["end_time_dt"] <= pd.Timestamp(args.sim_end))]
print("Total flows in simulation period:", len(df_sim))
df_sim = df_sim.drop_duplicates(subset=["flow_hash", "sensor_host"]).drop(columns=["flow_hash", "start_hash", "end_hash"])
print("Final dataset shape:", df_sim.shape)
df_sim.to_csv(labeled / "all_flows_labeled_sim.csv", index=False)
df = pd.read_csv(labeled / "all_flows_labeled_sim.csv")
df["phase"] = df["label"].apply(label_phase)
print("Phase distribution:", df["phase"].value_counts().sort_index().to_dict())
df.to_csv(labeled / "all_flows_labeled.csv", index=False)

behavioral_features(pd.read_csv(labeled / "all_flows_labeled.csv")).to_csv(W / "all_flows_behavioral.csv", index=False)

# windowing.process_data, without materialising the windows
df = sort_by_time(pd.read_csv(W / "all_flows_behavioral.csv"))
X, num, cat = filter_features(df, BASE_FEATURES)
X, _ = process_features(X=X, numeric_cols=num, categorical_cols=cat)
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
y = df["phase"].values
y_windows = [y[i + args.window - 1] for i in range(X.shape[0] - args.window + 1)]
train, test = train_test_split(np.arange(len(y_windows)), train_size=0.7, stratify=y_windows, shuffle=True, random_state=123)
np.save(W / "X_flows.npy", X)
np.save(W / "t_train.npy", np.sort(train))
np.save(W / "t_test.npy", np.sort(test))
df[["sensor_host", "flow_id", "label", "phase"]].to_csv(W / "final_rows.csv.gz", index=False)
print(f"{X.shape[0]} flows, {len(test)} test windows ({time.time() - t0:.0f} s)")
