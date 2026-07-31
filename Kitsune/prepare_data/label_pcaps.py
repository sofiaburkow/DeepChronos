import hashlib
import pandas as pd
import argparse
from pathlib import Path
import re
import os

from src.flow_processing.FlowMatcher import FlowMatcher


def clean_tstat_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert:
        '#15#c_ip    -> c_ip'
        '#c_ip       -> c_ip'
        'first:29'   -> 'first'
    """

    new_cols = {}

    for col in df.columns:
        # remove "#number#" at beginning
        col_clean = re.sub(r"^(?:#\d+#|#)?|:\d+$", "", col)

        # remove ":number" at end
        col_clean = re.sub(r":\d+$", "", col_clean)

        new_cols[col] = col_clean

    df = df.rename(columns=new_cols)

    # print(f"[+] Cleaned columns: {list(df.columns)}")

    return df


def rename_tstat_columns(df):

    df_renamed = df.rename(columns={
        "c_ip": "src_ip",
        "s_ip": "dst_ip",
        "c_port": "sport",
        "s_port": "dport",
    })

    return df_renamed


def normalize_tstat_times(df):
    """
    Create unified start_time and end_time columns (seconds).
    Works for both TCP and UDP exports.
    """

    # ---------- TCP ----------
    if "first" in df.columns:
        df["start_time"] = pd.to_numeric(df["first"], errors="coerce") / 1000
        df["end_time"]   = pd.to_numeric(df["last"], errors="coerce") / 1000
        return df

    # ---------- UDP ----------
    if "c_first_abs" in df.columns:
        c_start = pd.to_numeric(df["c_first_abs"], errors="coerce")
        s_start = pd.to_numeric(df.get("s_first_abs"), errors="coerce")

        # safest start estimate
        df["start_time"] = pd.concat([c_start, s_start], axis=1).min(axis=1) / 1000

        c_dur = pd.to_numeric(df.get("c_durat"), errors="coerce").fillna(0)
        s_dur = pd.to_numeric(df.get("s_durat"), errors="coerce").fillna(0)

        duration = pd.concat([c_dur, s_dur], axis=1).max(axis=1)

        df["end_time"] = df["start_time"] + duration

        return df

    raise ValueError("Unknown Tstat schema — no timestamp columns found")


def compute_hash(df: pd.DataFrame, columns: list) -> pd.Series:
    return (
        df[columns]
        .astype(str)
        .agg("|".join, axis=1)
        .apply(lambda x: hashlib.md5(x.encode()).hexdigest())
    )


def prepare_netflows(
        netflows_dir: Path,
        out_path: Path
    ):

    if os.path.exists(out_path):
        print(f"[!] Output file {out_path} already exists. Skipping netflow preparation.")
        return pd.read_csv(out_path)
    
    print(f"[+] Preparing netflows from {netflows_dir}...")

    base_cols = ["src_ip", "dst_ip", "sport", "dport"]

    netflow_files = [
        "tcp_complete.csv",
        "tcp_nocomplete.csv",
        "udp_complete.csv",
    ]

    print("[+] Loading netflow files...")
    dfs = []
    for f in netflow_files:
        path = netflows_dir / f
        print("   ", path.name)

        df = pd.read_csv(path)
        df = clean_tstat_columns(df)
        df = rename_tstat_columns(df)
        df = normalize_tstat_times(df)
         
        df["start_time_match"] = df["start_time"].round(0)
        df["end_time_match"] = df["end_time"].round(0)

        dfs.append(df[[
            "src_ip", 
            "dst_ip", 
            "sport", 
            "dport", 
            "start_time_match", 
            "end_time_match",
            "label"
        ]])

    df_all = pd.concat(dfs, ignore_index=True)

    # The hashes do not include time stamps
    df_all["flow_hash"] = compute_hash(df_all, base_cols)

    df_all = df_all[
        base_cols +
        ["start_time_match", "end_time_match", "flow_hash", "label"]
    ]  

    df_all.to_csv(out_path, index=False) 

    print(f"[+] Netflows saved to: {out_path}")

    return df_all


def trim_csv_to_simulation_period(
        csv_path: Path,
        out_path: Path,
        sim_start: float,
        sim_end: float,
    ):

    if os.path.exists(out_path):
        print(f"[!] Output file {out_path} already exists. Skipping trimming.")
        return
    
    print(f"[+] Trimming CSV {csv_path} to simulation period: {sim_start} - {sim_end}")

    df = pd.read_csv(csv_path)

    df["time_dt"] = pd.to_datetime(df["frame.time_epoch"], unit="s")

    df_sim = df[(df["time_dt"] >= sim_start) & (df["time_dt"] <= sim_end)]

    df_sim.to_csv(out_path, index=False)

    print(f"[+] Original CSV: {csv_path} ({len(df)} rows)")
    print(f"[+] Trimmed CSV saved to: {out_path}")
    print(f"[+] Total flows in simulation period: {len(df_sim)}")

    print("Done trimming CSV to simulation period.")


def label_pcaps(
        tshark_path: Path, 
        netflows_path: Path,
        out_path: Path,
    ):

    if os.path.exists(out_path):
        print(f"[!] Output file {out_path} already exists. Skipping labeling.")
        return

    print(f"[+] Labeling packets in {tshark_path} using netflows from {netflows_path}")

    matcher = FlowMatcher(netflows_path)

    packets = pd.read_csv(tshark_path, sep=",", usecols=["frame.time_epoch"])

    matched = 0
    unknown = 0

    first_chunk = True

    for packets in pd.read_csv(
        tshark_path,
        chunksize=100000,
    ):

        labels = []
        hashes = []
        phases = []

        for _, pkt in packets.iterrows():

            try:

                if pd.notna(pkt["tcp.srcport"]):

                    sport = int(pkt["tcp.srcport"])
                    dport = int(pkt["tcp.dstport"])

                elif pd.notna(pkt["udp.srcport"]):

                    sport = int(pkt["udp.srcport"])
                    dport = int(pkt["udp.dstport"])

                else: # e.g., ICMP, ARP, etc. — no ports to match
                    labels.append("benign")
                    phases.append(0)
                    hashes.append(None)
                    unknown += 1
                    continue

                match = matcher.match_packet(
                    pkt["ip.src"],
                    pkt["ip.dst"],
                    sport,
                    dport,
                    float(pkt["frame.time_epoch"]),
                )

                if match is None:
                    labels.append("benign")
                    phases.append(0)
                    hashes.append(None)
                    unknown += 1

                else:
                    label = match["label"]
                    labels.append(label)
                    phase = matcher.from_label_to_attack_phase(label)
                    phases.append(phase)
                    hashes.append(match["flow_hash"])
                    matched += 1

            except Exception:
                labels.append("benign")
                phases.append(0)
                hashes.append(None)
                unknown += 1
        
        results = packets.copy()

        results["label"] = labels
        results["phase"] = phases
        results["flow_hash"] = hashes

        results.to_csv(
            out_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
        )

        first_chunk = False

        print(
            f"Processed {matched + unknown:,} packets",
            end="\r",
        )

    print()
    print(f"Matched : {matched:,}")
    print(f"Unknown/Benign : {unknown:,}")
    print(f"Rate    : {matched/(matched+unknown):.2%}")


def add_attack_phase_column(df: pd.DataFrame, netflows_path: Path) -> pd.DataFrame:

    matcher = FlowMatcher(netflows_path)

    df["phase"] = df["label"].apply(lambda label: matcher.from_label_to_attack_phase(label))

    return df


def analyze_labels(
        labeled_path: Path, 
        netflows_bool: bool = False
    ):
    # Analyze the labeled packets CSV and print statistics
    df = pd.read_csv(labeled_path)

    if netflows_bool:
        # Add attack phase column for netflows
        df = add_attack_phase_column(df, labeled_path)

    # Print total packets
    total = len(df)
    print(f"Total packets: {total:,}")

    # Print label counts
    label_counts = df["label"].value_counts()
    print("Label counts:")
    for label, count in label_counts.items():
        print(f"  {label}: {count:,}")

    # Print phase counts
    phase = df["phase"].value_counts()
    print("Attack phase counts:")
    for phase, count in phase.items():
        print(f"  Phase {phase}: {count:,}")

    # Sanity check times
    if not netflows_bool:
        min_time = df["frame.time_epoch"].min()
        max_time = df["frame.time_epoch"].max()

        min_time_dt = pd.to_datetime(min_time, unit="s")
        max_time_dt = pd.to_datetime(max_time, unit="s")

        print(f"Time range: {min_time_dt} to {max_time_dt}")
    


if __name__ == "__main__":
    # uv run python -m Kitsune.label_pcaps 

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="aitv2")
    parser.add_argument("--scenario", type=str, default="santos")
    args = parser.parse_args()

    netflows_dir = Path(f"data/raw/{args.dataset}/{args.scenario}_netflows")
    out_dir = Path(f"data/kitsune/{args.dataset}/{args.scenario}/kitsune_features")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.scenario == "santos":
        # sim_start = pd.Timestamp("2022-01-14 00:00")
        # sim_end   = pd.Timestamp("2022-01-18 00:00")

        # sim_start = pd.Timestamp("2022-01-17 11:15")
        # sim_start = pd.Timestamp("2022-01-17 06:00")
        sim_start = pd.Timestamp("2022-01-17 11:00")
        sim_end = pd.Timestamp("2022-01-17 12:00")

    tshark_sim_file_name = "tshark_sim.csv"
    tshark_sim_labeled_file_name = "tshark_labeled_sim.csv"

    # tshark_sim_file_name = "tshark_sim_alt.csv"
    # tshark_sim_labeled_file_name = "tshark_labeled_sim_alt.csv"

    prepare_netflows(
        netflows_dir=netflows_dir,
        out_path=out_dir/"all_netflows.csv"
    )

    trim_csv_to_simulation_period(
        csv_path=out_dir / "tshark.csv",
        out_path=out_dir / tshark_sim_file_name,
        sim_start=sim_start,
        sim_end=sim_end
    )

    label_pcaps(
        tshark_path=out_dir / tshark_sim_file_name,
        netflows_path=out_dir / "all_netflows.csv",
        out_path=out_dir / tshark_sim_labeled_file_name,
    )

    # print("\n[+] Analyzing netflows...")
    # analyze_labels(labeled_path=out_dir / "all_netflows.csv", netflows_bool=True)

    print("\n[+] Analyzing labeled packets...")
    analyze_labels(labeled_path=out_dir / tshark_sim_labeled_file_name)