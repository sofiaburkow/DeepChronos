import hashlib
import pandas as pd
import argparse
from pathlib import Path
import re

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

    return df_all


def label_pcaps(
        tshark_path: Path, 
        netflows_path: Path,
        out_path: Path
    ):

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

        for _, pkt in packets.iterrows():

            if matched + unknown == 0:
                print(pkt[[
                    "ip.src",
                    "ip.dst",
                    "tcp.srcport",
                    "tcp.dstport",
                    "udp.srcport",
                    "udp.dstport",
                    "frame.time_epoch"
                ]])

            try:

                if pd.notna(pkt["tcp.srcport"]):

                    sport = int(pkt["tcp.srcport"])
                    dport = int(pkt["tcp.dstport"])

                elif pd.notna(pkt["udp.srcport"]):

                    sport = int(pkt["udp.srcport"])
                    dport = int(pkt["udp.dstport"])

                else:
                    labels.append("benign")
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
                    hashes.append(None)
                    unknown += 1

                else:

                    labels.append(match["label"])
                    hashes.append(match["flow_hash"])
                    matched += 1

            except Exception:

                labels.append("benign")
                hashes.append(None)
                unknown += 1

        results = pd.DataFrame(
            {
                "frame.number": packets["frame.number"],
                "frame.time_epoch": packets["frame.time_epoch"],
                "label": labels,
                "flow_hash": hashes,
            }
        )   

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


if __name__ == "__main__":
    # uv run python -m Kitsune.label_pcaps 

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="aitv2")
    parser.add_argument("--scenario", type=str, default="santos")
    args = parser.parse_args()

    netflows_dir = Path(f"data/raw/{args.dataset}/{args.scenario}_netflows")
    out_dir = Path(f"data/kitsune/{args.dataset}/{args.scenario}/kitsune_features")
    out_dir.mkdir(parents=True, exist_ok=True)

    prepare_netflows(
        netflows_dir=netflows_dir,
        out_path=out_dir/"all_netflows.csv"
    )

    label_pcaps(
        tshark_path=out_dir / "tshark.csv",
        netflows_path=out_dir / "all_netflows.csv",
        out_path=out_dir / "tshark_labeled.csv"
    )