"""Behavioral features: what the source and the destination of a flow did in the last 60 seconds."""

from pathlib import Path
import argparse
import pandas as pd
from collections import defaultdict, deque


WINDOW_SECONDS = 60


def compute_behavioral_features(df, window_seconds: int = WINDOW_SECONDS, sort_flows=None):
    """
    60 s behavioral features of every flow, computed in start_time order.

    Each feature counts the flows of the same source (or destination) processed so far within
    the last 60 s, so flows with equal start times depend on their order. sort_flows orders
    the flows (see src.datasets.preprocess.legacy_order); the default is a stable sort.
    """
    if sort_flows is None:
        df = df.sort_values("start_time", kind="stable").reset_index(drop=True)
    else:
        df = sort_flows(df)

    src_flow_queue = defaultdict(deque)
    dst_flow_queue = defaultdict(deque)

    connections_per_src_list = []
    unique_targets_list = []
    unique_dports_list = []
    syn_failure_ratio_list = []
    reject_ratio_list = []
    reset_ratio_list = []

    connections_per_dst_list = []
    unique_sources_list = []

    for _, row in df.iterrows():

        t = float(row["start_time"])
        src = row["src_ip"]
        dst = row["dst_ip"]
        dport = row["dport"]
        conn_state = str(row.get("conn_state", ""))

        # === Source-centric features ===
        src_flow_q = src_flow_queue[src]
        while src_flow_q and t - src_flow_q[0][0] > window_seconds:
            src_flow_q.popleft()
        # Add current flow
        src_flow_q.append((t, dst, dport, conn_state))

        # === Destination-centric features ===
        dst_flow_q = dst_flow_queue[dst]
        while dst_flow_q and t - dst_flow_q[0][0] > window_seconds:
            dst_flow_q.popleft()
        dst_flow_q.append((t, src))

        # -------- Source features --------
        connections_per_src = len(src_flow_q)
        unique_targets = len({d for _, d, _, _ in src_flow_q})
        unique_dports = len({dp for _, _, dp, _ in src_flow_q})

        syn_failure_ratio = (
            sum(1 for _, _, _, s in src_flow_q if s == "S0") / connections_per_src
            if connections_per_src > 0
            else 0.0
        )
        reject_ratio = (
            sum(1 for _, _, _, s in src_flow_q if s == "REJ") / connections_per_src
            if connections_per_src > 0
            else 0.0
        )
        reset_ratio = (
            sum(1 for _, _, _, s in src_flow_q if s == "RSTO") / connections_per_src
            if connections_per_src > 0
            else 0.0
        )
        
        # -------- Destination features --------
        connections_per_dst = len(dst_flow_q)
        unique_sources = len({s for _, s in dst_flow_q})

        # Append features to lists
        connections_per_src_list.append(connections_per_src)
        unique_targets_list.append(unique_targets)
        unique_dports_list.append(unique_dports)
        syn_failure_ratio_list.append(syn_failure_ratio)
        reject_ratio_list.append(reject_ratio)
        reset_ratio_list.append(reset_ratio)
        connections_per_dst_list.append(connections_per_dst)
        unique_sources_list.append(unique_sources)

    df["connections_per_src_60s"] = connections_per_src_list
    df["unique_targets_60s"] = unique_targets_list
    df["unique_dports_60s"] = unique_dports_list
    df["syn_failure_ratio_60s"] = syn_failure_ratio_list
    df["reject_ratio_60s"] = reject_ratio_list
    df["reset_ratio_60s"] = reset_ratio_list
    df["connections_per_dst_60s"] = connections_per_dst_list
    df["unique_sources_per_dst_60s"] = unique_sources_list

    return df
