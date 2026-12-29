"""
Order of flows with equal start times, reproducible on any machine.

The original pipeline sorted the flows by start_time three times with pandas' default sort, an
unstable quicksort, each time before writing an output:

    labeled     label_flows (then the duplicate removal)   -> all_flows_labeled.csv
    behavioral  statistical_features                       -> all_flows_behavioral.csv
    windows     windowing                                  -> the flow order of the windows

Flows with equal start times were therefore ordered by numpy's sort kernel, which depends on the
CPU: on x86-64 with AVX2 numpy uses vectorised sorting networks, elsewhere an introsort. The
paper's data was built on x86-64 with AVX2. Ties matter in AIT-LDS V2, where the same packets
appear in overlapping captures (attacker_0) or at both ends of the VPN. Their order decides:

  1. which copy of a flow the duplicate removal keeps (the first one, labeled stage),
  2. the 60 s behavioral features of equal-time flows, which count the flows processed before
     them (behavioral stage), and
  3. the order of equal-time flows in the windows (windows stage).

This module sorts flows with a stable sort on start_time. Rows that share their start time
with another row are then ordered by a reference, which stores, for every row whose order
matters, its position in the output of each stage of the original pipeline, keyed by the
content of the row. Rows outside the reference come after the referenced rows of the same
start time, in input order.

Without a reference the order of ties is the input order (deterministic, but not the original
one). References are built once with `build_reference` from a run of the original pipeline;
see tools/legacy_order/README.md.
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"

# Sorts of the original pipeline, in order (see the module docstring)
STAGES = ("labeled", "behavioral", "windows")

# Columns that identify a labeled flow (Zeek conn.log fields without uid/flow_id, plus label
# and sensor). Copies of a flow that differ in any of them are different rows.
KEY_COLUMNS = [
    "sensor_host", "start_time", "end_time", "duration", "src_ip", "sport", "dst_ip", "dport",
    "proto", "service", "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp",
    "missed_bytes", "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes",
    "tunnel_parents", "ip_proto", "label",
]


def reference_path(dataset: str, scenario: str) -> Path:
    """The file with the original order of the flows of a scenario that start at the same time."""
    return REFERENCE_DIR / f"{dataset}_{scenario}_tie_order.csv.gz"


def row_keys(df: pd.DataFrame) -> pd.Series:
    """64-bit content key (hex) of each row."""
    text = df[KEY_COLUMNS].astype(str).agg("|".join, axis=1)
    return text.map(lambda s: hashlib.md5(s.encode()).hexdigest()[:16])


def load_reference(path: Path, stage: str) -> pd.Series:
    """Reference rank of each row key at one stage (rows without a rank at that stage left out)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, expected one of {STAGES}")
    ref = pd.read_csv(path, dtype={"key": str})
    return ref.set_index("key")[f"{stage}_rank"].dropna().astype(np.int64)


def sort_flows(df: pd.DataFrame, reference: Path | None = None, stage: str = "windows") -> pd.DataFrame:
    """Sort by start_time (stable); order ties as at `stage` of the reference, if given."""
    if reference is None:
        return df.sort_values("start_time", kind="stable").reset_index(drop=True)

    ranks = load_reference(reference, stage)
    tied = df["start_time"].duplicated(keep=False).to_numpy()
    keys = row_keys(df.loc[tied])
    rank = np.full(len(df), np.nan)
    rank[tied] = keys.map(ranks).to_numpy(dtype=float)
    found = ~np.isnan(rank)
    # Identical copies of a flow share a key, so count reference rows, not matching rows
    n_matched = keys[found[tied]].nunique()

    # lexsort is stable; the last key is the primary one
    order = np.lexsort((np.nan_to_num(rank), ~found, df["start_time"].to_numpy()))
    logger.info(
        f"Ordered {tied.sum()} rows with shared start times ({stage} stage); {n_matched} of "
        f"{len(ranks)} reference rows found ({reference.name})"
    )
    if n_matched < len(ranks):
        logger.warning(
            f"{len(ranks) - n_matched} rows of {reference.name} ({stage} stage) were not found: "
            "the order of equal-time flows (and possibly the kept duplicates) differs from the "
            "original data"
        )
    return df.iloc[order].reset_index(drop=True)


def build_reference(
    labeled: pd.DataFrame,
    original: dict[str, pd.DataFrame],
    keep: pd.Series,
    dedupe_columns: list[str],
) -> pd.DataFrame:
    """
    Reference of the rows whose order matters, from a run of the original pipeline.

    Args:
        labeled: all labeled flows before sorting, as sort_flows receives them.
        original: for each of STAGES, the rows of the original output of that stage, in order,
            with the columns sensor_host, flow_id and label (identifying rows of `labeled`).
            The three outputs hold the same rows.
        keep: boolean mask over `labeled`, rows that survive the filters applied between the
            sort and the duplicate removal (e.g. the simulation period of AIT).
        dedupe_columns: the columns of the duplicate removal (keep="first").

    Returns:
        DataFrame (key, labeled_rank, behavioral_rank, windows_rank):
          - the kept copy of every group of duplicates whose first copies differ in content
            (labeled rank only: it must come first among its copies), and
          - every original row that shares its start time with another one (all ranks).
    """
    ids = ["sensor_host", "flow_id", "label"]
    rows = labeled.loc[keep].reset_index(drop=True)
    for stage in STAGES:
        rows_of_stage = original[stage][ids]
        pos = rows_of_stage.assign(**{f"{stage}_rank": np.arange(len(rows_of_stage))}).drop_duplicates(ids)
        rows = rows.merge(pos, on=ids, how="left")
    rows["key"] = row_keys(rows)
    is_original = rows["windows_rank"].notna()

    # 1. Duplicate groups whose candidate copies (at the group's first start time) differ
    first = rows.groupby(dedupe_columns)["start_time"].transform("min")
    candidates = rows[rows["start_time"] == first]
    n_keys = candidates.groupby(dedupe_columns)["key"].transform("nunique")
    ambiguous_kept = candidates[(n_keys > 1) & is_original.loc[candidates.index]]

    # 2. Original rows that share their start time with another original row (one row per rank:
    #    the label merge duplicates some rows, with identical content)
    kept = rows[is_original].drop_duplicates("windows_rank")
    tied_kept = kept[kept["start_time"].duplicated(keep=False)]

    columns = ["key"] + [f"{stage}_rank" for stage in STAGES]
    ref = pd.concat([tied_kept, ambiguous_kept])[columns].drop_duplicates("key")
    # Rows alone at their start time keep their place at the later stages without a rank
    alone = ~ref["key"].isin(tied_kept["key"])
    ref.loc[alone, ["behavioral_rank", "windows_rank"]] = np.nan
    for column in columns[1:]:
        ref[column] = ref[column].astype("Int64")
    return ref.sort_values("labeled_rank").reset_index(drop=True)
