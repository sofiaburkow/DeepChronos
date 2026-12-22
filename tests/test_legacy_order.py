"""Order of flows with equal start times (src/datasets/preprocess/legacy_order.py)."""

import numpy as np
import pandas as pd

from src.datasets.preprocess.legacy_order import KEY_COLUMNS, build_reference, row_keys, sort_flows


def flows(rows):
    """Labeled flows with the key columns; rows: (start_time, src_ip, conn_state, flow_id)."""
    df = pd.DataFrame(rows, columns=["start_time", "src_ip", "conn_state", "flow_id"])
    for col in KEY_COLUMNS:
        if col not in df:
            df[col] = "x" if col in ("sensor_host", "label") else 0
    df["flow_hash"] = df["src_ip"]  # copies of a flow share src_ip here
    return df


def test_without_reference_ties_keep_input_order():
    df = flows([(2.0, "a", "S0", "f0"), (1.0, "b", "S0", "f1"), (2.0, "c", "S0", "f2"), (2.0, "d", "S0", "f3")])
    out = sort_flows(df)
    assert out["flow_id"].tolist() == ["f1", "f0", "f2", "f3"]


def test_reference_orders_ties_and_selects_kept_copies(tmp_path):
    # Two copies of flow "a" at t=2 (S0 and SF) and a flow "c" at t=2; the original data kept
    # the SF copy of "a". Its three sorts placed "c" before "a", then after it, then before it.
    df = flows([(2.0, "a", "S0", "f0"), (1.0, "b", "S0", "f1"), (2.0, "a", "SF", "f2"), (2.0, "c", "S0", "f3")])
    ids = ["sensor_host", "flow_id", "label"]
    c_first, a_first = df.loc[[1, 3, 2], ids], df.loc[[1, 2, 3], ids]
    original = {"labeled": c_first, "behavioral": a_first, "windows": c_first}
    ref = build_reference(df, original, keep=pd.Series(True, index=df.index), dedupe_columns=["flow_hash"])
    path = tmp_path / "ref.csv.gz"
    ref.to_csv(path, index=False)

    labeled = sort_flows(df, path, "labeled").drop_duplicates("flow_hash")
    assert labeled["flow_id"].tolist() == ["f1", "f3", "f2"]
    behavioral = sort_flows(labeled, path, "behavioral")
    assert behavioral["flow_id"].tolist() == ["f1", "f2", "f3"]
    assert sort_flows(behavioral, path, "windows")["flow_id"].tolist() == ["f1", "f3", "f2"]


def test_flows_alone_at_their_start_time_have_no_later_rank():
    # The kept copy of "a" (SF) is chosen at the labeled stage; after the duplicate removal it is
    # alone at t=2, so the later stages do not need its rank.
    df = flows([(1.0, "b", "S0", "f1"), (2.0, "a", "S0", "f0"), (2.0, "a", "SF", "f2")])
    ids = ["sensor_host", "flow_id", "label"]
    final = df.loc[[0, 2], ids]
    original = {stage: final for stage in ("labeled", "behavioral", "windows")}
    ref = build_reference(df, original, keep=pd.Series(True, index=df.index), dedupe_columns=["flow_hash"])
    assert len(ref) == 1
    assert ref["labeled_rank"].tolist() == [1]
    assert ref[["behavioral_rank", "windows_rank"]].isna().all().all()


def test_row_keys_ignore_flow_id():
    df = flows([(2.0, "a", "S0", "f0"), (2.0, "a", "S0", "f7"), (2.0, "a", "SF", "f8")])
    keys = row_keys(df)
    assert keys[0] == keys[1] != keys[2]
    assert np.all(keys.str.len() == 16)
