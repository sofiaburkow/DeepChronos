"""
Build (and verify) the tie-order reference of an AIT scenario from a run of the original
pipeline (run_original_pipeline.py). See README.md.

    uv run python -m tools.legacy_order.build_reference --scenario santos \
        --flows <dir of <host>_flows.csv, host names of src/datasets> \
        --netflows <dir of the tstat CSVs> --original <work dir of run_original_pipeline.py>

Writes src/datasets/reference/ait_<scenario>_tie_order.csv.gz after checking that the steps of
the pipeline with it (sort, trim, remove duplicates; sort; sort) give exactly the rows of each
output of the original run (all_flows_labeled.csv, all_flows_behavioral.csv, windows), in order.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from src.datasets.ait import AITDataset
from src.datasets.preprocess.label_flows import label_ait_flows
from src.datasets.preprocess.legacy_order import STAGES, build_reference, reference_path, row_keys, sort_flows

# Host names of the original code -> src/datasets
MAIN_HOST_NAMES = {"inet_firewall": "inet-firewall", "attacker0": "attacker_0"}
DEDUPE = ["flow_hash", "sensor_host"]

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", default="santos")
parser.add_argument("--flows", type=Path, required=True)
parser.add_argument("--netflows", type=Path, required=True)
parser.add_argument("--original", type=Path, required=True)
args = parser.parse_args()

times = AITDataset.times[args.scenario]
with tempfile.TemporaryDirectory() as tmp:
    labeled = label_ait_flows(
        flows_dir=args.flows, labels_dir=args.netflows, out_dir=Path(tmp), overwrite=True,
        sort_flows=lambda df: df, sensor_hosts=AITDataset.sensor_hosts,
    )


def in_simulation(df):
    """Which flows start and end within the simulated days of the scenario."""
    start = pd.to_datetime(df["start_time"], unit="s")
    end = pd.to_datetime(df["end_time"], unit="s")
    return (start >= times["sim_start"]) & (end <= times["sim_end"])


# Rows of the original outputs of each stage, in order
ids = ["sensor_host", "flow_id", "label"]
original = {
    "labeled": pd.read_csv(args.original / "labeled" / "all_flows_labeled.csv", usecols=ids),
    "behavioral": pd.read_csv(args.original / "all_flows_behavioral.csv", usecols=ids),
    "windows": pd.read_csv(args.original / "final_rows.csv.gz", usecols=ids),
}
for rows in original.values():
    rows["sensor_host"] = rows["sensor_host"].replace(MAIN_HOST_NAMES)

reference = build_reference(labeled, original, keep=in_simulation(labeled), dedupe_columns=DEDUPE)
out = reference_path("ait", args.scenario)
out.parent.mkdir(parents=True, exist_ok=True)
reference.to_csv(out, index=False)
print(f"{len(reference)} rows -> {out}")

# Verify: the pipeline's steps with the reference give the original rows of every stage, in
# order. Rows are compared by content: copies of a flow with the same content are
# interchangeable (they differ only in flow_id, the line number in conn.log).
unique_labeled = labeled.drop_duplicates(ids)
rebuilt = sort_flows(labeled, out, "labeled")
rebuilt = rebuilt[in_simulation(rebuilt)].drop_duplicates(subset=DEDUPE)
ok = True
for stage in STAGES:
    if stage != "labeled":
        rebuilt = sort_flows(rebuilt, out, stage)
    expected = original[stage].merge(unique_labeled, on=ids, how="left", validate="one_to_one")
    same = row_keys(rebuilt).reset_index(drop=True).equals(row_keys(expected).reset_index(drop=True))
    print(f"{stage}: rebuilt rows equal the original rows, in order: {same}")
    ok &= same
if not ok:
    out.unlink()
    raise SystemExit("verification failed, reference removed")
