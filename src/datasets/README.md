# Datasets

`AITDataset` (AIT-LDS V2) and `DARPADataset` (DARPA 2000 LLDOS 1.0) build every processing
stage on demand, from the most to the least processed one that is missing, and give the
same windows as the original pipeline of the `main` branch
(`src/flow_processing` + `notebooks/data_processing/ait.ipynb` + `src/feature_engineering`),
on any machine.

```python
from src.datasets import AITDataset, WindowBatcher

train = AITDataset(scenario="santos", split="train", window_size=100)   # builds what is missing
test = AITDataset(scenario="santos", split="test", window_size=100)
for x, y in WindowBatcher(train, batch_size=64, device="cuda", sampling="weighted"):
    ...  # x: [64, 100, 55] float32, y: [64] phase labels
```

## Pipeline

| Stage | Output (in `<data_root>/<ait\|darpa>/<scenario>/`) | Original code |
|---|---|---|
| raw data | `raw/` (pcaps, netflows) | manual download and pcap assembly |
| Zeek | `interim/zeek_logs/` | `flow_processing/pcap_to_zeek.py` |
| flows CSV | `interim/flows/` | `flow_processing/zeek_conn_to_csv.py` |
| labels | `all_flows_labeled.csv` | `flow_processing/label_flows.py` (+ `ait.ipynb` for AIT) |
| behavioral features | `all_flows_behavioral.csv` | `feature_engineering/statistical_features.py` |
| flow features | `processed/<group>/features.npy` | `feature_engineering/windowing.py` |
| windows + split | `processed/w<w>/split_r0.7_s123.npz` | `feature_engineering/windowing.py` |

`<data_root>` is `data/` in the repository, or `$DEEPCHRONOS_DATA_DIR`.

- **Raw data.** DARPA is extracted from `data/raw/darpa2000/<scenario>.tar.gz` (tracked in
  git), falling back to the MIT LL download. AIT is downloaded from Zenodo, unless
  `raw/` already holds `<scenario>.zip`, `<scenario>_netflows.zip` or the extracted
  `<scenario>/` folder (symlinks work). Nothing is deleted unless `cleanup=True`.
- **AIT pcaps.** One pcap per sensor host: its captures under `gather/<host>/`, concatenated
  (`mergecap -a`) in the order of their first packet (`preprocess/mergecap.py`). The two
  captures of `attacker_0` overlap in time; concatenated, Zeek logs the overlapping traffic
  once per capture and the copies are removed later by flow hash, as in the original data. A
  chronological merge would instead give one flow with twice the packets (about 800 flows and
  many packet counts differ from the paper's data).
- **Features.** MinMax scaling and one-hot encoding are fitted on all flows of the scenario,
  as in the original code. Ports are not part of the `base` feature group.
- **Windows.** A window starting at flow `t` holds flows `t..t+w-1` (sorted by start time) and
  takes the label and logic features of flow `t+w-1`. The windows are split 70/30,
  stratified by label, seed 123.
- **Storage.** Instead of materialising all windows (`X_train.npy`, >10 GB for AIT w100), the
  per-flow feature matrix is stored once with the window start indices of each split.
  `materialize_windows()` returns the original `[n, w, F]` layout (float32, which is what the
  original loader fed to the networks).
- **Versions.** `build_info.json` records the `PIPELINE_VERSION` of the outputs. If a change
  of the processing bumps it (AIT is at version 3), older outputs are deleted and rebuilt;
  downloads and the extracted raw data are kept.

## Zeek version

The original datasets were built with a Zeek release between 7.1 and 8.0; 7.2.2, 8.0.0 and
8.0.4 give identical `conn.log` rows. Zeek 8.2 changed two things that change the datasets:

1. an IGMP analyzer, after which IGMP traffic no longer appears in `conn.log`. This removes
   flows and the `proto=unknown_transport` / `ip_proto=2` one-hot features;
2. five more likely server ports (465/tcp among them). Zeek flips originator and responder of
   a connection whose handshake it missed when one endpoint uses such a port, so a lone RST
   from port 465 matches a different netflow and gets another label (one recon flow of AIT
   santos becomes benign, which changes the whole stratified split).

`preprocess/zeek/zeek80_compat.zeek` is loaded on every Zeek run and undoes both. On AIT
santos the `conn.log` rows of Zeek 8.2 + this script equal those of Zeek 8.0.4 on every
sensor host. Zeek >= 7.1 is required.

Zeek runs with `-D` (random seeds set to zero), so that the same pcap always gives the same
`conn.log`. Without it the connection uids are random, and so is the order of the connections
still open at the end of the trace (a few lines at the end of the vpn and webserver logs). The
rows are the same either way, and no output after the labeling depends on that order.

## Order of equal start times

The original code sorted the flows by start time three times with pandas' default sort, an
unstable quicksort: before writing `all_flows_labeled.csv`, `all_flows_behavioral.csv` and the
windows. The order of flows with equal start times thus depended on the CPU: numpy uses
vectorised sorting networks on x86-64 with AVX2, an introsort elsewhere, and the paper's data
was built on x86-64 with AVX2. In AIT santos this order matters for about 14,000 flows (copies
from the overlapping captures of `attacker_0`, and the same packets seen at both ends of the
VPN). It decides which copy of a flow the duplicate removal keeps, the 60 s behavioral
features of equal-time flows (they count the flows processed before them), and the order of
equal-time flows in the windows.

This branch sorts with a stable sort. Ties follow `reference/ait_santos_tie_order.csv.gz`,
which stores, for every flow whose order matters, its position in each of the three outputs of
the original pipeline, keyed by the content of the flow (`preprocess/legacy_order.py`). It was
built from a run of the original pipeline on x86-64 (`tools/legacy_order/`). Scenarios without
a reference keep ties in their input order, which is deterministic but may differ from what
the original code gives. DARPA has no equal start times.

## Equivalence tests

`uv run pytest -m golden` (needs the original `experiments/` and `reports/` folders):

- `tests/test_reference_pipeline.py`: windows, labels, split and logic features equal the
  output of the original windowing code on the same flows;
- `tests/test_reference_lstm.py`: the test split equals the one of the paper's runs, the
  paper's LSTM checkpoints reproduce their stored predictions, and the evaluation code
  reproduces the paper's averaged metrics.
