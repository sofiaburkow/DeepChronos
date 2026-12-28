# Datasets

`AITDataset` (AIT-LDS V2) and `DARPADataset` (DARPA 2000 LLDOS 1.0) build every processing
stage on demand, from the most to the least processed one that is missing, and give the
same windows as the original pipeline (tag `paper-original`)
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
| raw data | `raw/` (DARPA: pcaps; AIT: netflows) | manual download and pcap assembly |
| Zeek | `interim/zeek_logs/` | `flow_processing/pcap_to_zeek.py` |
| flows CSV | `interim/flows/` | `flow_processing/zeek_conn_to_csv.py` |
| labels | `all_flows_labeled.csv` | `flow_processing/label_flows.py` (+ `ait.ipynb` for AIT) |
| behavioral features | `all_flows_behavioral.csv` | `feature_engineering/statistical_features.py` |
| flow features | `processed/<group>/features.npy` | `feature_engineering/windowing.py` |
| windows + split | `processed/w<w>/split_r0.7_s123.npz` | `feature_engineering/windowing.py` |

`<data_root>` is `data/` in the repository, or `$DEEPCHRONOS_DATA_DIR`.

- **Raw data.** DARPA is downloaded from the MIT Lincoln Laboratory archive, AIT from Zenodo.
- **AIT captures.** The archives of the 8 scenarios take 131 GB, almost all of it captures that
  are only needed once, by Zeek. They are therefore never stored: the build reads the captures of one
  sensor host at a time from the archive on Zenodo (HTTP range requests), checks them against the
  checksums of the archive, gives them to Zeek and deletes them (`preprocess/captures.py`). It
  needs up to 9 GB of free space while it runs. The Zeek logs stay (`conn.log`, and `dns.log`
  compressed), about 100 MB per scenario, so labels and features can change without the captures.
  A build that stops continues from the last complete capture. With Zenodo at 3-4 MB/s, a
  scenario took between 30 and 75 minutes.
  To use local copies, place (or symlink) `<scenario>.zip`, `<scenario>_netflows.zip` or the extracted
  `<scenario>/` folder in `raw/`. They are not deleted unless `cleanup=True`, which keeps only the
  Zeek logs, the archive of the netflows and the processed files.
- **Order of the AIT captures.** Zeek reads the captures of a sensor one after the other
  (`mergecap -a`), in the order of their first packet. `attacker_0` is special: it has two recordings
  that overlap in time, so the traffic in both must be counted once. A chronological merge would give
  one flow with twice the packets.
  - santos and fox are built as the paper's data: the two recordings are read one after the other,
    and the copies of a flow are removed later by flow hash. Zeek's clock is then already past the
    second recording, so it closes those connections at once and logs each retransmission as a new
    flow, which the hash does not match. This affects few flows here (about 800 in santos),
    because the first recording ends before the scans.
  - In the other scenarios Zeek reads each recording on its own, and every copy matches. In
    russellmitchell, whose first recording contains the scans, the paper's way would leave 202,632
    more flows at `attacker_0` (454,885 instead of 252,253).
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
  downloads and the extracted raw data are kept, and so are the AIT Zeek logs, which have their
  own `LOGS_VERSION` (making them again needs the captures).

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
was built on x86-64 with AVX2. This order matters for about 14,000 flows of AIT santos and 17,000 of
fox (copies from the overlapping captures of `attacker_0`, and the same packets seen at both ends of the
VPN). It decides which copy of a flow the duplicate removal keeps, the 60 s behavioral
features of equal-time flows (they count the flows processed before them), and the order of
equal-time flows in the windows.

This code sorts with a stable sort. Ties of santos and fox, the two AIT scenarios of the paper,
follow `reference/ait_<scenario>_tie_order.csv.gz`, which stores, for every flow whose order
matters, its position in each of the three outputs of the original pipeline, keyed by the
content of the flow (`preprocess/legacy_order.py`). Both were built from a run of the original
pipeline on x86-64 (`tools/legacy_order/`). The other scenarios keep ties in their input order,
which is deterministic: the paper has no results on them to compare with. DARPA has no equal
start times.

## Equivalence tests

`uv run pytest -m golden` (needs the original `experiments/` folder, in the tag `paper-original`; the tests
that miss it are skipped):

- `tests/test_reference_pipeline.py`: windows, labels, split and logic features equal the
  output of the original windowing code on the same flows;
- `tests/test_reference_fox.py`: the flows and the split of AIT fox equal the paper's, and the
  paper's networks give their stored answers on them (one LSTM differs on 0.2% of the test flows,
  for a reason that is not in the data);
- `tests/test_reference_lstm.py`: the test split equals the one of the paper's runs, the
  paper's LSTM checkpoints reproduce their stored predictions, and the evaluation code
  reproduces the paper's averaged metrics.
