# DeepChronos  

Enhancing Data-Driven NIDSs in a Neuro-Symbolic Fashion

DeepChronos integrates symbolic reasoning into data-driven Network Intrusion Detection Systems (NIDSs) to improve multi-step attack detection.

The project combines:

- LSTM-based flow classification
- Structured attack progression knowledge
- Neuro-symbolic reasoning with DeepLog

The goal is to enhance detection consistency and interpretability for multi-phase cyber attacks.


## Overview

Traditional NIDS models operate purely at the flow level and may fail to capture structured attack progression.

DeepChronos augments neural classifiers with symbolic constraints encoding multi-step attack logic, enabling:

- Phase-aware reasoning
- Structured attack detection
- Improved consistency across attack stages


## Repository Structure

| Folder | Content |
|---|---|
| `src/datasets/` | download, processing and loading of the datasets |
| `src/models/` | LSTM baselines and DeepChronos (`deepchronos/`: `programs/*.pl` and `rules.py`, the logic) |
| `src/run/` | main table, single runs, figures |
| `src/evaluation/`, `src/utils/` | metrics, training loop, checkpoints, settings |
| `pretrained/` | the paper's detectors of malicious windows, where the `pretrained` models start from |
| `reports/main_table/` | results and figures of this code, next to the paper's |
| `src/deepproblog/`, `src/baselines/`, `src/flow_processing/`, `src/feature_engineering/`, `notebooks/`, `Kitsune/`, `reports/{aitv2,darpa2000}/` | original code and results of the paper |

`data/` and `experiments/` are created by the runs and are not in the repository. The original
experiments of the paper are in the git tag `paper-original`.


## Installation

Requirements:

- [`uv`](https://docs.astral.sh/uv/) (installs Python 3.12 and the locked dependencies)
- [Zeek](https://docs.zeek.org/en/current/install.html) >= 7.1 (only to process raw pcaps)
- `mergecap` (Wireshark CLI, only for AIT-LDS V2 raw pcaps)

```bash
uv sync                    # environment from uv.lock
uv sync --extra legacy     # + the original DeepProbLog implementation
```

GPU: CUDA, then MPS, is used when available (`--device auto`). The LSTMs are small (batch 64,
sequential steps over the window), so the GPU speedup is modest: on an M3 Pro one AIT epoch
takes 27 s on MPS vs 48 s on one CPU core (multiclass), 99 s vs 226 s (ensemble). Several runs
at once use the GPU better: 4 is the best on an M3 Pro (`src/run/main_table.py --jobs 4 --device mps`).


## Datasets

Datasets are downloaded and processed on first use, see `src/datasets/README.md`.
Their attacks and phases are described in `docs/datasets.md`.


## Main table: LSTM baselines and DeepChronos

```bash
uv run python -m src.run.main_table run --jobs 4 --device mps     # CUDA: --jobs 1 --device cuda
uv run python -m src.run.main_table summarize                     # reports/main_table/*.csv
uv run python -m src.run.figures                                  # reports/main_table/figures/
uv run pytest              # tests; those on the paper's runs need the experiments/ of the tag paper-original
```

`--models` and `--datasets` select a part of the table. `src.run.figures` draws the paper's
confusion matrices and predictions over time, for one seed (`--seed`, default 123).

The AIT flows have two label sets: the original labels, as in the paper (default), and corrected ones, since
the original ones miss a part of the attack and call some employees attackers (`src/datasets/README.md`).
`--label_set corrected` of `src.run.train_and_test`, `src.run.main_table` and `src.run.figures` uses the
corrected ones. These runs have their own names (ending in `_corrected`), tables and figures.

DeepChronos comes in four models, `deepchronos_<logic>_<training>`:

- logic `temp` (T): the attack phase follows from the phases already seen for the source or the
  destination of the flow; `temp_context` (T+R): the flow must also fit the rule of the phase
  (ports, protocol, direction);
- training `endtoend`: the LSTM is trained through the logic from random weights; `pretrained`: it
  starts from a detector of malicious windows, by default the one of the paper's runs (in
  `pretrained/`; `--pretrained_net` of `src.run.train_and_test` sets another).

The logic programs (`src/models/deepchronos/programs/`) run on
[DeepLog](https://pypi.org/project/pydeeplog/) and replace those written for DeepProbLog
(`src/deepproblog/models/`). Each is compiled once into a circuit whose inputs are the LSTM's
probabilities and the attributes of the flow, as tensors. The tests check that it gives the
probabilities and gradients of the original program on every kind of context
(`tests/test_deepchronos.py`), and the answers that DeepProbLog saved for the paper's networks
(`tests/test_reference_deepchronos.py`).

The same logic is also written in Python, in `src/models/deepchronos/rules.py`: one rule per attack
phase, for example `internal & flow.tcp & (flow.http_port | flow.https_port)`. Both give the same
answers and share the LSTM, the loss and the training. `--rules python` of `src.run.train_and_test`
uses it (its outputs end in `_pyrules`); the main table uses the `.pl` programs.

Runs can be stopped at any time and continued, as in MIA_Bench. Each run saves a checkpoint
after every epoch. Stop the runner with Ctrl-C, `kill <pid>` (the pid is in `status`) or by
shutting down: each run loses at most its current epoch. The same `run` command then skips the
finished runs and continues the others from their last saved epoch, with the same batches as if
they had never stopped (same weights on the CPU, `tests/test_checkpoints.py`). `run --overwrite`
trains the selected runs again from scratch.

```bash
uv run python -m src.run.main_table status      # done / running / interrupted at epoch k / not started
```

Every file that a later run takes as done because it exists (checkpoints, run outputs, dataset
stages) is written under a temporary name, forced to disk and then renamed, so a kill or a
crash never leaves a partial one (`src/utils/locks.py`).
