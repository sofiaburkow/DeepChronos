# The options

All the options of `src.run.train_and_test`, which trains and tests one model. The name of an option starts with its
**family**, so it says what the option changes. Defaults are in bold and, together, are the setup of the paper.
`--help` prints a short version of this page.

| Family | It changes | Options |
|---|---|---|
| [Data: flows and labels](#data-flows-and-labels) | which flows the model sees, and their true phase | `--dataset`, `--data_*` |
| [Data: attack history](#data-attack-history) | what the model is told about the past of a flow | `--data_history*` |
| [Model](#model) | the network, and whether it has logic | `--model`, `--model_*` |
| [Logic](#logic) | how DeepChronos turns the past and the network's answer into a phase | `--logic_*` |
| [Training](#training) | how the model is trained | `--train_*` |
| [Outputs](#outputs) | where the results go | `--output_*` |

## Examples

```bash
# an LSTM without logic
uv run python -m src.run.train_and_test --dataset ait --model lstm_multiclass

# DeepChronos as in the paper, on DARPA
uv run python -m src.run.train_and_test --dataset darpa --model deepchronos_temp_context_endtoend

# DeepChronos with the past taken from the earlier flows, and corrected labels
uv run python -m src.run.train_and_test --dataset ait --data_label_set corrected --model deepchronos_temp_endtoend \
    --data_history network --logic_leak anytime --logic_phase_by signs

# a quick try: two passes over the data, results in a folder of their own
uv run python -m src.run.train_and_test --dataset darpa --train_epochs 2 --output_dir /tmp/try
```

The same from Python:

```python
from src.run.train_and_test import main

metrics = main(["--dataset", "darpa", "--model", "lstm_multiclass", "--train_epochs", "2", "--output_dir", "/tmp/try"])
print(metrics["macro_f1"])
```

## Data: flows and labels

A **flow** is one conversation between two machines, for example one page request. The model reads a **window** of
consecutive flows and gives the attack phase of the last one.

| Option | Values | Meaning |
|---|---|---|
| `--dataset` | **`ait`**, `darpa` | AIT-LDS V2 (4 phases) or DARPA 2000 LLDOS 1.0 (5 phases), see [datasets.md](datasets.md) |
| `--data_scenario` | ait: **`santos`**, `fox`, `harrison`, `russellmitchell`, `shaw`, `wardbeck`, `wheeler`, `wilson`; darpa: **`s1_inside`**, `s1_dmz` | which recording of the dataset. It is downloaded and built at its first use |
| `--data_label_set` | **`original`**, `corrected` | labels to train and test on: the paper's, or for ait the corrected ones ([why](../src/datasets/README.md)) |
| `--data_window_size` | a number, **100** (ait), **10** (darpa) | flows in a window. With 100, the model sees the flow and the 99 before it |
| `--data_feature_group` | `flowonly`, **`base`**, `portaware` | what the network knows of a flow: its own fields (bytes, duration, protocol, ...); also counts over the last 60 s (`base`), such as the connections opened by its source; also the ports |
| `--data_split_ratio` | 0 to 1, **0.7** | part of the windows used for training, the rest is the test |
| `--data_split_seed` | a number, **123** | seed of the random split. Two models can be compared only on the same split |
| `--data_dir` | a folder, **`data/`** | where the datasets are. The variable `DEEPCHRONOS_DATA_DIR` sets it for every run |

## Data: attack history

Only for DeepChronos. The logic asks which phases were seen before a flow: its **flags**. For example, "leak seen,
recon not seen" makes recon the next phase. These options say where the flags come from. The flows and their labels
stay the same. [history_settings.md](history_settings.md) explains them on a real attack, with results.

| Option | Values | Meaning |
|---|---|---|
| `--data_history` | **`label`** | the flags come from the flow's own label, as in the paper. A real network has no labels |
| | `address` | from the earlier attack flows of its two addresses |
| | `linked` | the same, but two addresses that had an attack flow between them share their past |
| | `network` | from all the earlier attack flows |
| `--data_history_delay` | **`0`**, seconds, `end` | when an attack flow starts to count as past: at its start, after some seconds, or when it is over |

## Model

| Option | Values | Meaning |
|---|---|---|
| `--model` | **`lstm_multiclass`** | one LSTM that gives the phase, without logic |
| | `lstm_ensemble` | one LSTM per phase, joined at the end, without logic |
| | `deepchronos_temp_endtoend` | an LSTM that says benign or malicious, and a logic on the **order** of the phases (T) |
| | `deepchronos_temp_context_endtoend` | the same, and the flow must also fit the **rule** of its phase, such as port and protocol (T+R) |
| | `deepchronos_temp_pretrained`, `deepchronos_temp_context_pretrained` | T and T+R, whose LSTM starts from a trained detector of malicious windows |
| `--model_pretrained_net` | a file, **the paper's**, in `pretrained/` | that detector, for the two `pretrained` models |

## Logic

Only for DeepChronos. Changing `--logic_leak` or `--logic_phase_by` needs a `--data_history` other than `label`.
[history_settings.md](history_settings.md) explains both on a real attack.

| Option | Values | Meaning |
|---|---|---|
| `--logic_leak` | **`first`**, `anytime` | ait: the data leak is the first phase of the attack, or can come at any time |
| `--logic_phase_by` | **`rules`** | the attack moves on to the next phase when a flow no longer fits the rule of the current one but fits the next. T has no rules: it moves on only once a flow of the next phase is in the past |
| | `signs` | it moves on when a flow has the sign of the next phase, for example a large upload (ait) |
| | `lstm` | the LSTM gives a probability to every phase, and the logic refuses the impossible ones |
| `--logic_signs` | **`v1`** | which set of signs, with `--logic_phase_by signs` |
| `--logic_rules` | **`pl`**, `python` | where the logic is read from: the [`.pl` programs](../src/models/deepchronos/programs/README.md) or [rules.py](../src/models/deepchronos/rules.py). The answers are the same |

## Training

| Option | Values | Meaning |
|---|---|---|
| `--train_epochs` | a number, **50** | passes over the training windows |
| `--train_batch_size` | a number, **64** | windows per training step |
| `--train_learning_rate` | a number, **0.001** | size of the training steps (Adam) |
| `--train_seed` | a number, **123** | seed of the initial weights and of the order of the windows. Results are averaged over several seeds |
| `--train_eval_batch_size` | a number, **1024** | windows per step of the test. It changes the memory needed, not the results |
| `--train_device` | **`auto`**, `cuda`, `mps`, `cpu` | where the network runs. `auto` takes the first that exists: cuda, mps (Apple), cpu |
| `--train_num_threads` | a number, **all** | CPU threads of the run |

## Outputs

The results are in `<output_dir>/<dataset>/<scenario>/<study>/<model>/`. The name of a run says what differs from
the paper, for example
`deepchronos_temp_endtoend_base_w100_seed123_history-network_leak-anytime_by-signs-v1_corrected`.

| Option | Values | Meaning |
|---|---|---|
| `--output_dir` | a folder, **`experiments/`** | where all the results are |
| `--output_study` | a name, **`main_table`** | keeps the runs of an experiment together, in a folder with this name |
| `--output_overwrite` | on or **off** | train again from scratch. Without it, a finished run is reused and a stopped one continues |

## Options that do not go together

The command stops with a message that says what to change:

| Not possible | Because |
|---|---|
| `--data_label_set corrected` with darpa | only ait has corrected labels |
| `--data_history`, `--logic_*` with an `lstm_*` model | an LSTM alone has no logic, so nothing would use them |
| `--logic_leak`, `--logic_phase_by`, `--data_history_delay` with `--data_history label` | the paper's flags come from the flow's own label: there is no past to delay, and only one phase is possible |
| `--logic_leak anytime`, `--logic_phase_by signs` with darpa | its attack has no leak, and its signs are not written yet |
| `--logic_phase_by lstm` with a `pretrained` model | the pretrained detector knows malicious, not the phases |

## Many runs at once

Three commands run or read many trainings. They share the options above and add a few:

| Command | It does |
|---|---|
| `src.run.main_table run`, `status`, `summarize` | the main table of the paper |
| `src.run.history_settings run`, `status`, `summarize` | the comparison of the attack histories and logics |
| `src.run.figures` | confusion matrices and predictions over time |

| Option | Meaning |
|---|---|
| `--datasets`, `--models` | only these datasets or models (default: all) |
| `--train_seeds` | one run per seed, for example `--train_seeds 123 124 125` |
| `--jobs` | trainings at the same time, one GPU shared by all (4 is the best on an M3 Pro) |
| `--output_figures` | `figures`: folder of the figures |

`main_table` has all of them but the last, `history_settings` has no `--models`, and `figures` takes one
`--train_seed`.
