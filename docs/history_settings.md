# The settings of the attack history

DeepChronos chooses the phase of a malicious flow from the phases seen before it: its **flags**. Four settings
decide where the flags come from and what the model does with them. The defaults are the paper's.

The first word of an option says what it changes:

| Options | Family | They decide | What stays the same |
|---|---|---|---|
| `--data_history`, `--data_history_delay` | data | what the model is told about the past of a flow (the flags) | the flows, their order and their labels |
| `--logic_leak`, `--logic_phase_by`, `--logic_signs`, `--logic_test_signs` | logic, a part of the model | how the flags and the answer of the LSTM become a phase | all the data, flags included |

For example, the dataset is the same with `--logic_leak anytime` and `--logic_leak first`, byte by byte. Only the
question that the logic asks about it is different. [options.md](options.md) lists the options of every family.

**Short answer.** For AIT use `--data_history network` (data) and `--logic_leak anytime --logic_phase_by signs`
(model) with `deepchronos_temp_endtoend`: one history for the whole network, a leak that can come at any time, and
signs that say when the attack moves on. Then test with sharper signs, `--logic_test_signs v2-adds`: they stop most
false alarms and find attacks that the LSTM misses ([sharper_rules.md](sharper_rules.md)).

## Why not keep the paper's flags

In the paper, the flags of an attack flow come from **its own label**: a flow labelled recon gets "leak seen",
because recon comes after the leak. A real network has no labels. There, the flags can only come from the **earlier
flows** that were detected as attacks.

The examples below use the attack of AIT santos. It is **one attacker with three addresses**: 10.229.2.216 (its
own), 10.9.0.6 (inside the VPN) and 172.21.128.119 (the VPN server, which forwards its traffic).

| When | Flow | Phase |
|---|---|---|
| 14 to 16 Jan | 192.168.104.218 → 192.168.104.1, DNS | 1, leak: a hacked machine hides data in DNS queries |
| 17 Jan 11:15:00 | 10.229.2.216 → 172.21.128.119 | 2, recon: the attacker enters the VPN, for 48 minutes |
| 11:15:09 | 172.21.128.119 → 172.21.128.1 | 2, recon: one of the first steps inside the network |
| 11:22:57 | 10.9.0.6 → 192.168.104.155, port 443 | 3, exploit: uploads a 0.5 MB program to a web server |
| 11:24:16 | 192.168.104.155 → 140.82.121.4 | 4, cracking: the hacked server opens connections |

## Data: `--data_history`, whose past counts

Think of a notebook. Every time an attack flow is detected, its phase is written down. When a new flow starts, the
model looks in the notebook to know how far the attack is. The question is **how many notebooks there are**. A flow
is one conversation between two machines, for example one page request, and an attack is made of thousands of them.

| One notebook for each... | What a new flow finds in it | Does it work? |
|---|---|---|
| flow | nothing: the notebook is new, as the flow is | no, impossible |
| connection (pair of machines) | what happened earlier between the same two machines | no: the attacker changes target from phase to phase. In santos 6 of 8,721 pairs have more than one phase, and no pair has all four in any of the 8 scenarios |
| device: `address` | what happened earlier to one of its two machines | yes, with `--logic_leak anytime --logic_phase_by signs` |
| device, with shared notebooks: `linked` | the same, but two machines that had an attack flow between them share one notebook from then on | yes, with the same two settings |
| network: `network` | everything detected so far | yes, with the same two settings |

The flow of 11:15:09 shows the difference. The leak was written in the notebook of the attacker's own address,
10.229.2.216. The flow comes from the VPN server, 172.21.128.119:

- `address`: the VPN server's notebook has no leak. If the leak must come first, the logic refuses the flow, and the
  scan is missed.
- `linked`: the attacker connected to the VPN server at 11:15:00, so the two share a notebook, and the leak is
  there.
- `network`: there is only one notebook, and the leak is there.

**What the paper assumes** is `address`: it keeps one history per attacker, "defined by the IP addresses involved in
the attack" (Section 4.4), so that two attackers at the same time do not mix. The experiments of the paper could not
show its weak point, because the flags of the attack flows came from their labels. With a real history it fails on
AIT, where one attacker uses three addresses. `linked` repairs this and still tries to keep attackers apart.
`network` gives that up and is the simplest.

With `--logic_leak anytime` recon no longer waits for a leak. With `--logic_phase_by signs` too, the three give the
same results within the noise of the seeds, and `network` is the simplest choice. Its price: once the attack starts,
every flow has a flag, also the harmless ones, so rules on the order stop fewer false alarms.

## Data: `--data_history_delay`, how long until an attack flow counts

An attack flow is written in the notebook when it starts (`0`), after some seconds, or when it is over (`end`). The
VPN connection lasts 48 minutes. With `end`, it is written when the scan is already over, so `linked` does not
connect the addresses in time: only 25% of the recon flows have "leak seen", instead of all of them.

## Model: `--logic_leak`, must the leak come first

- `first`: the order is leak → recon → exploit → cracking, as in the paper.
- `anytime`: the order is recon → exploit → cracking, and the **leak can come at any time**. A malicious flow is a
  leak if it is a DNS query longer than 200 bytes, or DNS between two machines that already had a leak.

Normally an attacker steals data at the end. In AIT the leak is first because the authors [started it early on
purpose](https://arxiv.org/abs/2203.08580), so that detectors learn it as normal traffic.

**"Moving the leak to the end" is neither a data setting nor a model setting: it is a test.** To see what happens
when an attacker steals data last, the test adds 7 days to the times of the leak flows, in memory only. No option
does this, and no model was trained on it. With a perfect detector, `first` falls to a macro F1 of about 0.6.
`anytime` keeps 0.96 to 0.99 in 7 scenarios and 0.79 in the eighth (harrison).

## Model: `--logic_phase_by`, what says that the attack moved on

The attack is at recon, and the LSTM says that 10.9.0.6 → 192.168.104.155 (the 0.5 MB upload) is malicious. Is it
more recon, or already the exploit?

| Value | How it decides | Answer |
|---|---|---|
| `rules` | stays at recon while the flow fits the paper's rule for recon ("internal and TCP") | recon, wrong: every exploit flow also fits that rule |
| `signs` | moves on when the flow has the sign of the next phase | exploit: a large upload |
| `lstm` | the LSTM gives a probability to each phase, the logic accepts only recon or exploit | the more likely of the two |

The signs `v1` are: recon = an attack flow that is not DNS; exploit = more than 100 KB sent to port 443; cracking =
the source is a machine that received an exploit. They only look at the first flow of a phase. The signs `v2` look at
every flow, and refuse those without any: [sharper_rules.md](sharper_rules.md). To try others, write a function next
to `ait_v1` or `ait_v2` in [rules.py](../src/models/deepchronos/rules.py), add it to `FIRST_FLOW` or `EVERY_FLOW`
and pass its name with `--logic_signs` and `--logic_rules python`. Once they are worth keeping, write their `.pl` file: the tests ask for one per logic.

## What each setting changes

| Family | Setting | Flows and labels | Flags | Logic | LSTM |
|---|---|---|---|---|---|
| Data | `--data_history`, `--data_history_delay` | no | **yes** | only once (1) | no |
| Model | `--logic_leak` | no | no | **yes** | no |
| Model | `--logic_phase_by rules`, `signs` | no | no | **yes** | no |
| Model | `--logic_phase_by lstm` | no | no | **yes** | **yes**: one output per phase, not benign/malicious |

(1) With the paper's flags exactly one phase is possible. With a real past, a flow can repeat the current phase or
start the next one, so the logic accepts both. It is the same logic for `address`, `linked` and `network`.

**Every logic has its own `.pl` file**, used by default, in one folder per dataset, scenario and logic
([map](../src/models/deepchronos/programs/README.md)). For example, the recommended setting is
`ait/all_scenarios/temp/history_leak-anytime_by-signs-v1.pl`. The history is not in the name, because `address`,
`linked` and `network` share the logic. `--logic_rules python` reads the same logic from
[rules.py](../src/models/deepchronos/rules.py), with identical results.

Every combination needs its own training, because the LSTM learns through the logic.

## Results

Macro F1 on the santos test split (corrected labels), mean ± standard deviation over 3 seeds, with two histories:

- **True labels**: the true phases of the *earlier* flows, never the flow's own. This is what the code does today.
- **Own answers**: what the model itself answered for the earlier test flows. **This is the realistic column.** It
  is a preview, computed by a script that is not in the repository: step 1b of the plan will add it.

T is `deepchronos_temp_endtoend` (only the order of the phases), T+R is `deepchronos_temp_context_endtoend` (order
and rules).

| Logic | `--data_history` | `--logic_leak` | `--logic_phase_by` | True labels | Own answers |
|---|---|---|---|---|---|
| T+R (paper) | label | first | rules | 0.91 ± 0.01 | 0.37 ± 0.01 (1) |
| T (paper) | label | first | rules | 0.96 ± 0.01 | 0.33 ± 0.00 (1) |
| LSTM alone | | | | 0.94 ± 0.01 | the same, it has no history |
| T+R | address | first | rules | 0.40 ± 0.00 | 0.44 ± 0.02 |
| T+R | linked | first | rules | 0.93 ± 0.01 | 0.58 ± 0.01 |
| T+R | linked, after 10 s | first | rules | 0.89 ± 0.03 | 0.58 ± 0.01 |
| T+R | linked, at the end | first | rules | 0.76 ± 0.02 | 0.55 ± 0.05 |
| T+R | network | first | rules | 0.91 ± 0.03 | 0.48 ± 0.04 |
| T+R | linked | anytime | rules | 0.93 ± 0.01 | 0.59 ± 0.00 |
| T+R | network | anytime | rules | 0.88 ± 0.03 | 0.59 ± 0.00 |
| T+R | network | first | signs | 0.92 ± 0.01 | 0.68 ± 0.03 |
| T+R | network | first | lstm | 0.88 ± 0.01 | 0.77 ± 0.15 |
| T | network | anytime | rules | 0.92 ± 0.02 | 0.59 ± 0.00 |
| T | network | anytime | lstm | 0.92 ± 0.02 | 0.67 ± 0.14 |
| **T** | **address** | **anytime** | **signs** | **0.94 ± 0.03** | **0.93 ± 0.02** |
| **T** | **linked** | **anytime** | **signs** | **0.95 ± 0.00** | **0.93 ± 0.01** |
| **T** | **network** | **anytime** | **signs** | **0.94 ± 0.01** | **0.92 ± 0.00** |

(1) The paper's setting, given a network-wide history of its own answers. It was never trained with one.

- **True labels hardly tell the settings apart** (most rows are between 0.88 and 0.95): a history of true phases
  almost gives the answer away.
- **`rules` never finds the exploit or the cracking** with its own answers. It always says "more recon", so the
  exploit never enters the history.
- **`lstm` depends on luck**: 0.86, 0.52 and 0.64 in the three seeds of T. In the two bad ones, false alarms on
  harmless flows at 10:06, an hour before the scan, moved the history to later phases. The logic then refused the
  real scan.
- **`signs` with a leak at any time holds in every seed** (0.90 to 0.94), whichever history is used. The three
  histories differ by less than the seeds do.
- **The LSTM alone still has the best realistic macro F1** (0.94), see below.

**Why the logic does not beat the LSTM on santos** (mean of 3 seeds, 105,796 test flows):

| | Wrong flows | that break the order of the phases | F1 without cracking | F1 of cracking (10 flows) |
|---|---|---|---|---|
| LSTM alone | 809 | 5 | 0.976 | 0.81 |
| recommended setting, own answers | 664 | 50 | 0.980 | 0.67 |

- **There is almost nothing impossible to remove.** Only 5 of the 809 mistakes of the LSTM break the order. Most of
  the others are harmless DNS flows taken for the leak, which is possible at that time. The LSTM was trained on
  other flows of the same attack, so it already knows what each phase looks like.
- **The recommended logic only names the phase, it refuses nothing**: 0 of 22,223 malicious answers (seed 123). The
  paper's rules do refuse (T+R with `network` and `anytime`: 3,083 of 25,561, and 3,074 of them were harmless), but
  they never find the exploit. The signs `v2` do both ([sharper_rules.md](sharper_rules.md)).
- **The logic adds mistakes of its own.** One harmless DNS flow taken for the leak puts its two machines on the list
  of leaks, and days later about 47 recon flows between them are called leak. That is where the 50 come from.
- **Macro F1 counts cracking as much as every other class**, with 10 flows. The recommended setting makes fewer
  mistakes in total and is slightly better on the rest, but it loses 4 or 5 cracking flows, the LSTM alone 0 to 2.

**How much could a better logic gain here?** With the same trained LSTM (own answers, mean of 3 seeds):

| | Macro F1 |
|---|---|
| recommended logic | 0.918 |
| LSTM alone | 0.943 |
| a logic that gives the right phase to every attack flow that the LSTM detects | 0.941 |
| ... and also refuses every false alarm: the best possible logic | 0.961 |

So a better logic can pass the LSTM on santos, but only by about 2 points. The rest are attack flows that this LSTM
misses: a logic that names or refuses cannot bring them back. The signs `v2-adds` can, because they also call flows
malicious on their own. Their gain shows on the scenarios not seen in training: 0.88, and 0.73 for the LSTM alone
([sharper_rules.md](sharper_rules.md)).

DARPA has no leak, and its signs are in [sharper_rules.md](sharper_rules.md). Without them (T+R; the test split has only
6, 6, 10 and 6 flows in phases 1 to 4):

| `--data_history` | `--logic_phase_by` | True labels | Own answers |
|---|---|---|---|
| label (paper) | rules | 0.94 ± 0.01 | 0.73 ± 0.01 (1) |
| LSTM alone | | 0.83 ± 0.03 | the same |
| address, or linked (same flags here) | rules | 0.88 ± 0.02 | 0.72 ± 0.03 |
| network | rules | 0.87 ± 0.02 | 0.70 ± 0.04 |
| network, at the end | rules | 0.86 ± 0.02 | 0.68 ± 0.03 |
| **network** | **lstm** | **0.87 ± 0.01** | **0.86 ± 0.01** |

## What to use, and what to test

**In practice**, one history for the whole network. It scores the same as the others and is the simplest: it needs
no guess on which addresses belong to the same attacker. With DARPA use `--data_history network --logic_phase_by signs
--logic_signs v2 --logic_test_signs v2-adds`.

**In the paper**, four comparisons are enough:

| Compare | It shows |
|---|---|
| `label` and the recommended setting | what the paper's flags hide |
| `address`, `linked` and `network`, with `anytime` and `signs` | whose history to use |
| `rules`, `signs` and `lstm`, with `network` and `anytime` | what should choose the phase |
| `first` and `anytime`, also with the leak moved to the end | why the leak needs its own place |

`--data_history_delay` matters only for the online version (step 8), and little once the leak can come at any time.

## Limits

- **Training and test still fill the history with true labels.** Step 1b replaces them with the model's answers.
- **The signs were chosen by looking at AIT**, test flows included, and its 8 scenarios run the same attack script.
  Another attack needs other signs.
- **Few flows**: the santos test split has 28 exploit and 10 cracking flows. One cracking flow is 10 points of
  recall.
- **Two attackers at once** are not tested: AIT and DARPA have one each. With `network` they would share one
  history, so only `address` and `linked` could follow them separately. All the options stay in the code for this
  comparison, the last experiment of the plan.

## Commands

```bash
# one model with the recommended settings
uv run python -m src.run.train_and_test --dataset ait --data_label_set corrected --model deepchronos_temp_endtoend \
    --data_history network --logic_leak anytime --logic_phase_by signs --train_seed 123 --train_device mps

# all the rows above: train (continues where it stopped), then write reports/history_settings/results.csv
uv run python -m src.run.history_settings run --jobs 4 --train_device mps
uv run python -m src.run.history_settings summarize
```
