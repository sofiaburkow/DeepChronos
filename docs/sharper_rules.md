# Sharper rules: `--logic_signs v2` and `v2-adds`

The signs tell the logic what the flows of each attack phase look like. There are three sets, and all of them change
the **model** only. The flows, the labels and the history stay the same.

| Signs | What the logic does with a flow |
|---|---|
| `v1` | gives a phase to every flow that the LSTM calls malicious. It refuses nothing |
| `v2` | also **refuses**: a malicious flow that looks like no phase becomes benign |
| `v2-adds` | also **adds**: a few very typical flows are attacks even if the LSTM says benign |

**Short answer.** For AIT, train as before and use the sharper rules **only at test**:
`--logic_signs v1 --logic_test_signs v2-adds`. If the rules must never raise an alarm on their own, use
`--logic_test_signs v2`.

Please read [history_settings.md](history_settings.md) first: it explains the history and the attack of santos, used
in the examples below.

## The rules of AIT

Two roles come from the history. The **attacker** is the machine that opened the VPN connection, here 10.229.2.216.
The **victim** is the server that received the exploit, here 192.168.104.155.

| Phase | A malicious flow is of this phase if... | Example in santos |
|---|---|---|
| 1, leak | it is a DNS query of more than 150 bytes | 192.168.104.218 → 192.168.104.1, 268 bytes |
| | or a DNS flow without a size, between two machines that already had a leak | 10.229.255.254 → 10.229.2.216, the last copy of the same query |
| 2, recon | it enters the VPN (UDP, port 1194) | 10.229.2.216 → 10.229.0.4 |
| | or its source is scanning: more than 20 machines or 100 connections in a minute | 10.9.0.6 → 172.21.129.0, .130.0, .131.0, ... |
| 3, exploit | after a recon, it sends more than 100 KB to a web server | 10.9.0.6 → 192.168.104.155, 507 KB |
| | or it goes to the victim | the requests that follow |
| 4, cracking | it comes from the victim | 192.168.104.155 → 140.82.121.4, a download |
| | or, after the exploit, it connects to the attacker | 10.229.0.4 → 10.229.2.216, port 16486 |
| | or it goes to the victim, once a cracking was seen | |

If a flow fits several phases, the leak wins, then the latest phase.

`v2-adds` calls these flows attacks whatever the LSTM says:

1. a DNS query of more than 150 bytes between two machines that already had a leak;
2. after the exploit, a TCP connection to the attacker;
3. after the exploit, an answer of more than 400 KB from the victim to the machine that attacked it.

They only work after the LSTM has found the start of the attack. With an empty history, they add nothing.

## The rules of DARPA

The attacker is the outside machine that swept, probed or attacked the network (202.77.162.213). A victim is a machine
that it attacked, such as 172.16.115.20.

| Phase | A malicious flow is of this phase if... |
|---|---|
| 1, sweep | it is ICMP between inside and outside |
| 2, probe | it is a request to sadmind from outside, or, after a probe, an ICMP error that goes out |
| 3, break-in | it is a request to sadmind without an answer (the service was hacked), or telnet after a probe |
| 4, install | it is TCP from a victim to the attacker, a remote shell that goes out, or a connection to a victim from outside |
| 5, DDoS | after the install, it is one of more than 500 connections in a minute with an outside machine |

`v2-adds` calls every flow from or to the attacker an attack.

## Results

The history is made of the model's **own answers**, as in a real network. The numbers are macro F1, mean of 3 seeds.
They come from a script that is not in the repository yet: step 1b of the plan will add it.

"Unseen" is the mean of the 7 AIT scenarios that the networks, trained on santos, never saw. "DMZ" is the DARPA attack
recorded by its second sensor, with networks trained on the first one.

**AIT**

| Training | Test | santos | unseen | False alarms, unseen |
|---|---|---|---|---|
| LSTM alone | LSTM alone | 0.94 ± 0.01 | 0.73 ± 0.02 | 1.27% |
| `v1` | `v1` | 0.92 ± 0.00 | 0.74 ± 0.04 | 1.11% |
| `v1` | `v2` | 0.94 ± 0.01 | 0.81 ± 0.05 | **0.07%** |
| **`v1`** | **`v2-adds`** | **0.94 ± 0.00** | **0.88 ± 0.04** | 0.19% |
| LSTM alone | `v2` | 0.95 ± 0.01 | 0.77 ± 0.03 | 0.07% |
| LSTM alone | `v2-adds` | 0.95 ± 0.01 | 0.85 ± 0.02 | 0.19% |
| `v2` | `v2` | 0.85 ± 0.10 | 0.73 ± 0.08 | 0.52% |
| `v2-adds` | `v2-adds` | 0.95 ± 0.01 | 0.78 ± 0.04 | 0.19% |
| `lstm` with `v2` | `lstm` with `v2` | 0.97 ± 0.02 | 0.61 ± 0.02 | 2.07% |

**AIT, trained on harrison instead of santos** (2 seeds)

| Training | Test | harrison | unseen | False alarms, unseen |
|---|---|---|---|---|
| LSTM alone | LSTM alone | **0.96** | 0.68 | 2.10% |
| `v1` | `v1` | 0.68 | 0.63 | 1.38% |
| `v1` | `v2` | 0.81 | 0.76 | **0.12%** |
| **`v1`** | **`v2-adds`** | 0.83 | **0.83** | 0.22% |
| LSTM alone | `v2-adds` | 0.90 | 0.81 | 0.22% |
| `v2` | `v2` | 0.89 | 0.69 | 0.75% |
| `v2-adds` | `v2-adds` | 0.54 | 0.66 | 0.56% |

**DARPA**

| Training | Test | inside | DMZ |
|---|---|---|---|
| LSTM alone | LSTM alone | 0.83 ± 0.03 | 0.47 ± 0.03 |
| `v2` | `v2` | 0.92 ± 0.00 | 0.87 ± 0.09 |
| `v2` | `v2-adds` | 0.96 ± 0.02 | 0.83 ± 0.14 |
| `v2-adds` | `v2-adds` | 0.90 ± 0.08 | 0.65 ± 0.10 |
| `lstm` with `v2` | `lstm` with `v2` | 0.86 ± 0.02 | 0.60 ± 0.05 |

- **On scenarios never seen they help a lot**: from 0.73 to 0.88 with the networks of santos, from 0.68 to 0.83 with
  those of harrison. The rules describe the attack, not the network.
- **On the scenario of the training they do not**: on santos they change little, on harrison the LSTM alone is better.
  There the difference is about 20 flows. The test has only 19 cracking flows, and the rules also call cracking about 10
  benign flows of the attacked server, after the attack. In one seed they call 10 cracking flows exploit.
- **`v2` is about false alarms, `v2-adds` about missed attacks**: the LSTM misses 11 to 13% of the attack flows of the
  unseen scenarios, and `v2` cannot bring them back.

## Why not train with them

During training the LSTM only learns from the mistakes that reach the final answer:

- **`v2` hides false alarms.** The logic refuses them, so the LSTM is never corrected. On santos it calls about
  10,000 benign test flows malicious, instead of 330 with `v1`. The rules stop nearly all of them, but the few that
  pass enter the history. In two seeds of three, one of them starts the cracking too early, and 17 of the 28 exploit
  flows get the wrong phase.
- **`v2-adds` hides missed attacks.** The rules find the leak, so the LSTM stops learning it: on its own it misses
  39% of the attack flows of santos, instead of 1%.
- **harrison shows the same**: with `v2` the LSTM calls about 14,500 benign flows malicious, instead of 500, and with
  `v2-adds` it misses 28% of the attack flows, instead of 1%.
- **`lstm` with `v2` is the extreme case**: the LSTM calls every flow malicious and leaves the choice to the rules.

**The history of true labels hides this.** With it, which is what the code measures today, training with `v2` looks as
good as testing with it (0.96 and 0.96). That is one more reason for step 1b.

## What each rule brings

AIT, networks trained with `v1`, own answers:

| Test | Macro F1, unseen | False alarms, unseen |
|---|---|---|
| `v1` | 0.742 | 1.11% |
| `v2` | 0.811 | 0.07% |
| `v2`, but any DNS flow can be a leak | 0.813 | 1.03% |
| `v2`, but recon does not need a scan | 0.811 | 0.14% |
| `v2`, without the connections to the attacker | 0.791 | 0.07% |
| `v2`, but a leak needs more than 200 bytes | 0.783 | 0.07% |
| `v2`, adding only the leak | 0.840 | 0.18% |
| `v2`, adding only the connections to the attacker | 0.823 | 0.07% |
| `v2`, adding only the large answers of the victim | 0.836 | 0.07% |
| `v2-adds`: all three | 0.877 | 0.19% |

The size of the DNS query removes nearly all the false alarms. The three additions each help, and together the most.

## Limits

- **The scenarios are unseen for the LSTM, not for the rules.** We looked at all 8 while writing them, and they run the
  same attack script. The limit of 150 bytes was set because the queries of harrison have 151 to 200 bytes. With 200,
  chosen on santos alone, `v2-adds` still gets 0.85.
- **DARPA is weaker evidence.** It is one attack seen by two sensors, both used to write the rules, and the test split
  has only 6 to 10 flows in each of the phases 1 to 4.
- **`v2-adds` is partly a signature detector.** It would miss an attacker who sends small answers or keeps the queries
  short.
- **Some rules need the end of a flow**: the bytes that it sent and received are known only then. This matters for the
  online version (step 8).

## Commands

```bash
# the recommended setting for AIT: trains with v1 (or reuses that run), tests with v2-adds
uv run python -m src.run.train_and_test --dataset ait --data_label_set corrected --model deepchronos_temp_endtoend \
    --data_history network --logic_leak anytime --logic_phase_by signs --logic_signs v1 --logic_test_signs v2-adds \
    --output_study history_settings --train_seed 123 --train_device mps

# DARPA has no v1: it trains with v2
uv run python -m src.run.train_and_test --dataset darpa --model deepchronos_temp_endtoend --data_history network \
    --logic_phase_by signs --logic_signs v2 --logic_test_signs v2-adds --output_study history_settings \
    --train_device mps

# every combination, then reports/history_settings/results.csv (history of true labels)
uv run python -m src.run.history_settings run --jobs 4 --train_device mps
uv run python -m src.run.history_settings summarize
```

The rules are the functions `ait_v2`, `ait_certain`, `darpa_v2` and `darpa_certain` of
[rules.py](../src/models/deepchronos/rules.py), and the files `history*-v2*.pl` in
[programs/](../src/models/deepchronos/programs/README.md). Both give the same answers.
