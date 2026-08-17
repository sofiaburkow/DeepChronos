# DeepChronos: Temporal Neuro-Symbolic Reasoning for Multi-Step Attack Detection

DeepChronos is a neuro-symbolic Network Intrusion Detection System (NIDS) for detecting multi-step attacks (MSAs) from network-flow data.

DeepChronos combines a neural flow classifier with probabilistic symbolic reasoning to incorporate knowledge about attack progression directly into the detection process. In particular, it reasons over:

- Neural evidence from network-flow behavior
- Temporal prerequisites between attack phases
- Phase-specific attack knowledge

This allows DeepChronos to detect attack phases while considering the evolving context of an ongoing multi-step attack, rather than treating individual flows independently.


## Installation

### Prerequisites

- Python 3.10
- `uv` (Python project manager)
- SWI-Prolog (required by DeepProbLog)

Install `uv`:

```bash
pip install uv
```

Install SWI-Prolog (on Ubuntu):

```bash
sudo apt update
sudo apt install swi-prolog
```

Ensure `uv` can find `swipl` in your PATH:

```bash
uv run which swipl
```

### Setup

```bash
# Clone the repository
git clone <ANONYMOUS_REPOSITORY_URL> 
cd DeepChronos

# Initialize the project environment (uv automatically creates a .venv)
uv install

# Pin Python version for reproducibility
uv python pin 3.10

# Sync dependencies and prepare environment
uv sync
```

## Datasets

DeepChronos is evaluated on two publicly available multi-step attack datasets:

- **DARPA 2000**
- **AIT Log Data Set V2 (AIT-LDS V2)**

The datasets contain network traffic captures and attack-phase annotations.

See:

→ data/datasets.md

for dataset information.

### Data Preprocessing

The preprocessing pipeline transforms raw PCAP traffic into the flow-level representation used by DeepChronos.

Full preprocessing instructions are provided in:
→ data/raw/<dataset_name>/README.md

## Running Experiments

Instructions for running experiments are provided in:

→ src/deepproblog/README.md

Experimental results are stored in the `experiments/` directory.

