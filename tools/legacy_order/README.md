# Tie-order references

`src/datasets/reference/<dataset>_<scenario>_tie_order.csv.gz` holds, for the flows whose
order the original pipeline left to its CPU-dependent sorts, their position in each output of
the original pipeline: `all_flows_labeled.csv`, `all_flows_behavioral.csv` and the windows
(see `src/datasets/README.md`, "Order of equal start times"). This folder rebuilds it.

Only needed to add a scenario or to check the existing reference; the datasets package only
reads the reference.

## 1. Inputs

From a build of the scenario (`AITDataset(scenario=...)`), Zeek >= 7.1:

- `interim/flows/<host>_flows.csv` and `raw/netflows/` (the three tstat CSVs);
- a checkout of the original code: `git worktree add ../deepchronos-original paper-original`.

Make a work directory with `flows/` (the flow CSVs, with the host names of the original code:
`inet-firewall` -> `inet_firewall`, `attacker_0` -> `attacker0`) and `netflows/`.

## 2. Original pipeline on x86-64 with AVX2

On an x86-64 machine with AVX2 (or Docker on Apple silicon, which emulates AVX2):

```bash
docker run --rm --platform linux/amd64 -v <work>:/work -v <main>:/main:ro \
    -v $PWD/tools/legacy_order:/tools:ro python:3.10-slim bash -c \
    "pip install -q numpy==2.2.6 pandas==2.3.3 scikit-learn==1.7.2 && \
     python /tools/run_original_pipeline.py --main-src /main --work /work"
```

The simulation period is the one of santos; for another scenario add `--sim-start` and `--sim-end`
(`AITDataset.times`), e.g. `--sim-start '2022-01-15 00:00' --sim-end '2022-01-20 00:00'` for fox.

For santos it prints the counts of `notebooks/data_processing/ait.ipynb`: 599243 flows,
559329 in the simulation period, 352749 after removing duplicates, phases
{0: 333964, 1: 12861, 2: 5670, 3: 26, 4: 228}. With these windows the paper's LSTM checkpoints
reproduce their stored predictions exactly. For fox: 795824 flows, 727096 in the simulation
period, 471234 after removing duplicates, phases {0: 400024, 1: 14678, 2: 56443, 3: 28, 4: 61}.

## 3. Reference

```bash
uv run python -m tools.legacy_order.build_reference --scenario santos \
    --flows <data>/ait/santos/interim/flows --netflows <data>/ait/santos/raw/netflows \
    --original <work>
```

It writes the reference and checks that the steps of the pipeline with it give the rows of
each original output, in order (compared by content): sort, trim and remove duplicates
(`all_flows_labeled.csv`), sort (`all_flows_behavioral.csv`), sort (windows).
