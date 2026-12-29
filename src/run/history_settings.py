"""
Comparison of the settings of the attack history (docs/history_settings.md): history, history_delay, leak,
phase_by, signs and test_signs of the deepchronos models, one at a time and together.

    uv run python -m src.run.history_settings run --jobs 4 --train_device mps
    uv run python -m src.run.history_settings status
    uv run python -m src.run.history_settings summarize       # reports/history_settings/results.csv

AIT uses the corrected labels: with the original ones the attacker's connection to the VPN is benign, so nothing
links its two addresses. The rows with the paper's flags (history "label") are runs of the main table
and stay in its folder; the others are in experiments/<dataset>/<scenario>/history_settings/. Runs
stop and continue as those of the main table (src/run/main_table.py).
"""

import argparse
import json
from itertools import product
from typing import NamedTuple

import pandas as pd

from src.evaluation.report import aggregate_runs
from src.models import DEEPCHRONOS_MODELS
from src.run.main_table import DATASETS, STUDY as MAIN_TABLE, Run, add_run_options, run_all, run_dir, status
from src.run.train_and_test import run_name
from src.utils.settings import DEFAULT_WINDOW, FLAGS, PAPER_SETTINGS
from src.utils.variables import PATH_REPO


STUDY = "history_settings"
LABELS = {"ait": "corrected", "darpa": "original"}
SEEDS = (123, 124, 125)
END = float("inf")
T, TR = "deepchronos_temp_endtoend", "deepchronos_temp_context_endtoend"


class Row(NamedTuple):
    """A row of the comparison: a model and the settings that differ from the paper's."""

    dataset: str
    model: str
    changes: dict = {}

    @property
    def settings(self) -> dict:
        """All the settings of the row: the paper's, with its changes."""
        return {**PAPER_SETTINGS, **self.changes}

    @property
    def study(self) -> str:
        """The study that holds its runs: rows without changes are runs of the main table."""
        return STUDY if self.changes else MAIN_TABLE


SIGNS, LSTM = {"phase_by": "signs", "signs": "v1"}, {"phase_by": "lstm"}
ROWS = [
    # References: the paper's flags, and no logic at all
    Row("ait", TR), Row("ait", T), Row("ait", "lstm_multiclass"),
    # 1. Whose history
    Row("ait", TR, {"history": "address"}),
    Row("ait", TR, {"history": "linked"}),
    Row("ait", TR, {"history": "network"}),
    # 2. When a flow enters the history (at once in all the others)
    Row("ait", TR, {"history": "linked", "history_delay": 10.0}),
    Row("ait", TR, {"history": "linked", "history_delay": END}),
    # 3. The leak apart (first in the ones above)
    Row("ait", TR, {"history": "linked", "leak": "anytime"}),
    Row("ait", TR, {"history": "network", "leak": "anytime"}),
    # 4. What chooses the phase (the rules in the ones above)
    Row("ait", TR, {"history": "network", **SIGNS}),
    Row("ait", TR, {"history": "network", **LSTM}),
    # Together: the leak apart, and no rules on ports and protocols (T)
    Row("ait", T, {"history": "network", "leak": "anytime"}),
    Row("ait", T, {"history": "network", "leak": "anytime", **SIGNS}),
    Row("ait", T, {"history": "network", "leak": "anytime", **LSTM}),
    # ... and whose history again, with the leak apart and the signs
    Row("ait", T, {"history": "address", "leak": "anytime", **SIGNS}),
    Row("ait", T, {"history": "linked", "leak": "anytime", **SIGNS}),
    # The sharper signs, for every flow of a phase (docs/sharper_rules.md)
    Row("ait", T, {"history": "network", "leak": "anytime", "phase_by": "signs", "signs": "v2"}),
    Row("ait", T, {"history": "network", "leak": "anytime", "phase_by": "signs", "signs": "v2-adds"}),
    Row("ait", T, {"history": "network", "leak": "anytime", "phase_by": "lstm", "signs": "v2"}),
    # ... only at test, with the networks trained above
    Row("ait", T, {"history": "network", "leak": "anytime", **SIGNS, "test_signs": "v2"}),
    Row("ait", T, {"history": "network", "leak": "anytime", **SIGNS, "test_signs": "v2-adds"}),
    Row("ait", T, {"history": "network", "leak": "anytime", **LSTM, "test_signs": "v2"}),
    # DARPA has no leak
    Row("darpa", TR), Row("darpa", "lstm_multiclass"),
    Row("darpa", TR, {"history": "address"}),
    Row("darpa", TR, {"history": "linked"}),
    Row("darpa", TR, {"history": "network"}),
    Row("darpa", TR, {"history": "network", "history_delay": END}),
    Row("darpa", TR, {"history": "network", **LSTM}),
    Row("darpa", T, {"history": "network", "phase_by": "signs", "signs": "v2"}),
    Row("darpa", T, {"history": "network", "phase_by": "signs", "signs": "v2-adds"}),
    Row("darpa", T, {"history": "network", "phase_by": "lstm", "signs": "v2"}),
    Row("darpa", T, {"history": "network", "phase_by": "signs", "signs": "v2", "test_signs": "v2-adds"}),
]


def study_run(row: Row, seed: int, experiment_dir, epochs: int = 50) -> Run:
    """The run of a row with one seed: its name, its folder and the options that train it."""
    label_set = LABELS[row.dataset]
    name = run_name(row.model, DEFAULT_WINDOW[row.dataset], seed, label_set=label_set, epochs=epochs, **row.settings)
    options = [FLAGS["dataset"], row.dataset, FLAGS["model"], row.model, FLAGS["seed"], str(seed),
               FLAGS["label_set"], label_set, FLAGS["study"], row.study]
    for setting, value in row.changes.items():
        options += [FLAGS[setting], "end" if value == END else str(value)]
    return Run(f"{row.dataset}/{name}", name, run_dir(experiment_dir, row.dataset, row.model, row.study), options)


def study_runs(args):
    """All the rows of a seed first, so that the partial results of a stopped study compare them."""
    for seed, row in product(args.seeds, ROWS):
        if row.dataset in args.datasets:
            yield study_run(row, seed, args.experiment_dir, args.epochs)


def summarize(args):
    """Mean over the finished seeds: the metrics of the main table and the recall of every phase."""
    tables = []
    for number, row in enumerate(ROWS):
        runs = [r for r in (study_run(row, seed, args.experiment_dir, args.epochs) for seed in args.seeds) if r.done]
        if row.dataset not in args.datasets or not runs:
            continue
        metrics = [json.loads((r.out_dir / "metrics" / f"{r.name}.json").read_text()) for r in runs]
        table = aggregate_runs({row.model: metrics})
        logic = {T: "T", TR: "T+R"}.get(row.model, "none")
        settings = row.settings if row.model in DEEPCHRONOS_MODELS else dict.fromkeys(PAPER_SETTINGS, "")
        for position, (column, value) in enumerate({
            "Dataset": row.dataset, "Logic": logic, "History": settings["history"],
            "Known after": "end" if settings["history_delay"] == END else settings["history_delay"],
            "Leak": settings["leak"] if row.dataset == "ait" else "", "Phase by": settings["phase_by"],
            "Signs": settings["signs"] or "", "Test signs": settings["test_signs"] or settings["signs"] or "",
        }.items()):
            table.insert(position, column, value)
        for phase in (c for c in metrics[0]["classes"] if c != "benign"):
            table[f"Recall {phase}"] = sum(m["per_class"][phase]["recall"] for m in metrics) / len(metrics)
        tables.append(table)
    if not tables:
        print("No finished run")
        return
    table = pd.concat(tables, ignore_index=True)
    table = table[[c for c in table.columns if c in ("Dataset", "Logic", "History", "Known after", "Leak", "Phase by",
                                                     "Signs", "Test signs", "Runs", "Macro F1", "Macro F1 Std",
                                                     "False Alarm Rate", "Detection Rate") or c.startswith("Recall")]]
    out = PATH_REPO / "reports" / STUDY / "results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))
    print(f"\nSaved {out}")


def main():
    """Run, show the status of, or summarize the comparison (command line)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "status", "summarize"])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS, help="default: all")
    parser.add_argument("--train_seeds", dest="seeds", nargs="+", type=int, default=list(SEEDS),
                        help="one run per seed and row")
    add_run_options(parser)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args)
    elif args.command == "run":
        run_all(args, study_runs(args), study=STUDY)
    else:
        status(args, study_runs(args))


if __name__ == "__main__":
    main()
