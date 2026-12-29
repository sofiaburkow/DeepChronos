"""
Figures of the main table: confusion matrices, and predictions over time (temporal consistency).

    uv run python -m src.run.figures                  # every finished model, seed 123
    uv run python -m src.run.figures --train_seed 125 --datasets ait
    uv run python -m src.run.figures --data_label_set corrected       # the runs on the corrected labels of AIT

Same definitions and style as the paper's figures: the confusion matrix is src/evaluation/plots.py;
the predictions over time are plot_temp_consistency of notebooks/experiments/logic_study.ipynb. A
figure shows one run. Like the notebook's, the figures over time show

    - the true phase, as steps between the first flows of consecutive phases;
    - in green, one correct prediction per class (benign, attack) and time bin, at the bin's start;
    - every causal and regression violation (src/evaluation/temporal.py);
    - the number of wrong predictions (the notebook's "# Total violations") and of violations.

Outputs, in reports/main_table/figures/<dataset>/, or <dataset>_corrected/ for the corrected labels:
<model>_confusion.png, <model>_full_window.png and, for AIT, <model>_zoomed_in.png (the hour of the
attack).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datasets import get_dataset_class
from src.evaluation.plots import plot_confusion_matrix
from src.evaluation.temporal import flow_start_times, phase_start_times, temporal_consistency
from src.models import ALLOWED_MODELS
from src.run.main_table import DATASETS, STUDY, run_dir
from src.run.train_and_test import run_name
from src.utils.settings import DEFAULT_SCENARIO, DEFAULT_WINDOW, add_option
from src.utils.variables import DEFAULT_DATASETS_FOLDER, DEFAULT_EXPERIMENTS_FOLDER, PATH_REPO


# The part of the time axis that the zoomed figures show (attack_start and end of the notebook)
ZOOM = {"ait": (pd.Timestamp("2022-01-17 11:00"), pd.Timestamp("2022-01-17 12:05"))}
# Time bins of the correct predictions in the figures of the whole scenario (4 days, 3 hours)
FULL_WINDOW_BIN = {"ait": "1h", "darpa": "3min"}
TITLES = {
    "lstm_multiclass": "Neural Baseline - Multiclass LSTM",
    "lstm_ensemble": "Neural Baseline - LSTM Ensemble",
    "deepchronos_temp_endtoend": "DeepChronos End-to-End - Temporal Logic",
    "deepchronos_temp_pretrained": "DeepChronos Pretrained - Temporal Logic",
    "deepchronos_temp_context_endtoend": "DeepChronos End-to-End - Temporal and Attack-Phase Logic",
    "deepchronos_temp_context_pretrained": "DeepChronos Pretrained - Temporal and Attack-Phase Logic",
}


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Counts [predicted, actual], the layout of the paper's figures."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (y_pred, y_true), 1)
    return matrix


def load_flows(dataset: str, label_set: str = "original") -> pd.DataFrame:
    """Phase, start and end time of every flow of the scenario, in time order."""
    cls = get_dataset_class(dataset)
    folder = DEFAULT_DATASETS_FOLDER / cls.data_folder / DEFAULT_SCENARIO[dataset]
    meta = pd.read_pickle(folder / "processed" / "flows_meta.pkl")
    flows = pd.DataFrame({"phase": meta[cls.LABEL_SETS[label_set]].to_numpy(), "start": flow_start_times(meta, dataset).to_numpy()})
    if "end_time_dt" in meta:
        flows["end"] = pd.to_datetime(meta["end_time_dt"], errors="coerce").to_numpy()
    return flows


def one_per_bin(times: pd.Series, classes: pd.Series, bin_size: str) -> pd.DataFrame:
    """The class of the first prediction of every time bin, at the start of the bin."""
    first = pd.Series(classes.to_numpy(), index=pd.DatetimeIndex(times)).resample(bin_size).first().dropna()
    return pd.DataFrame({"start": first.index, "y_pred": first.to_numpy()})


def plot_over_time(flows: pd.DataFrame, flow_idx, y_true, y_pred, class_names: list[str], title: str,
                   out_path: Path, bin_size: str, window=None):
    """Predictions of one run over time; `window` = (start, end) shows a part of the time axis."""
    starts = phase_start_times(flows["phase"].to_numpy(), flows["start"])
    tested = flows.iloc[flow_idx].reset_index(drop=True).assign(y_true=y_true, y_pred=y_pred)
    result = temporal_consistency(y_true, y_pred, tested["start"], starts)
    correct = tested[tested["y_true"] == tested["y_pred"]]
    dots = pd.concat([one_per_bin(part["start"], part["y_pred"], bin_size)
                      for part in (correct[correct["y_true"] > 0], correct[correct["y_true"] == 0]) if len(part)])
    causal, regression = tested[result["causal_mask"]], tested[result["regression_mask"]]
    shown = flows
    if window is not None:
        first, last = window
        shown = flows[(flows["start"] >= first) & (flows["end"] <= last)]
        dots = dots[(dots["start"] >= first) & (dots["start"] < last)]
        causal, regression = (d[(d["start"] >= first) & (d["end"] <= last)] for d in (causal, regression))

    fig, ax = plt.subplots(figsize=(14, 5))
    phases = sorted(starts)
    edges = [starts[p] for p in phases] + [flows.loc[flows["phase"] == phases[-1], "start"].max()]
    ax.stairs(values=phases, edges=edges, linewidth=2, color="black", label="True phase")
    ax.fill_between(edges, [*phases, 5], [-0.5] * len(edges), step="post", color="gray", alpha=0.2)
    ax.scatter(dots["start"], dots["y_pred"], s=25, marker="o", color="green", alpha=0.5, label="Correct predictions")
    ax.scatter(causal["start"], causal["y_pred"], s=90, marker="X", color="red", alpha=0.9, label="Causal violations")
    ax.scatter(regression["start"], regression["y_pred"], s=90, marker="X", color="orange", alpha=0.9,
               label="Regression violations")
    ax.set_ylim(-0.5, 7)
    ax.set_xlim(shown["start"].min(), shown["start"].max())
    ax.set_xlabel("Time")
    ax.set_ylabel("Phase")
    ax.set_title(title, fontsize=16)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.grid(alpha=0.2)
    ax.text(0.02, 0.95, f"# Wrong predictions: {result['num_wrong']}\n# Causal violations: {result['num_causal']}\n"
                        f"# Regression violations: {result['num_regression']}\n",
            transform=ax.transAxes, fontsize=12, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right", prop={"size": 12})
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_run(dataset: str, flows: pd.DataFrame, flow_idx, y_true, y_pred, title: str, prefix: Path):
    """The figures of one run, saved as <prefix>_<figure>.png."""
    num_phases = get_dataset_class(dataset).num_attack_phases
    names = ["benign"] + [f"phase{p}" for p in range(1, num_phases + 1)]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(confusion_matrix(y_true, y_pred, len(names)), names, f"{prefix}_confusion.png")
    plot_over_time(flows, flow_idx, y_true, y_pred, names, title, Path(f"{prefix}_full_window.png"),
                   FULL_WINDOW_BIN[dataset])
    if dataset in ZOOM:
        plot_over_time(flows, flow_idx, y_true, y_pred, names, title, Path(f"{prefix}_zoomed_in.png"), "1min",
                       window=ZOOM[dataset])


def main():
    """Draw the figures of the selected datasets and models (command line)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS, help="default: all")
    parser.add_argument("--models", nargs="+", default=list(ALLOWED_MODELS), choices=ALLOWED_MODELS,
                        help="default: all")
    add_option(parser, "seed", type=int, default=123, help="the runs with this seed are drawn")
    add_option(parser, "label_set", default="original", choices=["original", "corrected"], help="labels of the runs")
    add_option(parser, "experiment_dir", type=Path, default=DEFAULT_EXPERIMENTS_FOLDER, help="folder of the results")
    parser.add_argument("--output_figures", dest="out_dir", type=Path, help="folder of the figures",
                        default=PATH_REPO / "reports" / STUDY / "figures")
    args = parser.parse_args()
    for dataset in args.datasets:
        if args.label_set not in get_dataset_class(dataset).LABEL_SETS:
            continue
        flows = load_flows(dataset, args.label_set)
        folder = dataset if args.label_set == "original" else f"{dataset}_{args.label_set}"
        for model in args.models:
            name = run_name(model, DEFAULT_WINDOW[dataset], args.seed, label_set=args.label_set)
            path = run_dir(args.experiment_dir, dataset, model) / "predictions" / f"{name}.npz"
            if not path.exists():
                print(f"skip {dataset}/{name} (not finished)")
                continue
            run = np.load(path)
            draw_run(dataset, flows, run["flow_idx"], run["y_true"], run["y_pred"], TITLES[model],
                     args.out_dir / folder / model)


if __name__ == "__main__":
    main()
