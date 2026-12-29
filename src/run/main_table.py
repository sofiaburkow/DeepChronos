"""
Runs of the paper's main table (LSTM baselines and DeepChronos) and their summary.

    # train: every (dataset, model, seed), `--jobs` runs in parallel
    uv run python -m src.run.main_table run --jobs 4 --train_device mps

    # where each run is: done / running / interrupted at epoch k / not started
    uv run python -m src.run.main_table status

    # summarise: mean/std over seeds, next to the paper's numbers
    uv run python -m src.run.main_table summarize

    # the same three commands with the corrected labels (AIT): other runs, next to the original ones
    uv run python -m src.run.main_table run --data_label_set corrected --jobs 4 --train_device mps

Stopping and continuing, as in MIA_Bench: every run saves a checkpoint after each epoch
(src.utils.checkpoints). Stop the runner with Ctrl-C, `kill <pid>` (the pid is in `status`), or
by shutting down: it kills its runs, each losing at most its current epoch. `run` with the same
options then skips the finished runs and continues the others from their last saved epoch, with
the same batches as if they had never stopped. One runner at a time per
experiment folder (lock <experiment_dir>/main_table.runner.lock); a run is never trained by two
processes (src.run.train_and_test).

Small recurrent models use neither many cores nor a GPU well. On Apple silicon one run on MPS
is about 2x faster than on the CPU, and 4 runs at once on MPS give the best throughput (M3 Pro,
AIT ensemble: about 155 s per epoch each with 4 runs; 5 CPU runs with 2 threads: 400 s each).
On a CPU-only machine use several runs with 2 threads each; on a CUDA machine --train_device cuda --jobs 1.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd

from src.datasets import get_dataset_class
from src.evaluation.report import aggregate_runs
from src.models import DEEPCHRONOS_MODELS, NEURAL_MODELS
from src.run.train_and_test import checkpoint_dir, run_name
from src.utils.checkpoints import load_checkpoint
from src.utils.locks import FileLock
from src.utils.settings import DEFAULT_SCENARIO, DEFAULT_WINDOW, FLAGS, add_option
from src.utils.variables import DEFAULT_EXPERIMENTS_FOLDER, PATH_REPO


DATASETS = ("ait", "darpa")
TABLES = {"lstm_baselines": NEURAL_MODELS, "deepchronos": DEEPCHRONOS_MODELS}  # file in reports/ -> its models
MODELS = NEURAL_MODELS + DEEPCHRONOS_MODELS
SEEDS = (123, 124, 125, 126, 127)
STUDY = "main_table"

# Rows of the paper's tables (reports/ on the main branch) for the same models
PAPER_REPORTS = {"ait": ("aitv2", "santos"), "darpa": ("darpa2000", "s1_inside")}
PAPER_NAMES = {
    "lstm_multiclass": "multiclass_basefeatures_w{w}_fulldata_0.001lr",
    "lstm_ensemble": "ensemble_basefeatures_w{w}_fulldata_0.001lr",
    **{m: m.replace("deepchronos", "{dataset}") + "_base_w{w}_full_0.001lr" for m in DEEPCHRONOS_MODELS},
}


class Run(NamedTuple):
    """One run of a study: its label in the messages, the name and folder of its outputs, its options."""

    label: str
    name: str
    out_dir: Path
    options: list[str]      # of src.run.train_and_test

    @property
    def done(self) -> bool:
        """Whether the run is finished: its metrics, written last, exist."""
        return (self.out_dir / "metrics" / f"{self.name}.json").exists()


def run_dir(experiment_dir: Path, dataset: str, model: str, study: str = STUDY) -> Path:
    """The folder of the runs of a model in a study."""
    return experiment_dir / dataset / DEFAULT_SCENARIO[dataset] / study / model


def runner_lock(experiment_dir: Path) -> FileLock:
    """Held by the runner of the runs in experiment_dir, of any study: one runner at a time there."""
    return FileLock(experiment_dir / f"{STUDY}.runner.lock")


def table_runs(args):
    """
    Every selected run of the table. All the models of a seed come first, so that the partial results
    of a stopped table compare them.
    """
    for dataset, seed, model in product(args.datasets, args.seeds, args.models):
        name = run_name(model, DEFAULT_WINDOW[dataset], seed, label_set=args.label_set, epochs=args.epochs)
        yield Run(f"{dataset}/{name}", name, run_dir(args.experiment_dir, dataset, model),
                  [FLAGS["dataset"], dataset, FLAGS["model"], model, FLAGS["seed"], str(seed),
                   FLAGS["label_set"], args.label_set])


def saved_epoch(out_dir: Path, name: str) -> Optional[int]:
    """Last epoch in the checkpoint of a run, None without a (readable) checkpoint."""
    checkpoint = load_checkpoint(checkpoint_dir(out_dir, name) / "last.pt")
    return int(checkpoint["epoch"]) if checkpoint is not None else None


def stop_run(proc: subprocess.Popen):
    """Kill a run and its children (its process group): SIGTERM, then SIGKILL after 5 s (as MIA_Bench)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue


def run_all(args, runs, study: str = STUDY):
    """Train the `runs` that are not done, args.jobs at a time. Their logs go to logs/<study>/."""
    log_dir = PATH_REPO / "logs" / study
    lock = runner_lock(args.experiment_dir)
    if not lock.try_acquire():
        sys.exit(f"Another runner is running in {args.experiment_dir} ({lock.holder()}): wait for it, or stop it first")

    jobs = []
    for run in runs:
        label = run.label
        if run.done and not args.overwrite:
            print(f"skip {label} (done)")
            continue
        cmd = [sys.executable, "-m", "src.run.train_and_test", *run.options, FLAGS["device"], args.device,
               FLAGS["epochs"], str(args.epochs), FLAGS["experiment_dir"], str(args.experiment_dir)]
        if args.threads:
            cmd += [FLAGS["num_threads"], str(args.threads)]
        if args.overwrite:
            cmd += [FLAGS["overwrite"]]
        elif (epoch := saved_epoch(run.out_dir, run.name)) is not None:
            print(f"continue {label} from epoch {epoch + 1}")
        jobs.append((label, cmd))

    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if args.threads:
        env["OMP_NUM_THREADS"] = str(args.threads)
    # Hard cap on the MPS memory of each run, so that the runs together stay within the RAM. A run
    # needs up to 1.5 GB; the default cap (1.7 x the recommended maximum, about 24 GB on an 18 GB
    # M3 Pro) let leaking runs fill the swap and freeze the machine. Over the cap, a run now stops
    # with an out-of-memory error. The variables are read only by the MPS allocator.
    if "PYTORCH_MPS_HIGH_WATERMARK_RATIO" not in env:
        ratio = f"{0.8 / max(args.jobs, 1):.3f}"
        env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = ratio
        env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = ratio

    # Interrupting the runner (Ctrl-C, SIGTERM) kills its runs, as MIA_Bench's test runner does:
    # each run has its own process group, killed as a whole, and no queued run starts.
    interrupted = threading.Event()
    running: dict[str, subprocess.Popen] = {}

    def launch(job):
        label, cmd = job
        if interrupted.is_set():
            return "not started"
        log_file = log_dir / f"{label.replace('/', '_')}.log"
        print(f"start {label} -> {log_file}", flush=True)
        # Appended, so that the log of a run that was interrupted and continued holds all its epochs
        with open(log_file, "w" if args.overwrite else "a") as log:
            log.write(f"===== {datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(cmd[1:])}\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=PATH_REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            running[label] = proc
            if interrupted.is_set():  # interrupted while it was starting
                stop_run(proc)
            code = proc.wait()
            running.pop(label, None)
        outcome = "done" if code == 0 else "interrupted" if interrupted.is_set() else "failed"
        print(f"{outcome} {label}" + (f" (exit code {code}, see {log_file})" if outcome == "failed" else ""),
              flush=True)
        return outcome

    def on_terminate(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, on_terminate)
    pool = ThreadPoolExecutor(max_workers=args.jobs)
    futures = [pool.submit(launch, job) for job in jobs]
    try:
        while not all(f.done() for f in futures):
            wait(futures, timeout=1.0)  # keeps the main thread free to receive Ctrl-C and SIGTERM
    except KeyboardInterrupt:
        interrupted.set()
        print("\nInterrupted: killing the running runs; each continues from its last saved epoch on the "
              "next `run`.", flush=True)
        for proc in list(running.values()):
            stop_run(proc)
    finally:
        pool.shutdown(wait=True)
        signal.signal(signal.SIGTERM, previous)
        lock.release()

    outcomes = Counter(f.result() for f in futures)
    print("\n" + (", ".join(f"{n} {outcome}" for outcome, n in outcomes.items()) or "Nothing to run"))
    if outcomes["interrupted"] or outcomes["not started"]:
        print("Give the same `run` command (without --output_overwrite) to continue.")
    if outcomes["failed"]:
        sys.exit(1)
    if interrupted.is_set():
        sys.exit(130)


def status(args, runs):
    """Where every run is: done, running, interrupted (with its last saved epoch), or not started."""
    runner = runner_lock(args.experiment_dir)
    print(f"Runner: {'running (' + runner.holder() + ')' if runner.held_elsewhere() else 'not running'}")
    for run in runs:
        epoch = saved_epoch(run.out_dir, run.name)
        saved = f"epoch {epoch}/{args.epochs} saved" if epoch is not None else "no epoch saved yet"
        if run.done:
            state = "done"
        elif FileLock(checkpoint_dir(run.out_dir, run.name) / "run.lock").held_elsewhere():
            state = f"running, {saved}"
        elif epoch is not None:
            state = f"interrupted, {saved}"
        else:
            state = "not started"
        print(f"  {run.label:45s} {state}")


def summarize(args):
    """Write and print the tables of the paper that hold the selected models."""
    for table, models in TABLES.items():
        if selected := [m for m in args.models if m in models]:
            summarize_table(args, table, selected)


def summarize_table(args, name: str, models: list[str]):
    """
    Mean and standard deviation over the finished seeds, in reports/main_table/<name>.csv, next to the
    paper's. With the corrected labels, in <name>_corrected.csv, without the paper's: it has no such runs.
    """
    if args.label_set != "original":
        name += f"_{args.label_set}"
    tables = []
    for dataset in args.datasets:
        runs = {}
        for model in models:
            # Only the runs of the table: the folder also has those with other rules or labels
            pattern = re.compile(run_name(model, DEFAULT_WINDOW[dataset], r"\d+", label_set=args.label_set,
                                          epochs=args.epochs) + r"\.json")
            folder = run_dir(args.experiment_dir, dataset, model) / "metrics"
            files = sorted(f for f in folder.glob("*.json") if pattern.fullmatch(f.name))
            if files:
                runs[model] = [json.loads(f.read_text()) for f in files]
        if not runs:
            continue
        ours = aggregate_runs(runs)
        ours.insert(0, "Dataset", dataset)
        ours.insert(2, "Source", "this code")
        tables.append(ours)
        if args.label_set != "original":
            continue

        original, scenario = PAPER_REPORTS[dataset]
        paper = pd.read_csv(PATH_REPO / "reports" / original / scenario / "logic_study" / "avg_metrics.csv")
        rename = {PAPER_NAMES[m].format(dataset=dataset, w=DEFAULT_WINDOW[dataset]): m for m in runs}
        paper = paper[paper["Model"].isin(rename)].assign(Model=lambda d: d["Model"].map(rename))
        paper.insert(0, "Dataset", dataset)
        paper.insert(2, "Source", "paper")
        tables.append(paper)

    if not tables:
        print(f"{name}: no finished run")
        return
    table = pd.concat(tables, ignore_index=True).sort_values(["Dataset", "Model", "Source"])
    columns = ["Dataset", "Model", "Source", "Runs", "Macro F1", "Macro F1 Std", "False Alarm Rate",
               "Detection Rate", "Causal Rate", "Regression Rate"]
    table = table[[c for c in columns if c in table.columns]]
    out = PATH_REPO / "reports" / STUDY / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))
    print(f"\nSaved {out}")


def add_run_options(parser: argparse.ArgumentParser):
    """The options of a runner: what run_all and status read."""
    parser.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    add_option(parser, "epochs", type=int, default=50, help="passes over the training windows, for every run")
    add_option(parser, "device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    parser.add_argument(FLAGS["num_threads"], dest="threads", type=int, default=None, help="CPU threads per run")
    add_option(parser, "experiment_dir", type=Path, default=DEFAULT_EXPERIMENTS_FOLDER, help="folder of the results")
    add_option(parser, "overwrite", action="store_true", help="run: train every selected run again, from scratch")


def main():
    """Run, show the status of, or summarize the main table (command line)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "status", "summarize"])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS, help="default: all")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS, help="default: all")
    parser.add_argument("--train_seeds", dest="seeds", nargs="+", type=int, default=list(SEEDS),
                        help="one run per seed")
    add_option(parser, "label_set", default="original", choices=["original", "corrected"],
               help="the labels of the paper (default) or the corrected ones, which only AIT has")
    add_run_options(parser)
    args = parser.parse_args()
    args.datasets = [d for d in args.datasets if args.label_set in get_dataset_class(d).LABEL_SETS]
    if args.command == "summarize":
        summarize(args)
    else:
        {"run": run_all, "status": status}[args.command](args, table_runs(args))


if __name__ == "__main__":
    main()
