"""
Train one model on one scenario and evaluate it on the test split.

Neural baselines (paper protocol, src/baselines/lstm.py on the main branch):
    Adam (lr 1e-3), batch 64, class-balanced sampling with replacement, cross-entropy on
    logits, 50 epochs, no validation split / early stopping, model of the last epoch.

DeepChronos (paper protocol, src/deepproblog/train.py):
    Adam (lr 1e-3), batch 64, shuffled windows (no class balancing), -log P(class) of the logic
    program's answer, 50 epochs, model of the last epoch.

    A pretrained model starts from an LSTM trained alone to find the malicious windows (src/deepproblog/pretrain.py):
    here that is the model lstm_detector, trained as the neural baselines, on malicious or not.

Example:
    uv run python -m src.run.train_and_test --dataset ait --model lstm_multiclass --train_seed 123

Outputs, in <experiment_dir>/<dataset>/<scenario>/<study>/<model>/:
    models/<run>.pth, predictions/<run>.npz (flow_idx, y_true, y_pred),
    metrics/<run>.json, configs/<run>.json, history/<run>.json

Stopping and continuing, as in MIA_Bench (src.utils.checkpoints, src.utils.locks): the state
of the run is saved after every epoch in checkpoints/<run>/last.pt, deleted once the outputs are
written. A run that stops (killed, crashed, shut down) loses at most its current epoch: the same
command continues it from its last saved epoch, as if it had never stopped. A finished run (its
metrics exist) is reused, not trained again; --output_overwrite trains it again from scratch. While a
process trains a run it holds checkpoints/<run>/run.lock: another process that needs the run
waits for it, then reuses or continues it. Outputs are written atomically, the metrics last.

With --logic_test_signs a run trains nothing of its own: it takes the network of the same run without
that option, and tests it with another logic (docs/sharper_rules.md).
"""

import argparse
import json
import logging
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.datasets import WindowBatcher, get_dataset_class
from src.evaluation.report import evaluate_predictions
from src.evaluation.temporal import flow_start_times, phase_start_times
from src.models import DEEPCHRONOS_MODELS, DETECTOR, import_model
from src.utils.locks import FileLock, replace_atomically
from src.utils.others import set_seed
from src.utils.settings import PAPER_PRETRAINED_NET, PAPER_SETTINGS, PAPER_TRAINING, TRAINED, get_arguments
from src.utils.trainer import Trainer, get_device


logger = logging.getLogger("train_and_test")
logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")


TRAINING_TAGS = {"learning_rate": "lr", "epochs": "epochs", "batch_size": "batch", "lstm_loss": "lstmloss"}


def run_name(model: str, window_size: int, seed: int, feature_group: str = "base", rules: str = "pl",
             label_set: str = "original", history: str = "label", history_delay: float = 0.0,
             leak: str = "first", phase_by: str = "rules", signs: str = None, test_signs: str = None,
             pretrained_net=None, **training) -> str:
    """
    The name of the outputs of a run. What differs from the runs of the paper is at its end.

    training: learning_rate, epochs, batch_size and lstm_loss; those left out are the paper's (PAPER_TRAINING).
    """
    name = f"{model}_{feature_group}_w{window_size}_seed{seed}"
    if history != "label":
        name += f"_history-{history}"
        if history_delay:
            name += "_known-end" if history_delay == float("inf") else f"_known-{history_delay:g}s"
        if leak != "first":
            name += f"_leak-{leak}"
        if phase_by != "rules":
            name += f"_by-{phase_by}" + (f"-{signs}" if signs else "")
        if test_signs:
            name += f"_test-{test_signs}"
    if pretrained_net is not None and pretrained_net.name not in PAPER_PRETRAINED_NET.values():
        name += f"_net-{pretrained_net.stem}"
    for setting, tag in TRAINING_TAGS.items():
        if training.get(setting, PAPER_TRAINING[setting]) != PAPER_TRAINING[setting]:
            name += f"_{tag}-{training[setting]:g}"
    if rules == "python":
        name += "_pyrules"
    return name if label_set == "original" else f"{name}_{label_set}"


def checkpoint_dir(out_dir, name: str):
    """The folder with the checkpoint and the lock of a run."""
    return out_dir / "checkpoints" / name


# Arguments that define a training: a checkpoint saved with other values is not continued. Device and
# threads may change.
RUN_SETTINGS = ("dataset", "scenario", "window_size", "feature_group", "split_ratio", "split_seed",
                "label_set", "model", "pretrained_net", "rules", *(s for s in PAPER_SETTINGS if s != "test_signs"),
                "batch_size", "learning_rate", "lstm_loss", "seed")


def load_split(args, split: str):
    """The "train" or "test" split of the dataset that the options describe. For the detector, its labels are 0 or 1."""
    cls = get_dataset_class(args.dataset)
    data = cls(
        scenario=args.scenario,
        split=split,
        window_size=args.window_size,
        feature_group=args.feature_group,
        split_ratio=args.split_ratio,
        seed=args.split_seed,
        data_dir=args.data_dir,
        data_mode="deeplog" if args.model in DEEPCHRONOS_MODELS else "torch",
        label_set=args.label_set,
        history=args.history,
        history_delay=args.history_delay,
    )
    if args.model == DETECTOR:
        data.labels = (data.labels > 0).long()
    return data


OUTPUTS = ("models", "predictions", "configs", "history", "metrics")  # metrics last: it marks the run done
SUFFIX = {"models": ".pth", "predictions": ".npz", "configs": ".json", "history": ".json", "metrics": ".json"}


def output_path(out_dir, sub: str, name: str):
    """The file of one output of a run (sub: one of OUTPUTS)."""
    return out_dir / sub / f"{name}{SUFFIX[sub]}"


def main(argv=None):
    """
    Train and test the run that the options describe, or reuse it if it is finished.

    Args:
        argv: list of options; None takes those of the command line.

    Returns:
        The metrics of the run, as saved in metrics/<run>.json.

    Example:
        metrics = main(["--dataset", "ait", "--model", "lstm_multiclass", "--train_seed", "123"])
        metrics["macro_f1"]
    """
    args = get_arguments(argv)
    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    return finish_run(args)


def name_of(args) -> str:
    """The name of the run that the options describe."""
    settings = {setting: getattr(args, setting) for setting in (*PAPER_SETTINGS, *PAPER_TRAINING)}
    return run_name(args.model, args.window_size, args.seed, args.feature_group, args.rules, args.label_set,
                    pretrained_net=args.pretrained_net, **settings)


def finish_run(args) -> dict:
    """Do the run of these options, unless it is finished, and return its metrics. One process at a time does it."""
    device, name = get_device(args.device), name_of(args)
    out_dir = args.experiment_dir / args.dataset / args.scenario / args.study / args.model
    logger.info(f"Run {name} on {device}, outputs in {out_dir}")

    # One process trains a run at a time; another one waits for it, then reuses or continues it
    ckpt_dir = checkpoint_dir(out_dir, name)
    lock = FileLock(ckpt_dir / "run.lock")
    lock.acquire(on_wait=lambda holder: logger.info(
        f"Another process ({holder}) is training {name}: waiting for it to finish"))
    try:
        metrics_path = output_path(out_dir, "metrics", name)
        if metrics_path.exists() and not args.overwrite:
            logger.info(f"Found a finished run of {name} in {out_dir}: reusing it (--output_overwrite trains it again)")
            return json.loads(metrics_path.read_text())
        if args.overwrite:  # train again from scratch: drop the run's outputs and checkpoint
            for sub in reversed(OUTPUTS):
                output_path(out_dir, sub, name).unlink(missing_ok=True)
            (ckpt_dir / "last.pt").unlink(missing_ok=True)
        if args.test_signs:
            metrics = test_with_other_signs(args, device, name, out_dir)
        else:
            metrics = train_and_test(args, device, name, out_dir, ckpt_dir / "last.pt")
    finally:
        lock.release()
    # The run is complete: its checkpoint is no longer needed
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    try:
        ckpt_dir.parent.rmdir()  # checkpoints/, once no run of the model has one
    except OSError:
        pass
    return metrics


def build_model(args, dataset, signs: str = None):
    """The model of the options, with random weights, for the features and the attributes of the dataset."""
    return import_model(args.model, input_dim=dataset.num_features, num_classes=dataset.num_classes,
                        dataset=args.dataset, attribute_names=getattr(dataset, "attribute_names", None),
                        rules=args.rules, history=args.history, leak=args.leak, phase_by=args.phase_by,
                        signs=signs, scenario=args.scenario)


def test_with_other_signs(args, device, name, out_dir) -> dict:
    """
    Test the network of the run without test_signs, trained now if it is not finished, with the logic of test_signs.
    The outputs are those of a trained run, without the weights and the losses: they are in the other run.
    """
    trained = argparse.Namespace(**{**vars(args), "test_signs": None, "overwrite": False})
    finish_run(trained)
    test_set = load_split(args, "test")
    model = build_model(args, test_set, args.test_signs)
    weights = output_path(out_dir, "models", name_of(trained))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    trainer = Trainer(model, None, None, device)
    return test_and_save(args, trainer, test_set, name, out_dir, {"trained_net": str(weights)})


def detector_weights(args) -> Path:
    """
    The weights that a pretrained model starts from: the file of the options or, with "trained", those of the
    lstm_detector with the same data and seed. It is trained now if it is not finished, always as in the paper.
    """
    if args.pretrained_net != TRAINED:
        return args.pretrained_net
    detector = argparse.Namespace(**{**vars(args), **PAPER_SETTINGS, **PAPER_TRAINING, "model": DETECTOR,
                                     "rules": None, "pretrained_net": None, "overwrite": False})
    finish_run(detector)
    folder = args.experiment_dir / args.dataset / args.scenario / args.study / DETECTOR
    return output_path(folder, "models", name_of(detector))


def train_and_test(args, device, name, out_dir, checkpoint) -> dict:
    """Train the model, continuing from the checkpoint if there is one, test it and save its outputs."""
    start_net = detector_weights(args) if args.pretrained_net else None
    # Same order of random draws as the original script: seed, data, sampler, model init
    set_seed(args.seed)
    train_set, test_set = load_split(args, "train"), load_split(args, "test")
    is_deepchronos = args.model in DEEPCHRONOS_MODELS
    train_batches = WindowBatcher(train_set, args.batch_size, device,
                                  sampling="shuffle" if is_deepchronos else "weighted")

    model = build_model(args, train_set, args.signs)
    if start_net:
        model.network.load_state_dict(torch.load(start_net, map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn, batch_loss = torch.nn.CrossEntropyLoss(), None
    if is_deepchronos:
        from src.models.deepchronos import joint_loss, query_loss as loss_fn

        batch_loss = joint_loss(args.lstm_loss) if args.lstm_loss else None  # None: only loss_fn, as in the paper
    trainer = Trainer(model, optimizer, loss_fn, device, batch_loss=batch_loss)

    settings = {k: getattr(args, k) for k in RUN_SETTINGS}
    history = trainer.fit(train_batches, epochs=args.epochs, checkpoint=checkpoint, settings=settings)
    train_time = float(sum(history.epoch_time))  # also over earlier, interrupted parts of the run
    extra = {"train_time_s": train_time, **({"start_net": str(start_net)} if start_net else {})}
    return test_and_save(args, trainer, test_set, name, out_dir, extra, history)


def test_and_save(args, trainer, test_set, name, out_dir, extra: dict, history=None) -> dict:
    """
    Test the model of the trainer and save the outputs of the run; returns the metrics.

    Args:
        extra: what to add to the saved options (configs/<run>.json).
        history: losses and times of the training, saved with the weights. None: this run trained nothing.
    """
    test_batches = WindowBatcher(test_set, args.eval_batch_size, trainer.device, sampling="sequential")
    y_true, y_pred = trainer.predict(test_batches)
    meta = pd.read_pickle(test_set.meta_path)
    times = flow_start_times(meta, args.dataset)
    metrics = evaluate_predictions(
        y_true,
        y_pred,
        times=times.iloc[test_set.flow_idx].reset_index(drop=True),
        # The detector gives no phases, which the metrics on their order need
        phase_starts=phase_start_times(test_set.flow_phases, times) if args.model != DETECTOR else None,
    )
    logger.info(
        f"{name}: macro F1 {metrics['macro_f1']:.4f}  FAR {metrics['false_alarm_rate']:.5f}  "
        f"DR {metrics['detection_rate']:.4f}"
        + "".join(f"  {short} {metrics[rate]:.4f}" for short, rate in (("CVR", "causal_rate"), ("RVR", "regression_rate"))
                  if rate in metrics)
    )

    # Save: each file whole or not at all, and the metrics, which mark the run done, last
    config = {k: str(v) for k, v in vars(args).items()}
    config.update(device=str(trainer.device), torch=torch.__version__, python=platform.python_version(),
                  num_features=test_set.num_features, **extra)
    writers = {
        "models": lambda tmp: torch.save(trainer.model.state_dict(), tmp),
        "predictions": lambda tmp: np.savez_compressed(tmp, flow_idx=test_set.flow_idx, y_true=y_true, y_pred=y_pred),
        "configs": lambda tmp: tmp.write_text(json.dumps(config, indent=2)),
        "history": lambda tmp: tmp.write_text(json.dumps(vars(history), indent=2)),
        "metrics": lambda tmp: tmp.write_text(json.dumps(metrics, indent=2)),
    }
    for sub in OUTPUTS:
        if history is not None or sub not in ("models", "history"):
            replace_atomically(output_path(out_dir, sub, name), writers[sub])
    return metrics


if __name__ == "__main__":
    main()
