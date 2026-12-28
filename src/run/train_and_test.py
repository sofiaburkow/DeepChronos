"""
Train one model on one scenario and evaluate it on the test split.

Neural baselines (paper protocol, src/baselines/lstm.py on the main branch):
    Adam (lr 1e-3), batch 64, class-balanced sampling with replacement, cross-entropy on
    logits, 50 epochs, no validation split / early stopping, model of the last epoch.

DeepChronos (paper protocol, src/deepproblog/train.py):
    Adam (lr 1e-3), batch 64, shuffled windows (no class balancing), -log P(class) of the logic
    program's answer, 50 epochs, model of the last epoch.

Example:
    uv run python -m src.run.train_and_test --dataset ait --model lstm_multiclass --seed 123

Outputs, in <experiment_dir>/<dataset>/<scenario>/<study>/<model>/:
    models/<run>.pth, predictions/<run>.npz (flow_idx, y_true, y_pred),
    metrics/<run>.json, configs/<run>.json, history/<run>.json

Stopping and continuing, as in MIA_Bench (src.utils.checkpoints, src.utils.locks): the state
of the run is saved after every epoch in checkpoints/<run>/last.pt, deleted once the outputs are
written. A run that stops (killed, crashed, shut down) loses at most its current epoch: the same
command continues it from its last saved epoch, as if it had never stopped. A finished run (its
metrics exist) is reused, not trained again; --overwrite trains it again from scratch. While a
process trains a run it holds checkpoints/<run>/run.lock: another process that needs the run
waits for it, then reuses or continues it. Outputs are written atomically, the metrics last.
"""

import json
import logging
import platform
import shutil

import numpy as np
import pandas as pd
import torch

from src.datasets import WindowBatcher, get_dataset_class
from src.evaluation.report import evaluate_predictions
from src.evaluation.temporal import flow_start_times, phase_start_times
from src.models import DEEPCHRONOS_MODELS, import_model
from src.utils.locks import FileLock, replace_atomically
from src.utils.others import set_seed
from src.utils.settings import get_arguments
from src.utils.trainer import Trainer, get_device


logger = logging.getLogger("train_and_test")
logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")


def run_name(model: str, window_size: int, seed: int, feature_group: str = "base", rules: str = "pl",
             label_set: str = "original") -> str:
    """The name of the outputs of a run. What differs from the runs of the paper is at its end."""
    name = f"{model}_{feature_group}_w{window_size}_seed{seed}"
    if rules == "python":
        name += "_pyrules"
    return name if label_set == "original" else f"{name}_{label_set}"


def checkpoint_dir(out_dir, name: str):
    return out_dir / "checkpoints" / name


# Arguments that define a run: a checkpoint saved with other values is not continued. The
# number of epochs may grow (no schedule depends on it); device and threads may change.
RUN_SETTINGS = ("dataset", "scenario", "window_size", "feature_group", "split_ratio", "split_seed",
                "label_set", "model", "pretrained_net", "rules", "batch_size", "learning_rate", "seed")


def load_split(args, split: str):
    cls = get_dataset_class(args.dataset)
    return cls(
        scenario=args.scenario,
        split=split,
        window_size=args.window_size,
        feature_group=args.feature_group,
        split_ratio=args.split_ratio,
        seed=args.split_seed,
        data_dir=args.data_dir,
        data_mode="deeplog" if args.model in DEEPCHRONOS_MODELS else "torch",
        label_set=args.label_set,
    )


OUTPUTS = ("models", "predictions", "configs", "history", "metrics")  # metrics last: it marks the run done
SUFFIX = {"models": ".pth", "predictions": ".npz", "configs": ".json", "history": ".json", "metrics": ".json"}


def output_path(out_dir, sub: str, name: str):
    return out_dir / sub / f"{name}{SUFFIX[sub]}"


def main(argv=None):
    args = get_arguments(argv)
    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    device = get_device(args.device)
    name = run_name(args.model, args.window_size, args.seed, args.feature_group, args.rules, args.label_set)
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
            logger.info(f"Found a finished run of {name} in {out_dir}: reusing it (--overwrite trains it again)")
            return json.loads(metrics_path.read_text())
        if args.overwrite:  # train again from scratch: drop the run's outputs and checkpoint
            for sub in reversed(OUTPUTS):
                output_path(out_dir, sub, name).unlink(missing_ok=True)
            (ckpt_dir / "last.pt").unlink(missing_ok=True)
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


def train_and_test(args, device, name, out_dir, checkpoint):
    # Same order of random draws as the original script: seed, data, sampler, model init
    set_seed(args.seed)
    train_set, test_set = load_split(args, "train"), load_split(args, "test")
    is_deepchronos = args.model in DEEPCHRONOS_MODELS
    train_batches = WindowBatcher(train_set, args.batch_size, device,
                                  sampling="shuffle" if is_deepchronos else "weighted")
    test_batches = WindowBatcher(test_set, args.eval_batch_size, device, sampling="sequential")

    model = import_model(args.model, input_dim=train_set.num_features, num_classes=train_set.num_classes,
                         dataset=args.dataset, attribute_names=getattr(train_set, "attribute_names", None),
                         rules=args.rules)
    if args.pretrained_net:
        model.network.load_state_dict(torch.load(args.pretrained_net, map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    if is_deepchronos:
        from src.models.deepchronos import query_loss as loss_fn
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    trainer = Trainer(model, optimizer, loss_fn, device)

    settings = {k: getattr(args, k) for k in RUN_SETTINGS}
    history = trainer.fit(train_batches, epochs=args.epochs, checkpoint=checkpoint, settings=settings)
    train_time = float(sum(history.epoch_time))  # also over earlier, interrupted parts of the run

    y_true, y_pred = trainer.predict(test_batches)
    meta = pd.read_pickle(test_set.meta_path)
    times = flow_start_times(meta, args.dataset)
    metrics = evaluate_predictions(
        y_true,
        y_pred,
        times=times.iloc[test_set.flow_idx].reset_index(drop=True),
        phase_starts=phase_start_times(test_set.flow_phases, times),
    )
    logger.info(
        f"{name}: macro F1 {metrics['macro_f1']:.4f}  FAR {metrics['false_alarm_rate']:.5f}  "
        f"DR {metrics['detection_rate']:.4f}  CVR {metrics['causal_rate']:.4f}  RVR {metrics['regression_rate']:.4f}"
    )

    # Save: each file whole or not at all, and the metrics, which mark the run done, last
    config = {k: str(v) for k, v in vars(args).items()}
    config.update(device=str(device), torch=torch.__version__, python=platform.python_version(),
                  train_time_s=train_time, num_features=train_set.num_features)
    writers = {
        "models": lambda tmp: torch.save(model.state_dict(), tmp),
        "predictions": lambda tmp: np.savez_compressed(tmp, flow_idx=test_set.flow_idx, y_true=y_true, y_pred=y_pred),
        "configs": lambda tmp: tmp.write_text(json.dumps(config, indent=2)),
        "history": lambda tmp: tmp.write_text(json.dumps(vars(history), indent=2)),
        "metrics": lambda tmp: tmp.write_text(json.dumps(metrics, indent=2)),
    }
    for sub in OUTPUTS:
        replace_atomically(output_path(out_dir, sub, name), writers[sub])
    return metrics


if __name__ == "__main__":
    main()
