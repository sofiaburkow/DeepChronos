"""
The options of src.run.train_and_test, by family (docs/options.md explains them one by one).

    --dataset, --data_*    the data: which flows and labels the model sees, and what it is told about their past
    --model, --model_*     the network, and whether it has logic
    --logic_*              the logic of DeepChronos: how it turns flags and LSTM into a phase
    --train_*              the training
    --output_*             where the results go

The family is part of the name on the command line only: in the code, `--logic_leak` is `args.leak` (FLAGS).

    args = get_arguments(["--dataset", "ait", "--model", "deepchronos_temp_endtoend", "--data_history", "network"])
    args.scenario, args.history, args.leak      # "santos", "network", "first"
"""

import argparse
from pathlib import Path

from src.models import ALLOWED_MODELS, DEEPCHRONOS_MODELS
from .variables import DEFAULT_DATASETS_FOLDER, DEFAULT_EXPERIMENTS_FOLDER, DEFAULT_PRETRAINED_FOLDER


# Main-table configuration of the paper (window sizes selected by the ablation study)
DEFAULT_SCENARIO = {"ait": "santos", "darpa": "s1_inside"}
DEFAULT_WINDOW = {"ait": 100, "darpa": 10}
# How the paper trains every model
PAPER_TRAINING = {"learning_rate": 1e-3, "epochs": 50, "batch_size": 64, "lstm_loss": 0.0}
# Detector of malicious windows that the paper's pretrained models start from (src/deepproblog/pretrain.py)
PAPER_PRETRAINED_NET = {
    "ait": "ait_santos_w100.pth",
    "darpa": "darpa_s1_inside_w10.pth",
}
TRAINED = Path("trained")  # --model_pretrained_net trained: the detector of this code, not a file


# Settings of the attack history (data) and of the logic (model) of DeepChronos, with the values of the paper
PAPER_SETTINGS = {"history": "label", "history_delay": 0.0, "leak": "first", "phase_by": "rules", "signs": None,
                  "test_signs": None}


# Name of every setting in the code -> its option on the command line
FLAGS = {
    # data: flows and labels
    "dataset": "--dataset",
    "data_dir": "--data_dir",
    "scenario": "--data_scenario",
    "window_size": "--data_window_size",
    "feature_group": "--data_feature_group",
    "split_ratio": "--data_split_ratio",
    "split_seed": "--data_split_seed",
    "label_set": "--data_label_set",
    # data: attack history
    "history": "--data_history",
    "history_delay": "--data_history_delay",
    # model
    "model": "--model",
    "pretrained_net": "--model_pretrained_net",
    # logic of DeepChronos
    "rules": "--logic_rules",
    "leak": "--logic_leak",
    "phase_by": "--logic_phase_by",
    "signs": "--logic_signs",
    "test_signs": "--logic_test_signs",
    # training
    "batch_size": "--train_batch_size",
    "eval_batch_size": "--train_eval_batch_size",
    "learning_rate": "--train_learning_rate",
    "epochs": "--train_epochs",
    "lstm_loss": "--train_lstm_loss",
    "seed": "--train_seed",
    "device": "--train_device",
    "num_threads": "--train_num_threads",
    # outputs
    "experiment_dir": "--output_dir",
    "study": "--output_study",
    "overwrite": "--output_overwrite",
}


def add_option(parser, name: str, **kwargs):
    """Add the option of a setting to a parser or to one of its groups; kwargs as in argparse's add_argument."""
    parser.add_argument(FLAGS[name], dest=name, **kwargs)


def seconds(value: str) -> float:
    """A number of seconds, or "end" for no limit."""
    number = float("inf") if value == "end" else float(value)
    if not number >= 0:
        raise ValueError(f"{value} is less than 0")
    return number


def weight(value: str) -> float:
    """A number that is not negative."""
    number = float(value)
    if not 0 <= number < float("inf"):
        raise ValueError(f"{value} is not a weight")
    return number


def build_parser() -> argparse.ArgumentParser:
    """The parser of src.run.train_and_test, with one group of options per family."""
    parser = argparse.ArgumentParser(description="Train and test one model on one dataset scenario.")
    data = parser.add_argument_group("data: flows and labels")
    add_option(data, "data_dir", type=Path, default=DEFAULT_DATASETS_FOLDER,
               help="folder of the datasets, built there at the first use (default: data/, or $DEEPCHRONOS_DATA_DIR)")
    add_option(data, "dataset", default="ait", choices=["ait", "darpa"],
               help="ait: AIT-LDS V2 (default), darpa: DARPA 2000 LLDOS 1.0")
    add_option(data, "scenario", default=None,
               help="recording of the dataset, default: santos (ait), s1_inside (darpa)")
    add_option(data, "window_size", type=int, default=None,
               help="flows that the LSTM sees at once, default: 100 (ait), 10 (darpa)")
    add_option(data, "feature_group", default="base", choices=["flowonly", "base", "portaware"],
               help="what the LSTM knows of a flow: its own fields (flowonly), also counts over the last 60 s (base, "
                    "default), also the ports (portaware)")
    add_option(data, "split_ratio", type=float, default=0.7, help="part of the windows used for training")
    add_option(data, "split_seed", type=int, default=123, help="seed of the train/test split")
    add_option(data, "label_set", default="original", choices=["original", "corrected"],
               help="labels to train and test on: those of the paper (default) or, for ait, the corrected "
                    "ones (src/datasets/preprocess/corrected_labels.py)")
    history = parser.add_argument_group(
        "data: attack history", "the phases seen before a flow (its flags), which the logic of DeepChronos receives. "
                                "The flows and their labels stay the same")
    add_option(history, "history", default="label", choices=["label", "address", "linked", "network"],
               help="phases seen before a flow: from its own label (default, the paper), or from the earlier "
                    "attack flows of its addresses, of the addresses linked to them, or of the whole network")
    add_option(history, "history_delay", type=seconds, default=0.0, metavar="{0,SECONDS,end}",
               help="when an attack flow enters the history: at its start (0, default), after some seconds, "
                    "or at its end")
    model = parser.add_argument_group("model")
    add_option(model, "model", default="lstm_multiclass", choices=list(ALLOWED_MODELS),
               help="an LSTM alone, or deepchronos_<logic>_<training> (see README.md). lstm_detector only tells "
                    "malicious from benign: it is the start of the deepchronos_*_pretrained models")
    add_option(model, "pretrained_net", type=Path, default=None, metavar="{trained,FILE}",
               help="initial weights of the LSTM of the deepchronos_*_pretrained models, a detector of "
                    "malicious windows. Default: the one of the paper's runs, in pretrained/. trained: the "
                    "lstm_detector with the same data and seed, trained first as in the paper if it does not exist")
    logic = parser.add_argument_group(
        "model: logic of DeepChronos", "how the logic turns the flags and the verdict of the LSTM into a phase. "
                                       "The data stay the same")
    add_option(logic, "rules", default=None, choices=["pl", "python"],
               help="where the logic of the deepchronos models is written: the .pl programs (default) or "
                    "src/models/deepchronos/rules.py, with the same answers")
    add_option(logic, "leak", default="first", choices=["first", "anytime"],
               help="ait: the leak is the first phase of the attack (default), or can come at any time")
    add_option(logic, "phase_by", default="rules", choices=["rules", "signs", "lstm"],
               help="what chooses the phase of an attack flow: the rules of the phases (default), a set of signs, "
                    "or the LSTM, which then scores every phase")
    add_option(logic, "signs", default=None,
               help="the set of signs (src/models/deepchronos/rules.py). v1 (ait, its default): what the first flow of "
                    "a phase looks like. v2 (darpa's default): what every flow of a phase looks like, the others are "
                    "benign; also with phase_by lstm. v2-adds: as v2, and the most typical flows are attacks even if "
                    "the LSTM says benign")
    add_option(logic, "test_signs", default=None,
               help="another set of signs for the test only (default: the same as in training). The network is the one "
                    "of the run without this option, trained first if it does not exist yet")
    training = parser.add_argument_group("training")
    add_option(training, "batch_size", type=int, default=PAPER_TRAINING["batch_size"], help="windows per training step")
    add_option(training, "eval_batch_size", type=int, default=1024,
               help="batch size of the test predictions; it does not change them, only the memory "
                    "(AIT ensemble on MPS: 1.45 GB with 1024, 2.9 GB with 4096, at the same speed)")
    add_option(training, "learning_rate", type=float, default=PAPER_TRAINING["learning_rate"],
               help="of the Adam optimizer")
    add_option(training, "epochs", type=int, default=PAPER_TRAINING["epochs"], help="passes over the training windows")
    add_option(training, "lstm_loss", type=weight, default=PAPER_TRAINING["lstm_loss"], metavar="WEIGHT",
               help="deepchronos: weight of the error of the LSTM's own answer, added to the error of the answer after "
                    "the logic. Default: 0, only the answer after the logic counts, as in the paper")
    add_option(training, "seed", type=int, default=123, help="seed of model init and sampling")
    add_option(training, "device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    add_option(training, "num_threads", type=int, default=None, help="CPU threads used by torch")
    outputs = parser.add_argument_group("outputs")
    add_option(outputs, "experiment_dir", type=Path, default=DEFAULT_EXPERIMENTS_FOLDER,
               help="folder of the results: <dir>/<dataset>/<scenario>/<study>/<model>/ (default: experiments/)")
    add_option(outputs, "study", default="main_table", help="name of the group of runs, a folder of the results")
    add_option(outputs, "overwrite", action="store_true",
               help="discard the results and the checkpoint of this run, and train from scratch (with "
                    "--logic_test_signs: test again, without training)")
    return parser


def get_arguments(argv=None) -> argparse.Namespace:
    """
    Read the options (default: those of the command line), fill the defaults that depend on the dataset, and
    stop with a message when two options do not go together.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.label_set == "corrected" and args.dataset != "ait":
        parser.error(f"{FLAGS['label_set']} corrected is only for ait, not {args.dataset}")
    args.scenario = args.scenario or DEFAULT_SCENARIO[args.dataset]
    args.window_size = args.window_size or DEFAULT_WINDOW[args.dataset]
    changed = [FLAGS[name] for name, paper in PAPER_SETTINGS.items() if getattr(args, name) != paper]
    if args.model.startswith("deepchronos_"):
        if changed and args.history == "label":
            parser.error(f"{', '.join(changed)}: needs {FLAGS['history']} address, linked or network")
        args.rules = args.rules or "pl"
        if args.phase_by == "lstm" and args.model.endswith("_pretrained"):
            parser.error(f"{FLAGS['phase_by']} lstm has no pretrained detector: it scores the phases, not malicious")
        from src.models.deepchronos.rules import SIGNS, check_settings  # it loads DeepLog, an LSTM does not need it

        if args.phase_by == "signs":
            args.signs = args.signs or SIGNS[args.dataset][0]
        if args.test_signs and args.phase_by == "rules":
            parser.error(f"{FLAGS['test_signs']}: needs {FLAGS['phase_by']} signs or lstm")
        if args.test_signs == args.signs:       # nothing changes at test
            args.test_signs = None
        try:
            logic = "temp_context" if "_context_" in args.model else "temp"
            for signs in [args.signs] + [args.test_signs] * bool(args.test_signs):
                check_settings(args.dataset, args.history, args.leak, args.phase_by, signs, logic)
        except ValueError as error:
            parser.error(f"{', '.join(changed)}: {error}")
    elif args.rules or changed:
        parser.error(f"{', '.join([FLAGS['rules']] * bool(args.rules) + changed)}: only for the deepchronos models, "
                     f"not {args.model}")
    if args.lstm_loss and args.model not in DEEPCHRONOS_MODELS:
        parser.error(f"{FLAGS['lstm_loss']} is only for the deepchronos models, not {args.model}")
    if args.model.endswith("_pretrained"):
        args.pretrained_net = args.pretrained_net or DEFAULT_PRETRAINED_FOLDER / PAPER_PRETRAINED_NET[args.dataset]
    elif args.pretrained_net:
        parser.error(f"{FLAGS['pretrained_net']} is only for the deepchronos_*_pretrained models, not {args.model}")
    return args
