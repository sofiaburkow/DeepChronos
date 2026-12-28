import argparse
from pathlib import Path

from src.models import ALLOWED_MODELS
from .variables import DEFAULT_DATASETS_FOLDER, DEFAULT_EXPERIMENTS_FOLDER, DEFAULT_PRETRAINED_FOLDER


# Main-table configuration of the paper (window sizes selected by the ablation study)
DEFAULT_SCENARIO = {"ait": "santos", "darpa": "s1_inside"}
DEFAULT_WINDOW = {"ait": 100, "darpa": 10}
# Detector of malicious windows that the paper's pretrained models start from (src/deepproblog/pretrain.py)
PAPER_PRETRAINED_NET = {
    "ait": "ait_santos_w100.pth",
    "darpa": "darpa_s1_inside_w10.pth",
}


def get_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Train and test one model on one dataset scenario.")
    # Data
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATASETS_FOLDER)
    parser.add_argument("--dataset", type=str, default="ait", choices=["ait", "darpa"])
    parser.add_argument("--scenario", type=str, default=None, help="default: santos (ait), s1_inside (darpa)")
    parser.add_argument("--window_size", type=int, default=None, help="default: 100 (ait), 10 (darpa)")
    parser.add_argument("--feature_group", type=str, default="base", choices=["flowonly", "base", "portaware"])
    parser.add_argument("--split_ratio", type=float, default=0.7)
    parser.add_argument("--split_seed", type=int, default=123, help="seed of the train/test split")
    parser.add_argument("--label_set", type=str, default="original", choices=["original", "corrected"],
                        help="labels to train and test on: those of the paper (default) or, for ait, the corrected "
                             "ones (src/datasets/preprocess/corrected_labels.py)")
    # Model and training
    parser.add_argument("--model", type=str, default="lstm_multiclass", choices=list(ALLOWED_MODELS))
    parser.add_argument("--pretrained_net", type=Path, default=None,
                        help="initial weights of the LSTM of the deepchronos_*_pretrained models, a detector of "
                             "malicious windows; default: the one of the paper's runs, in pretrained/")
    parser.add_argument("--rules", type=str, default=None, choices=["pl", "python"],
                        help="where the logic of the deepchronos models is written: the .pl programs (default) or "
                             "src/models/deepchronos/rules.py, with the same answers")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=1024,
                        help="batch size of the test predictions; it does not change them, only the memory "
                             "(AIT ensemble on MPS: 1.45 GB with 1024, 2.9 GB with 4096, at the same speed)")
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123, help="seed of model init and sampling")
    parser.add_argument("--device", type=str, default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    parser.add_argument("--num_threads", type=int, default=None, help="CPU threads used by torch")
    # Outputs
    parser.add_argument("--experiment_dir", type=Path, default=DEFAULT_EXPERIMENTS_FOLDER)
    parser.add_argument("--study", type=str, default="main_table")
    parser.add_argument("--overwrite", action="store_true", help="discard a checkpoint of this run and train from scratch")
    args = parser.parse_args(argv)

    if args.label_set == "corrected" and args.dataset != "ait":
        parser.error(f"--label_set corrected is only for ait, not {args.dataset}")
    args.scenario = args.scenario or DEFAULT_SCENARIO[args.dataset]
    args.window_size = args.window_size or DEFAULT_WINDOW[args.dataset]
    if args.model.startswith("deepchronos_"):
        args.rules = args.rules or "pl"
    elif args.rules:
        parser.error(f"--rules is only for the deepchronos models, not {args.model}")
    if args.model.endswith("_pretrained"):
        args.pretrained_net = args.pretrained_net or DEFAULT_PRETRAINED_FOLDER / PAPER_PRETRAINED_NET[args.dataset]
    elif args.pretrained_net:
        parser.error(f"--pretrained_net is only for the deepchronos_*_pretrained models, not {args.model}")
    return args
