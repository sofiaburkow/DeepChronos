import argparse
from pathlib import Path

import torch
from .variables import DEFAULT_DATASETS_FOLDER, DEFAULT_EXPERIMENTS_FOLDER, DEFAULT_PRETRAINED_FOLDER, DEFAULT_LOG_FOLDER, DEFAULT_MODELS_FOLDER, DEFAULT_METRICS_FOLDER, DEFAULT_OUT_FOLDER, DEFAULT_PLOTS_FOLDER


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATASETS_FOLDER)
    parser.add_argument("--experiment_dir", type=Path, default=DEFAULT_EXPERIMENTS_FOLDER)
    parser.add_argument("--pretrained_dir", type=Path, default=DEFAULT_PRETRAINED_FOLDER)
    parser.add_argument("--dataset", type=str, default="darpa", choices=["ait", "darpa"])
    parser.add_argument("--scenario", type=str, default="s1_dmz", choices=["fox", "santos"])
    parser.add_argument("--model", type=str, default="lstm_single",
                        choices=["deeplog_temporal", "deeplog_context", "deeplog_full",
                                 "lstm_single", "lstm_ensemble"])
    # parser.add_argument("--logic", type=str, default="temporal", choices=["temporal", "temporal_plus_logic", "only_logic"])
    # parser.add_argument("--logic_file", type=str, default="darpa")
    parser.add_argument("--feature_group", type=str, default="aug")
    parser.add_argument("--num_networks", type=int, default=1)
    parser.add_argument("--subset", type=str, default="full")
    parser.add_argument("--window_size", type=int, default=10)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    return args