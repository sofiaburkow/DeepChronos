import os
import argparse
import random
from pathlib import Path
import numpy as np
import torch

from deeplog.formula.predicates import Predicate

from src.datasets.flow_datasets import (
    load_windowed_data,
    FlowTensorSource, 
    FlowDPLDataset,
)
from src.networks.lstm import LSTMClassifier
from src.evaluation.eval import get_confusion_matrix
from src.evaluation.metrics import (
    extract_cm,
    compute_metrics, 
    log_metrics,
    save_dpl_metrics,
)
from src.evaluation.plots import save_plots
from src.utils.system_monitor import SystemMonitor
from src.utils.settings import get_arguments
from src.utils.others import set_seed
from src.models import import_model

from src.datasets import AITDataset
from src.datasets.utils import build_weighted_sampler
from src.utils.trainer import Trainer, TrainingSettings

def gather_data(data_dir: Path, scenario: str, model: str) -> tuple[AITDataset, AITDataset]:
    if "lstm" in model:
        data_mode = "torch"
    elif "deeplog" in model:
        data_mode = "deeplog"
    elif "deepproblog" in model:
        data_mode = "deepproblog"
    else:
        raise ValueError(f"Data mode not recognized in gather_data!")
    train_dataset = AITDataset(data_dir=data_dir,
                            scenario=scenario, 
                            split="train",
                            window_size=100,
                            feature_group="base",
                            split_ratio=0.7,
                            seed=42,
                            data_mode=data_mode
                            )
    
    print(f"✓ AIT training dataset loaded for scenario '{scenario}': {len(train_dataset)} training samples")
    # print(f"  - Training dataset example: {train_dataset[0]}")
    # print(f"  - Training dataset example: {train_dataset[1000]}")
    # print(f"  - Training dataset example: {train_dataset[7349]}")

    test_dataset = AITDataset(data_dir=data_dir,
                            scenario=scenario, 
                            split="test",
                            window_size=100,
                            feature_group="base",
                            split_ratio=0.7,
                            seed=42,
                            # transform_pipeline=train_dataset.transform_pipeline,
                            data_mode=data_mode
                            )  # Use the same pipeline as the training dataset

    print(f"✓ AIT test dataset loaded for scenario '{scenario}': {len(test_dataset)} test samples")
    # print(f"  - Test dataset example: {test_dataset[0]}")
    # print(f"  - Test dataset example: {test_dataset[1000]}")
    # print(f"  - Test dataset example: {test_dataset[7349]}")

    return train_dataset, test_dataset
    


def main():
    args = get_arguments()

    set_seed(seed=args.seed)

    model = import_model(dataset=args.dataset,
                        scenario=args.scenario,
                        model=args.model)
    
    print(f"Loaded DeepLog model for dataset: {args.dataset}, scenario: {args.scenario}, model: {args.model}")
    print(f"Model details: {model}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()

    train_dataset, test_dataset = gather_data(data_dir=Path("datas3"), scenario=args.scenario, model=args.model)
    y_train = np.asarray(train_dataset.labels)
    sampler = build_weighted_sampler(y_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model_dir = Path("models") / args.model / args.dataset / args.scenario
    os.makedirs(model_dir, exist_ok=True)

    training_settings = TrainingSettings(
        learning_rate=args.learning_rate,
        n_epochs=args.epochs,
        model_dir=model_dir/f"{args.model}.pt",
        device=args.device,
        save_best=True,
        save_every=1,
        log_interval=1,
        early_stopping_patience=5
    )

    
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        test_loader=test_loader,
        settings=training_settings,
    )

    trainer.train()



if __name__ == "__main__":
    main()