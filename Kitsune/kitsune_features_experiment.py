from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import norm

from .Kitsune import Kitsune

from sklearn.metrics import confusion_matrix
from src.evaluation.eval import misclassified_samples   
from src.evaluation.metrics import compute_metrics, save_metrics_json
from src.evaluation.plots import plot_confusion_matrix, plot_confusion_matrix_2x5


def compute_dynamic_threshold(stable_benign_scores, alpha=0.01):
    # Fit the stable benign scores to a log-normal distribution
    log_scores = np.log(stable_benign_scores)
    mean_benign = np.mean(log_scores)
    std_benign = np.std(log_scores)
    log_threshold = norm.ppf(1 - alpha, mean_benign, std_benign)
    dynamic_threshold = float(np.exp(log_threshold))

    print(f"Fitted log-normal distribution: mean={mean_benign:.4f}, std={std_benign:.4f}")

    return dynamic_threshold


def main(
        dataset,
        scenario,
        classes,
        true_classes,
        m=10,
    ):

    packet_limit = np.inf #the number of packets to process

    # KitNET params:
    maxAE = 10 #maximum size for any autoencoder in the ensemble layer
    pcap_path = f"data/raw/{dataset}/{scenario}_merged_pcaps/merged_sorted.pcap"
    csv_sim_path = f"data/kitsune/{dataset}/{scenario}/kitsune_features/tshark_labeled_sim_alt.csv"
    out_dir = Path("experiments/") / dataset / scenario / "kitsune" / "kitsune_features"

    number_of_rows = sum(1 for _ in open(csv_sim_path))
    print(f"Total number of rows in {csv_sim_path}: {number_of_rows}")
    total_train_rows = int(number_of_rows * 0.7)  # 70% of the data for training

    FM_grace = int(total_train_rows * 0.1)  # Data used for feature mapping
    threshold_data_size = int(total_train_rows * 0.2)  # Data used for threshold calculation
    AD_grace = total_train_rows - FM_grace - threshold_data_size  # Data used for training the anomaly detector after feature mapping

    # Build Kitsune
    K = Kitsune(
        pcap_path=pcap_path,
        csv_path=csv_sim_path,
        limit=packet_limit,
        max_autoencoder_size=maxAE,
        FM_grace_period=FM_grace,
        AD_grace_period=AD_grace
    )

    print(f"Replaying training data (FM_grace={FM_grace}, AD_grace={AD_grace})...")
    train_scores = []
    test_scores = []
    y_test = []
    for i in range(number_of_rows):
        train_mode = True if i < total_train_rows else False
        rmse, label = K.proc_next_packet(train=train_mode)  # Training mode for training data
        if rmse == -2: # if not benign label during training
            continue
        if rmse == -1:
            break
        if train_mode:
            train_scores.append(rmse)
        else:
            test_scores.append(rmse)
            y_test.append(label)
        if (i+1) % 10000 == 0:
            print(f"{i+1} / {number_of_rows} packets processed...")

    print("Complete.")

    # Compute dynamic threshold based on training scores
    print("Calibrating threshold...")
    alpha = 0.01  # Desired false positive rate (1%)
    stable_benign_scores = np.array(train_scores[int(FM_grace+AD_grace)+1:])
    dynamic_threshold = compute_dynamic_threshold(stable_benign_scores, alpha)
    print(f"Dynamically calculated threshold at {alpha*100}% FPR: {dynamic_threshold}")

    # Compute metrics
    test_scores = np.array(test_scores)
    y_pred = (test_scores > dynamic_threshold).astype(int)  # 1 => anomaly

    y_test = np.array(y_test)
    y_true = (y_test != 0).astype(int)              # assuming phase 0 = benign, non-zero = anomaly

    cm_binary = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics = compute_metrics(y_true, y_pred, cm_binary, classes=["benign", "anomaly"], layout="actual_pred")
    metrics["threshold"] = dynamic_threshold
    misclassified = misclassified_samples(y_true, y_pred, y_test, num_phases=5)  # assuming phases 0-4
    metrics["missclassified"] = misclassified
    metrics["True Phase Distribution"] = Counter(y_test.tolist())

    # Save results
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_metrics_json(cm_binary, metrics, out_file=out_dir/f"metrics_{run_id}.json")
    plot_confusion_matrix(cm_binary, classes=["benign", "anomaly"], out_path=out_dir/f"confusion_matrix_binary_{run_id}.png")
    plot_confusion_matrix_2x5(y_pred, y_test, classes, true_classes, ["benign", "anomaly"], out_path=out_dir/f"confusion_matrix_2x5_{run_id}.png")


if __name__ == "__main__":
    # Command: uv run python -m Kitsune.kitsune_features_experiment    

    options = {
        ("aitv2", "santos"),
    }

    for (dataset, scenario) in options:
        print(f"\n=== Running KitNET on dataset {dataset}, scenario {scenario} ===")
    
        classes = [0, 1, 2, 3, 4]
        true_classes = ['Benign', 'Phase1', 'Phase2', 'Phase3', 'Phase4']
     
        main(
            dataset=dataset,
            scenario=scenario,
            classes=classes,
            true_classes=true_classes,
        )