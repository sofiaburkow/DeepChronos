import numpy as np
from pathlib import Path

file_path = Path("processed/aitv2/santos/base/windowed/w100/")
data = np.load(file_path / "X_train.npy")

small = data[:1000]

np.save("example_1000_rows.npy", small)

print("Saved:", small.shape)