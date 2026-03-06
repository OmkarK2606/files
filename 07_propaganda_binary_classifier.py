# ======================================================
# Binary Propaganda Detection (DERIVED from Multilabel)
# ======================================================

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------------------------------------
# Project root (Drive-based)
# ------------------------------------------------------
PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.propaganda_multilabel_classifier import PropagandaTechniqueDetector
from src.utils.helpers import load_config

config = load_config(PROJECT_ROOT / "config.yaml")

print("Binary Propaganda Detection (Derived)")
print("=" * 60)

# ------------------------------------------------------
# Load sentence-level dataset
# ------------------------------------------------------
df = pd.read_csv(
    PROJECT_ROOT / config["paths"]["data_processed"] / "propaganda_sentences.csv"
)

texts = df["sentence"].values
true_binary = df["has_propaganda"].astype(int).values

print(f"Total samples: {len(texts)}")
print(f"True propaganda ratio: {true_binary.mean():.2%}")

# ------------------------------------------------------
# Load trained multilabel model
# ------------------------------------------------------
TECHNIQUES = list(
    df["techniques"]
    .dropna()
    .apply(eval)
    .explode()
    .unique()
)

detector = PropagandaTechniqueDetector(
    techniques=TECHNIQUES,
    max_length=256
)

model_path = (
    PROJECT_ROOT
    / config["paths"]["models_dir"]
    / "propaganda"
    / "binary_propaganda_detector.pth"
)

detector.load(model_path)

# ------------------------------------------------------
# Predict (multilabel → binary)
# ------------------------------------------------------
predicted_techniques, _ = detector.predict(texts)

pred_binary = np.array(
    [1 if len(t) > 0 else 0 for t in predicted_techniques]
)

# ------------------------------------------------------
# Evaluation
# ------------------------------------------------------
print("\nBINARY PROPAGANDA RESULTS")
print("=" * 60)

print(
    classification_report(
        true_binary,
        pred_binary,
        target_names=["No Propaganda", "Propaganda"]
    )
)

cm = confusion_matrix(true_binary, pred_binary)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Binary Propaganda Detection (Derived)")
plt.show()