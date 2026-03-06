# ==================================================
# Phase 6 — External Dataset Full Fine-Tuning (GPU)
# ==================================================

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"✅ Project root added: {PROJECT_ROOT}")

# --------------------------------------------------
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.models.ai_content_classifier import AIContentClassifier

# --------------------------------------------------
print("\nPHASE 6 — EXTERNAL DATASET FULL FINE-TUNING")
print("=" * 70)

# --------------------------------------------------
# Load external dataset (robust)
# --------------------------------------------------
EXTERNAL_DATA_PATH = PROJECT_ROOT / "data" / "external" / "ai_vs_human_text.csv"

df = pd.read_csv(
    EXTERNAL_DATA_PATH,
    engine="python",
    on_bad_lines="skip",
    encoding="utf-8",
)

print(f"✓ Loaded external dataset: {len(df)} samples")
print("Columns found:", df.columns.tolist())

# --------------------------------------------------
# Standardize columns
# --------------------------------------------------
if "text" in df.columns:
    text_col = "text"
elif "generated_text" in df.columns:
    df = df.rename(columns={"generated_text": "text"})
    text_col = "text"
else:
    raise ValueError("❌ No valid text column found")

if "generated" in df.columns:
    label_col = "generated"   # 0 = Human, 1 = AI
elif "label" in df.columns:
    label_col = "label"
else:
    raise ValueError("❌ No valid label column found")

texts = df[text_col].astype(str).values
binary_labels = df[label_col].astype(int).values

print("\nBinary label distribution:")
print(pd.Series(binary_labels).value_counts())

# --------------------------------------------------
# Binary → 5-class mapping
# --------------------------------------------------
# Human → 0
# External AI → 4 (Mixed / Unknown AI)
labels_5class = np.where(binary_labels == 0, 0, 4)

# --------------------------------------------------
# Train / Validation split (larger since GPU)
# --------------------------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    texts,
    labels_5class,
    test_size=0.2,
    stratify=labels_5class,
    random_state=42,
)

print(f"\nFine-tuning split:")
print(f"Train: {len(X_train)} | Val: {len(X_val)}")

# --------------------------------------------------
# Load pretrained Tier-1 model
# --------------------------------------------------
BASE_MODEL_PATH = PROJECT_ROOT / "models" / "ai_content" / "ai_content_detector.pth"

classifier = AIContentClassifier(
    epochs=6,              # FULL fine-tuning
    batch_size=16,
    lr=2e-5,               # standard BERT LR
)

checkpoint = torch.load(BASE_MODEL_PATH, map_location=classifier.device)
classifier.model.load_state_dict(checkpoint["model"])
classifier.scaler.temperature.data = checkpoint["temperature"].to(classifier.device)
classifier.class_centroids = checkpoint["centroids"].to(classifier.device)

print(f"✓ Base model loaded from {BASE_MODEL_PATH}")
print("✓ Full model fine-tuning ENABLED (BERT unfrozen)")

# --------------------------------------------------
# Fine-tune on external data
# --------------------------------------------------
classifier.train(
    X_train,
    y_train,
    X_val,
    y_val,
)

# --------------------------------------------------
# Save fine-tuned model (separate checkpoint)
# --------------------------------------------------
OUTPUT_PATH = PROJECT_ROOT / "models" / "ai_content" / "ai_content_detector_external_ft.pth"
classifier.save(OUTPUT_PATH)

print("\n✓ Phase-6 full fine-tuning completed")
print(f"✓ Fine-tuned model saved to: {OUTPUT_PATH}")