# ===============================================================
# 08_PROPAGANDA_MULTILABEL_CLASSIFIER.PY
# Multi-Label Propaganda Technique Detection (IMPROVED v3)
# ===============================================================

# ===============================================================
# STEP 1: Project root setup (Drive-based)
# ===============================================================
import sys
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")

if not PROJECT_ROOT.exists():
    raise RuntimeError("❌ Project root not found on Drive")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("✅ Project root:", PROJECT_ROOT)


# ===============================================================
# STEP 2: Imports
# ===============================================================
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from collections import Counter
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split

from src.models.propaganda_multilabel_classifier import PropagandaTechniqueDetector
from src.utils.helpers import load_config


# ===============================================================
# STEP 3: Load config + reproducibility
# ===============================================================
config = load_config(PROJECT_ROOT / "config.yaml")

np.random.seed(42)
torch.manual_seed(42)

RESULTS_DIR = PROJECT_ROOT / config["paths"]["results"]
MODELS_DIR  = PROJECT_ROOT / config["paths"]["models_dir"] / "propaganda"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("\nMulti-Label Propaganda Technique Detection (Improved v3)")
print("=" * 70)


# ===============================================================
# STEP 4: Load sentence-level dataset
# ===============================================================
sentence_df = pd.read_csv(
    PROJECT_ROOT / config["paths"]["data_processed"] / "propaganda_sentences.csv"
)

sentence_df["techniques"] = sentence_df["techniques"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else []
)

# Use ALL sentences (propaganda + non-propaganda) for training
# The model needs negative examples too!
print(f"Total sentences (all):        {len(sentence_df)}")

propaganda_df    = sentence_df[sentence_df["has_propaganda"] == True].copy()
non_propaganda_df = sentence_df[sentence_df["has_propaganda"] == False].copy()

print(f"Propaganda sentences:         {len(propaganda_df)}")
print(f"Non-propaganda sentences:     {len(non_propaganda_df)}")
print(f"Propaganda rate:              {len(propaganda_df)/len(sentence_df)*100:.1f}%")

print("\nSample propaganda:")
print(propaganda_df[["sentence", "techniques"]].head())


# ===============================================================
# STEP 5: Technique inventory + distribution
# ===============================================================
all_techniques = set()
for techs in propaganda_df["techniques"]:
    all_techniques.update(techs)

techniques_list = sorted(list(all_techniques))

print(f"\nNumber of techniques: {len(techniques_list)}")
print("Techniques:", techniques_list)

technique_counts = Counter()
for techs in propaganda_df["techniques"]:
    technique_counts.update(techs)

technique_dist = (
    pd.DataFrame.from_dict(technique_counts, orient="index", columns=["count"])
    .sort_values("count", ascending=False)
)

plt.figure(figsize=(14, 8))
technique_dist.plot(kind="barh", legend=False, color="coral", edgecolor="black")
plt.xlabel("Count")
plt.ylabel("Technique")
plt.title("Propaganda Technique Distribution (Sentence Level)")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "multilabel_technique_distribution.png", dpi=300)
plt.show()
print("✅ Saved: multilabel_technique_distribution.png")


# ===============================================================
# STEP 6: Train / Val / Test split
# ===============================================================
# Use the full dataset (propaganda + non-propaganda)
texts  = sentence_df["sentence"].values
labels = sentence_df["techniques"].values.tolist()

X_temp, X_test, y_temp, y_test = train_test_split(
    texts, labels, test_size=0.15, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42
)

print(f"\nTrain size:      {len(X_train)}")
print(f"Validation size: {len(X_val)}")
print(f"Test size:       {len(X_test)}")


# ===============================================================
# STEP 7: Build binary label matrices
# ===============================================================
def encode_labels(label_lists, techniques):
    """Convert list-of-technique-lists → binary numpy matrix."""
    matrix = np.zeros((len(label_lists), len(techniques)), dtype=np.float32)
    for i, techs in enumerate(label_lists):
        for t in techs:
            if t in techniques:
                matrix[i, techniques.index(t)] = 1.0
    return matrix

y_train_arr = encode_labels(y_train, techniques_list)
y_val_arr   = encode_labels(y_val,   techniques_list)
y_test_arr  = encode_labels(y_test,  techniques_list)

print(
    f"\nLabel matrix shapes  →  "
    f"train: {y_train_arr.shape}  |  "
    f"val: {y_val_arr.shape}  |  "
    f"test: {y_test_arr.shape}"
)

# Report class balance
print(f"Train propaganda rate: {(y_train_arr.sum(axis=1) > 0).mean()*100:.1f}%")
print(f"All-zero rows in train (non-propaganda): {(y_train_arr.sum(axis=1) == 0).mean()*100:.1f}%")


# ===============================================================
# STEP 8: Class-imbalance — compute pos_weight per technique
# ===============================================================
pos_counts  = y_train_arr.sum(axis=0)
neg_counts  = len(y_train_arr) - pos_counts

# Clamp to max 50 to avoid exploding loss for ultra-rare classes
raw_weights = neg_counts / (pos_counts + 1e-6)
pos_weights = torch.tensor(
    np.clip(raw_weights, 1.0, 50.0), dtype=torch.float32
)

print("\nTop-5 highest pos_weights (rarest techniques):")
for idx in pos_weights.argsort(descending=True)[:5]:
    print(f"  {techniques_list[idx]:<45s}  pos_weight={pos_weights[idx]:.2f}")

print("\nBottom-5 pos_weights (most common techniques):")
for idx in pos_weights.argsort(descending=False)[:5]:
    print(f"  {techniques_list[idx]:<45s}  pos_weight={pos_weights[idx]:.2f}")


# ===============================================================
# STEP 9: Label co-occurrence heatmap (diagnostic)
# ===============================================================
# Only use propaganda sentences for co-occurrence
y_all_prop   = encode_labels(propaganda_df["techniques"].tolist(), techniques_list)
cooccurrence = y_all_prop.T @ y_all_prop
diag         = np.diag(cooccurrence).copy()
diag[diag == 0] = 1
cooccurrence_norm = cooccurrence / diag

plt.figure(figsize=(14, 12))
sns.heatmap(
    cooccurrence_norm,
    xticklabels=techniques_list,
    yticklabels=techniques_list,
    cmap="Blues",
    annot=len(techniques_list) <= 16,
    fmt=".2f",
    linewidths=0.3,
)
plt.title("Label Co-occurrence Matrix (row-normalised)")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "label_cooccurrence.png", dpi=300)
plt.show()
print("✅ Saved: label_cooccurrence.png")


# ===============================================================
# STEP 10: Initialize & train model
# ===============================================================
detector = PropagandaTechniqueDetector(
    techniques=techniques_list,
    max_length=256,
    batch_size=8,
    learning_rate=2e-5,
    epochs=8,
    pos_weight=pos_weights,
    accumulation_steps=2,   # effective batch size = 8 × 2 = 16
)

print("\n🚀 Starting training...\n")
# Pass pre-encoded binary matrices directly — no double-encoding
history = detector.train(X_train, y_train_arr, X_val, y_val_arr)


# ===============================================================
# STEP 11: Training curves
# ===============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history["train_loss"], label="Train Loss", marker="o")
axes[0].plot(history["val_loss"],   label="Val Loss",   marker="o")
axes[0].set_title("Loss per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history["val_f1"], label="Val Micro F1", color="green", marker="o")
axes[1].set_title("Validation Micro F1 per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "multilabel_training_curves.png", dpi=300)
plt.show()
print("✅ Saved: multilabel_training_curves.png")


# ===============================================================
# STEP 12: Optimal threshold search on VALIDATION set
# ===============================================================
print("\n🔍 Searching for optimal threshold on validation set...")

# Build validation loader with pre-encoded matrix
val_loader  = detector.prepare_data_loader(X_val, y_val_arr, shuffle=False)
loss_fn_val = detector._make_loss_fn()

_, val_probs, val_labels_bin = detector.eval_model(
    val_loader, loss_fn_val, threshold=0.5, return_probs=True
)

thresholds = np.arange(0.1, 0.91, 0.05)
thresh_f1s = []

for t in thresholds:
    preds_t = (val_probs >= t).astype(int)
    # Use zero_division=0 to handle classes with no predictions at this threshold
    f1_t    = f1_score(val_labels_bin, preds_t, average="micro", zero_division=0)
    thresh_f1s.append(f1_t)

best_idx    = int(np.argmax(thresh_f1s))
best_thresh = float(thresholds[best_idx])
best_val_f1 = thresh_f1s[best_idx]

# Write best threshold back into detector
detector.best_threshold = best_thresh

print(f"  Best threshold: {best_thresh:.2f}  →  Val Micro F1: {best_val_f1:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(thresholds, thresh_f1s, marker="o", color="steelblue")
plt.axvline(best_thresh, color="red", linestyle="--",
            label=f"Best = {best_thresh:.2f}")
plt.xlabel("Threshold")
plt.ylabel("Micro F1")
plt.title("Threshold vs Micro F1 (Validation Set)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "threshold_search.png", dpi=300)
plt.show()
print("✅ Saved: threshold_search.png")


# ===============================================================
# STEP 13: Full test-set evaluation (with best threshold)
# ===============================================================
# Build test loader with pre-encoded matrix
test_loader  = detector.prepare_data_loader(X_test, y_test_arr, shuffle=False)
loss_fn_test = detector._make_loss_fn()

test_loss, test_probs, test_labels_bin = detector.eval_model(
    test_loader, loss_fn_test, threshold=best_thresh, return_probs=True
)

test_preds = (test_probs >= best_thresh).astype(int)
metrics    = detector.calculate_metrics(test_preds, test_labels_bin)

print("\n" + "=" * 70)
print("MULTI-LABEL PROPAGANDA DETECTOR — TEST RESULTS")
print("=" * 70)
print(f"Threshold Used:       {best_thresh:.2f}")
print(f"Subset Accuracy:      {metrics['subset_accuracy']:.4f}")
print(f"Hamming Loss:         {metrics['hamming_loss']:.4f}")
print(f"Micro  Precision:     {metrics['micro_precision']:.4f}")
print(f"Micro  Recall:        {metrics['micro_recall']:.4f}")
print(f"Micro  F1:            {metrics['micro_f1']:.4f}")
print(f"Macro  Precision:     {metrics['macro_precision']:.4f}")
print(f"Macro  Recall:        {metrics['macro_recall']:.4f}")
print(f"Macro  F1:            {metrics['macro_f1']:.4f}")
print(f"Weighted F1:          {metrics['weighted_f1']:.4f}")


# ===============================================================
# STEP 14: ROC-AUC + PR-AUC (threshold-independent)
# ===============================================================
# Only compute on classes that appear in the test set
valid_cols = np.where(test_labels_bin.sum(axis=0) > 0)[0]

if len(valid_cols) < 2:
    print("\n⚠ Too few positive classes in test set for ROC-AUC — skipping")
    roc_auc = float("nan")
    pr_auc  = float("nan")
else:
    try:
        roc_auc = roc_auc_score(
            test_labels_bin[:, valid_cols],
            test_probs[:, valid_cols],
            average="macro",
        )
        pr_auc = average_precision_score(
            test_labels_bin[:, valid_cols],
            test_probs[:, valid_cols],
            average="macro",
        )
        print(f"\nMacro ROC-AUC:        {roc_auc:.4f}")
        print(f"Macro PR-AUC:         {pr_auc:.4f}")
    except ValueError as e:
        print(f"\n⚠ AUC computation failed: {e}")
        roc_auc = float("nan")
        pr_auc  = float("nan")


# ===============================================================
# STEP 15: Per-class metrics + visualisations
# ===============================================================
per_class_f1  = f1_score(
    test_labels_bin, test_preds, average=None, zero_division=0
)
per_class_p   = precision_score(
    test_labels_bin, test_preds, average=None, zero_division=0
)
per_class_r   = recall_score(
    test_labels_bin, test_preds, average=None, zero_division=0
)
per_class_sup = test_labels_bin.sum(axis=0).astype(int)

per_class_df = pd.DataFrame({
    "technique": techniques_list,
    "f1":        per_class_f1,
    "precision": per_class_p,
    "recall":    per_class_r,
    "support":   per_class_sup,
}).sort_values("f1", ascending=True)

print("\n" + "=" * 70)
print("PER-TECHNIQUE METRICS")
print("=" * 70)
print(per_class_df.to_string(index=False))

# Per-technique F1 bar chart
fig, ax = plt.subplots(figsize=(10, max(6, len(techniques_list) * 0.45)))
colors = [
    "#d73027" if f < 0.4 else "#fc8d59" if f < 0.6 else "#4dac26"
    for f in per_class_df["f1"]
]
ax.barh(
    per_class_df["technique"], per_class_df["f1"],
    color=colors, edgecolor="black"
)
ax.axvline(
    metrics["micro_f1"], color="navy", linestyle="--",
    label=f"Micro F1 = {metrics['micro_f1']:.3f}"
)
ax.set_xlabel("F1 Score")
ax.set_title("Per-Technique F1 Score")
ax.legend()
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "per_technique_f1.png", dpi=300)
plt.show()
print("✅ Saved: per_technique_f1.png")

# Precision vs Recall scatter
plt.figure(figsize=(9, 7))
sc = plt.scatter(
    per_class_df["recall"],
    per_class_df["precision"],
    c=per_class_df["f1"],
    cmap="RdYlGn",
    s=100,
    edgecolors="black",
    linewidths=0.5,
)
for _, row in per_class_df.iterrows():
    plt.annotate(
        row["technique"],
        (row["recall"], row["precision"]),
        fontsize=7,
        textcoords="offset points",
        xytext=(4, 4),
    )
plt.colorbar(sc, label="F1 Score")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision vs Recall per Technique")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "precision_recall_scatter.png", dpi=300)
plt.show()
print("✅ Saved: precision_recall_scatter.png")


# ===============================================================
# STEP 16: Full sklearn classification report
# ===============================================================
print("\n" + "=" * 70)
print("FULL CLASSIFICATION REPORT (sklearn)")
print("=" * 70)
print(classification_report(
    test_labels_bin,
    test_preds,
    target_names=techniques_list,
    zero_division=0,
))


# ===============================================================
# STEP 17: Error analysis — high-confidence wrong predictions
# ===============================================================
print("\n" + "=" * 70)
print("ERROR ANALYSIS — High-confidence mispredictions (prob ≥ 0.85)")
print("=" * 70)

probs_max    = test_probs.max(axis=1)
correct_mask = (test_preds == test_labels_bin).all(axis=1)
error_idx    = np.where(~correct_mask & (probs_max >= 0.85))[0]

if len(error_idx) == 0:
    print("  No high-confidence errors found.")
else:
    for idx in error_idx[:10]:
        true_techs = [
            techniques_list[i]
            for i, v in enumerate(test_labels_bin[idx]) if v
        ]
        pred_techs = [
            techniques_list[i]
            for i, v in enumerate(test_preds[idx]) if v
        ]
        print(f"\n  Text    : {X_test[idx][:120]}...")
        print(f"  True    : {true_techs}")
        print(f"  Pred    : {pred_techs}")
        print(f"  MaxProb : {probs_max[idx]:.3f}")

print(f"\nTotal high-confidence errors: {len(error_idx)} / {len(X_test)}")


# ===============================================================
# STEP 18: Save per-class metrics CSV
# ===============================================================
per_class_df.to_csv(RESULTS_DIR / "per_technique_metrics.csv", index=False)
print("\n✅ Saved: per_technique_metrics.csv")


# ===============================================================
# STEP 19: Save model (best_threshold embedded in checkpoint)
# ===============================================================
model_path = MODELS_DIR / "multilabel_propaganda_detector.pth"
detector.save(str(model_path), best_threshold=best_thresh)

print("\n✅ Model saved successfully!")
print(f"   Path:            {model_path}")
print(f"   Techniques:      {len(techniques_list)}")
print(f"   Best Threshold:  {best_thresh:.2f}")
print(f"   Micro  F1:       {metrics['micro_f1']:.4f}")
print(f"   Macro  F1:       {metrics['macro_f1']:.4f}")
if not np.isnan(roc_auc):
    print(f"   Macro ROC-AUC:   {roc_auc:.4f}")
    print(f"   Macro PR-AUC:    {pr_auc:.4f}")