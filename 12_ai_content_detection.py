# notebooks/12_ai_content_detection.py
"""
AI Content Detection — Training + Evaluation
=============================================
CHANGES FROM ORIGINAL:
  1. Added P(AI) validation section — confirms that human articles
     correctly get LOW ai_score after the direction fix in ai_detection_agent.py.
     Original code only showed max_conf, not whether the score pointed
     the right direction for human vs AI samples.

  2. Added AIDetectionAgent smoke test at the end — runs a few sentences
     through the full agent (not just the raw classifier) to confirm
     the uncertainty gate and P(AI) fix work end-to-end.

  3. predict() return value handling made explicit with comment —
     classifier returns (preds, probs, logits), agent._safe_predict()
     handles both 2-tuple and 3-tuple gracefully.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"✅ Project root: {PROJECT_ROOT}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocessing.ai_content_data_generator import AIContentDataGenerator
from src.models.ai_content_classifier import AIContentClassifier

print("\nAI-Generated Content Detection (Hybrid ML)")
print("=" * 70)

# ── Dataset ───────────────────────────────────────────────────
generator = AIContentDataGenerator()
df        = generator.generate(n_samples=3000)

print(f"✓ Dataset size: {len(df)}")
print("\nClass distribution:")
print(df["source"].value_counts())

texts  = df["text"].values
labels = df["label"].values    # 0=Human, 1=GPT, 2=Claude, 3=Perplexity, 4=Mixed

X_train, X_tmp, y_train, y_tmp = train_test_split(
    texts, labels, test_size=0.4, stratify=labels, random_state=42,
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42,
)

print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Train ─────────────────────────────────────────────────────
classifier = AIContentClassifier(n_classes=5, batch_size=32, epochs=5, lr=2e-5)
classifier.train(X_train, y_train, X_val, y_val)

# ── Evaluate ──────────────────────────────────────────────────
# predict() returns (preds, probs, logits) — always unpack all 3
preds, probs, logits = classifier.predict(X_test)

label_names = ["Human", "GPT", "Claude", "Perplexity", "Mixed"]

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(y_test, preds,
                             target_names=label_names, zero_division=0))

# ── Confusion matrix ──────────────────────────────────────────
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_names, yticklabels=label_names)
plt.title("AI Content Detection – Confusion Matrix", fontweight="bold")
plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout(); plt.show()

# ── Confidence distribution ───────────────────────────────────
max_conf = probs.max(axis=1)

print("\n" + "=" * 70)
print("CONFIDENCE ANALYSIS")
print("=" * 70)
print(f"Mean confidence:          {max_conf.mean():.3f}")
print(f"Low-confidence (<0.60):   {(max_conf < 0.60).mean() * 100:.2f}%")

plt.figure(figsize=(8, 4))
plt.hist(max_conf, bins=30, color="steelblue", edgecolor="black")
plt.axvline(0.6, color="red", linestyle="--", label="Uncertainty threshold (0.60)")
plt.title("Prediction Confidence Distribution")
plt.xlabel("Max Softmax Probability"); plt.ylabel("Count")
plt.legend(); plt.tight_layout(); plt.show()

# ── P(AI) direction validation ────────────────────────────────
# FIX VALIDATION: confirm that human articles get LOW P(AI)
# and AI articles get HIGH P(AI) — this is what our fixed
# ai_detection_agent.py uses instead of the old probs[pred_class].
print("\n" + "=" * 70)
print("P(AI) DIRECTION VALIDATION")
print("(human_class_idx=0, ai_score = 1 - probs[:,0])")
print("=" * 70)

HUMAN_IDX = 0
human_prob = probs[:, HUMAN_IDX]         # P(Human) for every sample
ai_prob    = 1.0 - human_prob            # P(AI)    for every sample

is_human = (y_test == HUMAN_IDX)
is_ai    = ~is_human

print(f"Human samples  — mean P(AI): {ai_prob[is_human].mean():.3f}  "
      f"(want < 0.30)")
print(f"AI samples     — mean P(AI): {ai_prob[is_ai].mean():.3f}  "
      f"(want > 0.60)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(ai_prob[is_human], bins=30, color="green",  edgecolor="black", alpha=0.7)
axes[0].set_title("P(AI) for TRUE Human samples\n(want: mostly low)")
axes[0].set_xlabel("P(AI)"); axes[0].set_ylabel("Count")
axes[0].axvline(0.5, color="red", linestyle="--", label="Decision boundary")
axes[0].legend()

axes[1].hist(ai_prob[is_ai], bins=30, color="orange", edgecolor="black", alpha=0.7)
axes[1].set_title("P(AI) for TRUE AI samples\n(want: mostly high)")
axes[1].set_xlabel("P(AI)"); axes[1].set_ylabel("Count")
axes[1].axvline(0.5, color="red", linestyle="--", label="Decision boundary")
axes[1].legend()

plt.suptitle("P(AI) Score Direction Validation", fontweight="bold")
plt.tight_layout(); plt.show()

# ── Save model ────────────────────────────────────────────────
MODEL_DIR  = PROJECT_ROOT / "models" / "ai_content"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
model_path = MODEL_DIR / "ai_content_detector.pth"
classifier.save(model_path)
print(f"\n✓ Model saved to: {model_path}")

# ── AIDetectionAgent smoke test ───────────────────────────────
# Validates the full agent (uncertainty gate + P(AI) fix) end-to-end
print("\n" + "=" * 70)
print("AIDETECTIONAGENT SMOKE TEST")
print("=" * 70)

from src.agents.ai_detection_agent import AIDetectionAgent

agent = AIDetectionAgent(model_path)

smoke_texts = [
    # Clearly human-written journalism
    ("The Federal Reserve raised interest rates by 25 basis points on Wednesday, "
     "citing persistent inflation concerns despite recent signs of cooling.", "human"),
    # Typical GPT-style text
    ("It is important to note that this multifaceted issue requires a comprehensive "
     "approach. Furthermore, stakeholders must collaborate to facilitate optimal outcomes "
     "across diverse dimensions of this complex problem.", "ai"),
    # Another human example
    ("Three people were killed and seven injured when a car ploughed into a crowd "
     "outside a shopping centre in Manchester on Saturday afternoon, police said.", "human"),
]

for text, true_label in smoke_texts:
    r = agent.analyze(text)
    direction_ok = (
        (true_label == "human" and r["ai_score"] < 50) or
        (true_label == "ai"    and r["ai_score"] > 50)
    )
    status = "✓" if direction_ok else "⚠"
    print(f"\n  {status} [{true_label.upper()}]")
    print(f"    ai_score={r['ai_score']:.1f}  "
          f"human_prob={r['human_probability']:.3f}  "
          f"ai_prob={r['ai_probability']:.3f}  "
          f"uncertain={r['is_uncertain']}  "
          f"source={r['predicted_source']}")
    print(f"    Text: {text[:80]}...")

print("\n✓ AI content detection training and validation complete.")
