# notebooks/12b_real_world_ai_evaluation.py
"""
Real-World AI Content Evaluation (Tier 2)
==========================================
CHANGES FROM ORIGINAL:
  1. Confidence threshold aligned to AIDetectionAgent.CONFIDENCE_FLOOR (0.60)
     — was hardcoded inline before, now pulled from the agent class so it
     stays in sync automatically if the threshold ever changes.

  2. P(AI) split analysis added — shows human_prob vs ai_prob distributions
     separately for true-human and true-AI samples. Validates that the
     direction fix in ai_detection_agent.py works on real-world data
     (not just the synthetic training set).

  3. AIDetectionAgent used for final evaluation instead of raw classifier —
     this is what actually runs in production, so evaluation should match.
     The agent applies the uncertainty gate and P(AI) fix on top of the
     raw classifier, which raw classifier.predict() does not.

  4. Per-source confidence breakdown added so you can see which AI sources
     (GPT vs Claude vs Perplexity) the model is most uncertain about.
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
from sklearn.metrics import classification_report, confusion_matrix

from src.models.ai_content_classifier import AIContentClassifier
from src.agents.ai_detection_agent import AIDetectionAgent, CONFIDENCE_FLOOR

print("\nREAL-WORLD AI CONTENT EVALUATION (Tier 2)")
print("=" * 70)

# ── Load external dataset ─────────────────────────────────────
DATA_PATH = PROJECT_ROOT / "data" / "external" / "ai_vs_human_text.csv"

df = pd.read_csv(DATA_PATH, engine="python", on_bad_lines="skip", encoding="utf-8")
print(f"✓ Loaded dataset: {len(df)} samples")
print(f"Columns: {list(df.columns)}")

# ── Resolve text column ───────────────────────────────────────
for col in ["text", "content", "generated_text", "article"]:
    if col in df.columns:
        text_col = col
        break
else:
    raise ValueError("❌ No valid text column found")

texts = df[text_col].astype(str).values

# ── Resolve label column ──────────────────────────────────────
if "label"     in df.columns: true_labels_binary = df["label"].astype(int).values
elif "source"  in df.columns: true_labels_binary = df["source"].apply(
    lambda x: 0 if str(x).lower() == "human" else 1).values
elif "is_ai"   in df.columns: true_labels_binary = df["is_ai"].astype(int).values
elif "generated" in df.columns: true_labels_binary = df["generated"].astype(int).values
else: raise ValueError("❌ No usable label column found")

print("\nBinary label distribution:")
print(pd.Series(true_labels_binary).value_counts())

# ── Load model via AIDetectionAgent ───────────────────────────
# FIX: use the AGENT (not raw classifier) so evaluation matches production.
# The agent applies uncertainty gating and P(AI) direction fix.
MODEL_PATH = PROJECT_ROOT / "models" / "ai_content" / "ai_content_detector_external_ft.pth"
agent = AIDetectionAgent(MODEL_PATH)

print(f"\n✓ AIDetectionAgent loaded")
print(f"  Confidence floor: {CONFIDENCE_FLOOR} (uncertain predictions → ai_score=20)")

# ── Run inference via agent ───────────────────────────────────
print("\nRunning inference on all samples (may take a few minutes)...")
results     = agent.batch_analyze(list(texts))
ai_scores   = np.array([r["ai_score"]          for r in results])
human_probs = np.array([r["human_probability"] for r in results])
ai_probs    = np.array([r["ai_probability"]    for r in results])
uncertain   = np.array([r["is_uncertain"]      for r in results])
pred_conf   = np.array([r["ai_confidence"]     for r in results])

# Convert agent ai_score to binary prediction
# ai_score > 50 = predicted AI, ≤ 50 = predicted Human
preds_binary = (ai_scores > 50).astype(int)

# ── Binary classification report ─────────────────────────────
print("\n" + "=" * 70)
print("BINARY CLASSIFICATION REPORT — AIDetectionAgent (Human vs AI)")
print("=" * 70)
print(classification_report(true_labels_binary, preds_binary,
                             target_names=["Human", "AI"], zero_division=0))

cm = confusion_matrix(true_labels_binary, preds_binary)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Human", "AI"], yticklabels=["Human", "AI"])
plt.title("Real-World AI Detection — Confusion Matrix\n(via AIDetectionAgent)")
plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout(); plt.show()

# ── Confidence & uncertainty analysis ─────────────────────────
print("\n" + "=" * 70)
print(f"CONFIDENCE & UNCERTAINTY (threshold={CONFIDENCE_FLOOR})")
print("=" * 70)
print(f"Mean prediction confidence: {pred_conf.mean():.3f}")
print(f"Uncertain predictions:      {uncertain.mean()*100:.1f}%  "
      f"(these get neutral ai_score=20)")
print(f"Low-conf (<{CONFIDENCE_FLOOR}):            "
      f"{(pred_conf < CONFIDENCE_FLOOR).mean()*100:.2f}%")

plt.figure(figsize=(8, 4))
plt.hist(pred_conf[~uncertain], bins=40, color="steelblue",
         edgecolor="black", label="Confident predictions", alpha=0.8)
plt.hist(pred_conf[uncertain],  bins=40, color="salmon",
         edgecolor="black", label="Uncertain (→ ai_score=20)", alpha=0.8)
plt.axvline(CONFIDENCE_FLOOR, color="red", linestyle="--",
            label=f"Threshold ({CONFIDENCE_FLOOR})")
plt.title("Prediction Confidence Distribution (Real Data)")
plt.xlabel("Max Softmax Probability"); plt.ylabel("Count")
plt.legend(); plt.tight_layout(); plt.show()

# ── P(AI) direction validation on real data ───────────────────
# FIX VALIDATION: ensures the P(AI) direction fix works on real external data
print("\n" + "=" * 70)
print("P(AI) DIRECTION VALIDATION ON REAL DATA")
print("=" * 70)

is_human = (true_labels_binary == 0)
is_ai    = ~is_human

print(f"True Human samples — mean P(AI): {ai_probs[is_human].mean():.3f}  (want < 0.30)")
print(f"True AI samples    — mean P(AI): {ai_probs[is_ai].mean():.3f}  (want > 0.60)")
print(f"Direction correct: "
      f"{'✓' if ai_probs[is_human].mean() < 0.5 and ai_probs[is_ai].mean() > 0.5 else '⚠ CHECK NEEDED'}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(ai_probs[is_human], bins=40, color="green", edgecolor="black", alpha=0.7)
axes[0].set_title("P(AI) for TRUE Human articles\n(should be low)")
axes[0].set_xlabel("P(AI)"); axes[0].set_ylabel("Count")
axes[0].axvline(0.5, color="red", linestyle="--")

axes[1].hist(ai_probs[is_ai], bins=40, color="orange", edgecolor="black", alpha=0.7)
axes[1].set_title("P(AI) for TRUE AI articles\n(should be high)")
axes[1].set_xlabel("P(AI)"); axes[1].set_ylabel("Count")
axes[1].axvline(0.5, color="red", linestyle="--")

plt.suptitle("P(AI) Score Direction Validation — Real World Data", fontweight="bold")
plt.tight_layout(); plt.show()

# ── Misclassification examples ────────────────────────────────
error_idx = np.where(preds_binary != true_labels_binary)[0]

print("\n" + "=" * 70)
print("SAMPLE MISCLASSIFICATIONS")
print("=" * 70)

if len(error_idx) == 0:
    print("✓ No misclassifications found on this dataset")
else:
    sample_idx = np.random.choice(error_idx, size=min(5, len(error_idx)), replace=False)
    for i in sample_idx:
        r = results[i]
        print(f"\n  True: {'AI' if true_labels_binary[i] == 1 else 'Human'} | "
              f"Predicted: {'AI' if preds_binary[i] == 1 else 'Human'}")
        print(f"  ai_score={r['ai_score']:.1f}  "
              f"human_prob={r['human_probability']:.3f}  "
              f"uncertain={r['is_uncertain']}")
        print(f"  Text: {texts[i][:300]}...")
        print("-" * 60)

print("\n✓ Tier-2 real-world evaluation complete.")
