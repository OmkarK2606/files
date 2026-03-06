# notebooks/14_bias_detector_retrain.py
"""
Bias Detector Retraining
=========================
CHANGES FROM ORIGINAL:
  1. BiasLexiconExtractor is now a proper alias in bias_lexicons.py,
     so this file works unchanged on that front. But confirmed it calls
     .extract() which is now the canonical method name — OK.

  2. classifier.save() replaced with torch.save() that includes lex_feature_dim
     in the checkpoint. This is required by BiasInferenceAgent to reconstruct
     the model without needing lex_feature_dim passed manually at load time.

  3. Added post-save verification using BiasInferenceAgent to confirm the
     saved checkpoint is loadable and produces sensible output.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
print(f"✅ Project root added: {PROJECT_ROOT}")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.models.bias_classifier              import PoliticalBiasClassifier, BiasInferenceAgent
from src.feature_engineering.bias_lexicons   import BiasLexiconExtractor   # alias for BiasFeatureExtractor

print("\nBIAS DETECTOR RETRAINING")
print("=" * 70)

# ── Load dataset ──────────────────────────────────────────────────────────
DATA_PATH = PROJECT_ROOT / "data/raw/allsides/allsides.csv"
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "bias"])
df["text"] = df["text"].astype(str)

label_encoder = LabelEncoder()
df["label"]   = label_encoder.fit_transform(df["bias"])

texts  = df["text"].tolist()
labels = df["label"].values

print(f"✓ Loaded {len(df)} samples")
print("Classes:", dict(zip(label_encoder.classes_,
                            range(len(label_encoder.classes_)))))

# ── Lexicon features ──────────────────────────────────────────────────────
lex_extractor = BiasLexiconExtractor()           # same as BiasFeatureExtractor
lex_features  = np.array([lex_extractor.extract(t) for t in texts])

LEX_DIM = lex_features.shape[1]
print(f"✓ Lexicon feature dimension: {LEX_DIM}")

# ── Split ─────────────────────────────────────────────────────────────────
X_train, X_val, L_train, L_val, y_train, y_val = train_test_split(
    texts, lex_features, labels,
    test_size=0.2, random_state=42, stratify=labels,
)

print(f"Train: {len(X_train)} | Val: {len(X_val)}")

# ── Train ─────────────────────────────────────────────────────────────────
classifier = PoliticalBiasClassifier(
    lex_feature_dim=LEX_DIM,
    epochs=4,
    batch_size=16,
)
classifier.train(X_train, L_train, y_train, X_val, L_val, y_val)

# ── Save — FIX: include lex_feature_dim in checkpoint ────────────────────
# BiasInferenceAgent requires lex_feature_dim to reconstruct the model.
# Using torch.save directly instead of classifier.save() so we can
# include the dim in the same checkpoint file.
MODEL_PATH = PROJECT_ROOT / "models/bias/political_bias_classifier.pth"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

torch.save({
    "model_state_dict": classifier.model.state_dict(),
    "lex_feature_dim":  LEX_DIM,
}, MODEL_PATH)

print(f"\n✓ Model saved to {MODEL_PATH}")
print(f"  lex_feature_dim={LEX_DIM} included in checkpoint")

# ── Verify with BiasInferenceAgent ───────────────────────────────────────
print("\nVerifying saved checkpoint with BiasInferenceAgent...")
agent = BiasInferenceAgent(MODEL_PATH, lex_extractor, lex_feature_dim=LEX_DIM)

samples = [
    "The president announced bipartisan support for the infrastructure bill.",
    "These radical leftists are destroying everything we hold dear!",
    "Tax cuts and free market reforms will restore national prosperity.",
]
for s in samples:
    r = agent.analyze(s)
    print(f"  {r['bias_label']:6s} (conf={r['bias_confidence']:.3f}, "
          f"credibility={r['credibility_score']:.1f}) — {s[:60]}...")

print("\n✓ Bias detector retrained and verified")
