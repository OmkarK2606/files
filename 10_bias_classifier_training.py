# notebooks/10_bias_classifier_training.py
"""
Political Bias Classifier Training — Updated for 5-class + ramybaly dataset
=============================================================================
CHANGES:
  1. Uses ramybaly 37,554-article JSON dataset (same as notebook 14)
  2. Maps 3-class → 5-class using OUTLET_BIAS_DB
  3. .extract() used throughout (not .extract_all_features())
  4. lex_feature_dim saved into checkpoint
  5. Post-training BiasInferenceAgent sanity check
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import torch_prior] = 1.0
                probs = 0.80 * probs + 0.20 * prior_vec

        pred_class  = int(np.argmax(probs))
        pred_prob   = float(probs[pred_class])
        center_prob = float(probs[self.center_idx])
        is_uncertain = (pred_class != self.center_idx and
                        abs(pred_prob - center_prob) < CENTER_UNCERTAINTY_THRESHOLD)

        label       = self.label_names[pred_class]
        class_probs = {self.label_names[i]: round(float(probs[i]), 3)
                       for i in range(self.n_classes)}
        credibility_score = self._credibility(pred_class, pred_prob, center_prob, is_uncertain)

        return {
            "bias_label":         label,
            "bias_class":         pred_class,
            "bias_confidence":    round(pred_prob, 3),
            "class_probs":        class_probs,
            "center_probability": round(center_prob, 3),
            "is_uncertain":       is_uncertain,
            "outlet_prior":       outlet_prior,
            "outlet_prior_label": self.label_names.get(outlet_prior) if outlet_prior is not None else None,
            "credibility_score":  round(credibility_score, 1),
        }

    def _credibility(self, pred_class
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing.bias_data_loader import BiasDataLoader
from src.feature_engineering.bias_lexicons import BiasFeatureExtractor
from src.models.bias_classifier import (
    PoliticalBiasClassifier,
    BiasInferenceAgent,
    OUTLET_BIAS_DB,
    N_CLASSES,
    LABEL_NAMES_5,
)

print("Political Bias Classification — Training (5-class)")
print("=" * 60)

# ── Load dataset ──────────────────────────────────────────────
# Try ramybaly JSON dataset first, fall back to BiasDataLoader
JSONS_DIR = PROJECT_ROOT / "data/raw/allsides/jsons"

if JSONS_DIR.exists():
    print(f"Loading from {JSONS_DIR}...")
    records = []
    for p in sorted(JSONS_DIR.glob("*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                obj = json.load(f)
            text = obj.get("content") or obj.get("content_original", "")
            if isinstance(text, list):
                text = " ".join(str(t) for t in text)
            text = str(text).strip()
            if len(text) < 100:
                continue
            records.append({
                "text":       text,
                "bias_text":  obj.get("bias_text", ""),
                "source_, pred_prob, center_prob, is_uncertain):
        if is_uncertain:
            return 72.0 + center_prob * 10.0
        if pred_class == self.center_idx:
            return 85.0 + pred_prob * 7.0
        if self.n_classes == 5:
            is_hard = pred_class in {0, 4}
        else:
            is_hard = False
        if is_hard:
            return max(40.0, 60.0 - pred_prob * 20.0)
        return max(65.0, 80.0 - pred_prob * 15.0)


LABEL_NAMES = {0: "Left", 1: "Center", 2: "Right"}
BiasLexiconExtractor = None  # imported from bias_lexicons