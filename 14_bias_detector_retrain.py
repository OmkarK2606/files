# notebooks/14_bias_detector_retrain.py
"""
Bias Detector Retraining — Baly et al. (ramybaly/Article-Bias-Prediction)
==========================================================================
CONFIRMED SCHEMA (from README):
  content_original : raw article text  ← TEXT FIELD
  bias             : 0=left, 1=center, 2=right  ← LABEL FIELD
  bias_text        : "left" / "center" / "right"
  source_url       : outlet domain (e.g. www.nytimes.com)

SPLITS (data/splits/random/ or data/splits/media-based/):
  train.tsv / valid.tsv / test.tsv
  Columns: article_ID  bias_label
  We use these to get the official train/val split.

LABEL MAPPING (3-class → 5-class via lexicon signal):
  0 (left)   + lex_score in bottom 33%  → 0 Hard Left
  0 (left)   + lex_score in top 67%     → 1 Left
  1 (center)                             → 2 Center
  2 (right)  + lex_score in bottom 67%  → 3 Right
  2 (right)  + lex_score in top 33%     → 4 Hard Right
"""

import sys
import json
import glob
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))
print(f"✅ Project root: {PROJECT_ROOT}")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.bias_classifier import PoliticalBiasClassifier, LABEL_NAMES_5
from src.feature_engineering.bias_lexicons import BiasLexiconExtractor

print("\nBIAS DETECTOR RETRAINING — Baly et al.")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — Auto-download dataset if not present
# ─────────────────────────────────────────────────────────────────────────────
BALY_ROOT  = PROJECT_ROOT / "data/raw/allsides/baly"
JSONS_DIR  = BALY_ROOT / "jsons"
SPLITS_DIR = BALY_ROOT / "splits"

if not JSONS_DIR.exists() or len(list(JSONS_DIR.glob("*.json"))) < 100:
    print("\n⚠  baly dataset not found — downloading now (this takes ~3 min)...")
    import subprocess, shutil

    r = subprocess.run(
        ["git", "clone", "--depth=1",
         "https://github.com/ramybaly/Article-Bias-Prediction.git",
         "/tmp/baly"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(r.stderr)
        raise RuntimeError("git clone failed — check network connectivity in Colab")

    # Copy jsons/
    src_jsons = Path("/tmp/baly/data/jsons")
    if not src_jsons.exists():
        raise FileNotFoundError("/tmp/baly/data/jsons not found after clone")
    JSONS_DIR.mkdir(parents=True, exist_ok=True)
    for jf in src_jsons.glob("*.json"):
        shutil.copy(jf, JSONS_DIR / jf.name)
    print(f"  ✓ Copied {len(list(JSONS_DIR.glob('*.json'))):,} JSON files")

    # Copy splits/
    src_splits = Path("/tmp/baly/data/splits")
    if src_splits.exists():
        if SPLITS_DIR.exists():
            shutil.rmtree(SPLITS_DIR)
        shutil.copytree(str(src_splits), str(SPLITS_DIR))
        print(f"  ✓ Copied splits/")

json_files = sorted(JSONS_DIR.glob("*.json"))
print(f"\n✓ {len(json_files):,} JSON files found in {JSONS_DIR}")
if len(json_files) == 0:
    raise FileNotFoundError(f"No JSON files in {JSONS_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load all JSONs → DataFrame
# ─────────────────────────────────────────────────────────────────────────────
print("\nLoading JSON files (37k files, ~30 sec)...")

records = []
skipped = 0

for jf in json_files:
    try:
        with open(jf, encoding="utf-8") as f:
            obj = json.load(f)

        # ── Text: content_original is the confirmed field name ────────────
        text = obj.get("content_original", "").strip()

        # Fallback 1: join tokenized content list
        if len(text) < 80:
            raw_content = obj.get("content", "")
            if isinstance(raw_content, list):
                text = " ".join(str(t) for t in raw_content).strip()
            elif isinstance(raw_content, str):
                text = raw_content.strip()

        # Fallback 2: title only (very short — skip)
        if len(text) < 80:
            skipped += 1
            continue

        # ── Label: bias is confirmed int 0/1/2 ───────────────────────────
        bias = obj.get("bias")
        if bias not in (0, 1, 2):
            # Try bias_text as backup
            bias_text = str(obj.get("bias_text", "")).lower().strip()
            bias = {"left": 0, "center": 1, "right": 2}.get(bias_text)
            if bias is None:
                skipped += 1
                continue

        # ── source_url for outlet prior ───────────────────────────────────
        source_url = obj.get("source_url", "")

        records.append({
            "article_id": jf.stem,
            "text":       text,
            "bias":       int(bias),
            "source":     obj.get("source", ""),
            "source_url": source_url,
            "topic":      obj.get("topic", ""),
        })

    except Exception as e:
        skipped += 1

df = pd.DataFrame(records)
print(f"✓ Loaded {len(df):,} articles  ({skipped} skipped/malformed)")

# Verify schema
print(f"\nColumn sample:")
print(df[["bias", "source", "topic"]].head(3).to_string())
print(f"\n3-class distribution:")
for label, name in {0: "Left", 1: "Center", 2: "Right"}.items():
    n = (df["bias"] == label).sum()
    print(f"  {label} ({name:6s}): {n:6,}  ({100*n/len(df):.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Use official splits if available, else random split
# ─────────────────────────────────────────────────────────────────────────────
train_ids, val_ids = None, None

# Try random split first (more balanced), then media-based
for split_type in ["random", "media-based"]:
    split_path = SPLITS_DIR / split_type if SPLITS_DIR.exists() else None
    if split_path and split_path.exists():
        train_file = split_path / "train.tsv"
        valid_file = split_path / "valid.tsv"
        if train_file.exists() and valid_file.exists():
            try:
                df_train_ids = pd.read_csv(train_file, sep="\t", header=None,
                                           names=["article_id", "bias_label"],
                                           on_bad_lines="skip")
                df_val_ids   = pd.read_csv(valid_file, sep="\t", header=None,
                                           names=["article_id", "bias_label"],
                                           on_bad_lines="skip")
                train_ids = set(df_train_ids["article_id"].astype(str))
                val_ids   = set(df_val_ids["article_id"].astype(str))
                print(f"\n✓ Using official {split_type} splits: "
                      f"{len(train_ids):,} train / {len(val_ids):,} val IDs")
                break
            except Exception as e:
                print(f"  ⚠ Could not load {split_type} splits: {e}")

if train_ids is not None:
    df_train = df[df["article_id"].isin(train_ids)].reset_index(drop=True)
    df_val   = df[df["article_id"].isin(val_ids)].reset_index(drop=True)
    # Anything not in splits goes to train
    remaining = df[~df["article_id"].isin(train_ids | val_ids)]
    df_train  = pd.concat([df_train, remaining], ignore_index=True)
    print(f"  Train articles: {len(df_train):,} | Val articles: {len(df_val):,}")
else:
    print("\nNo official splits found — using stratified random 80/20 split")
    from sklearn.model_selection import train_test_split as tts
    df_train, df_val = tts(df, test_size=0.2, stratify=df["bias"], random_state=42)
    print(f"  Train: {len(df_train):,} | Val: {len(df_val):,}")

# Cap at MAX_PER_CLASS to manage GPU memory / training time
MAX_PER_CLASS = 4000   # 12k total max — increase if you have A100/time

def balance_df(frame, max_n):
    parts = []
    for lbl in [0, 1, 2]:
        sub = frame[frame["bias"] == lbl]
        parts.append(sub.sample(min(len(sub), max_n), random_state=42))
    return pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)

df_train = balance_df(df_train, MAX_PER_CLASS)
df_val   = balance_df(df_val,   MAX_PER_CLASS // 4)   # 1k per class val

print(f"\nAfter balancing:")
print(f"  Train: {len(df_train):,} | Val: {len(df_val):,}")
for lbl, name in {0:"Left",1:"Center",2:"Right"}.items():
    nt = (df_train["bias"]==lbl).sum()
    nv = (df_val["bias"]==lbl).sum()
    print(f"  {name:6s}: {nt:4,} train / {nv:4,} val")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Lexicon features
# ─────────────────────────────────────────────────────────────────────────────
print("\nExtracting lexicon features...")
lex_extractor = BiasLexiconExtractor()

train_texts  = df_train["text"].tolist()
val_texts    = df_val["text"].tolist()
train_3class = df_train["bias"].values
val_3class   = df_val["bias"].values

L_train = np.array([lex_extractor.extract(t) for t in train_texts])
L_val   = np.array([lex_extractor.extract(t) for t in val_texts])
LEX_DIM = L_train.shape[1]
print(f"✓ Lexicon dim: {LEX_DIM}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Map 3-class → 5-class
# ─────────────────────────────────────────────────────────────────────────────
# lex_score > 0 → right-leaning vocabulary; < 0 → left-leaning
# Index 0 = left_ratio, index 1 = right_ratio (from BiasFeatureExtractor)
def lex_score(lex_feat):
    return lex_feat[:, 1] - lex_feat[:, 0]   # right_ratio - left_ratio

train_scores = lex_score(L_train)
val_scores   = lex_score(L_val)

# Thresholds computed from training data only (no data leakage)
left_mask   = train_3class == 0
right_mask  = train_3class == 2
left_thresh  = np.percentile(train_scores[left_mask],  33) if left_mask.sum()  > 0 else -0.001
right_thresh = np.percentile(train_scores[right_mask], 67) if right_mask.sum() > 0 else  0.001

print(f"\n5-class split thresholds (from training data):")
print(f"  Hard Left  threshold : score < {left_thresh:+.5f}")
print(f"  Hard Right threshold : score > {right_thresh:+.5f}")

def map_3to5(labels_3, scores, l_thresh, r_thresh):
    out = np.empty_like(labels_3)
    for i, (lbl, sc) in enumerate(zip(labels_3, scores)):
        if lbl == 1:
            out[i] = 2
        elif lbl == 0:
            out[i] = 0 if sc < l_thresh else 1
        else:   # lbl == 2
            out[i] = 4 if sc > r_thresh else 3
    return out

y_train = map_3to5(train_3class, train_scores, left_thresh, right_thresh)
y_val   = map_3to5(val_3class,   val_scores,   left_thresh, right_thresh)

print("\n5-class distribution (train):")
for i, name in LABEL_NAMES_5.items():
    print(f"  {i} ({name:10s}): {(y_train==i).sum():5,}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Train
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nTraining  5-class hybrid bias classifier...")
print(f"  Train: {len(train_texts):,}  |  Val: {len(val_texts):,}")
print(f"  LEX_DIM={LEX_DIM}  n_classes=5  epochs=5")

classifier = PoliticalBiasClassifier(
    lex_feature_dim=LEX_DIM,
    n_classes=5,
    epochs=5,
    batch_size=16,
    lr=2e-5,
)
classifier.train(
    train_texts, L_train, y_train,
    val_texts,   L_val,   y_val,
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Save
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH = PROJECT_ROOT / "models/bias/political_bias_classifier.pth"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
classifier.save(MODEL_PATH)

print(f"\n✅ Model saved → {MODEL_PATH}")
print(f"   n_classes=5  lex_dim={LEX_DIM}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Sanity check
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SANITY CHECK — BiasInferenceAgent")
print("=" * 60)

from src.models.bias_classifier import BiasInferenceAgent

agent = BiasInferenceAgent(MODEL_PATH, lex_extractor)

smoke = [
    ("The Federal Reserve held interest rates steady citing mixed signals.",
     "reuters.com", "Center"),
    ("Corporate greed is destroying workers and we need universal healthcare.",
     None, "Left/Hard Left"),
    ("Radical leftists are destroying our great nation with insane socialist policies!",
     "breitbart.com", "Hard Right"),
    ("Bipartisan lawmakers reached a pragmatic compromise on border security.",
     None, "Center"),
    ("Lower taxes and free enterprise are the keys to economic growth.",
     "wsj.com", "Right"),
]

print(f"\n{'Expected':<14} {'Predicted':<14} {'Conf':>5}  {'Cred':>5}  Text")
print("-" * 80)
for text, domain, expected in smoke:
    r = agent.analyze(text, domain=domain)
    ok = expected.split("/")[0].strip().lower() in r["bias_label"].lower()
    print(
        f"{'✓' if ok else '⚠'} {expected:<13} {r['bias_label']:<14} "
        f"{r['bias_confidence']:>5.3f}  {r['credibility_score']:>5.1f}  "
        f"{text[:45]}..."
    )

print("\n✓ Bias detector retraining complete.")