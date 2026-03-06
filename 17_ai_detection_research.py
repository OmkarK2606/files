# notebooks/17_ai_detection_research.py
"""
AI Content Detection — Research Grade v1.2
==========================================
FIXES from v1.1:
  1. EmptyDataError fix: safe CSV loader — empty/corrupt file → fresh start
  2. Save paths fixed: saves to BOTH ai_detector_research_v1.pt AND
     ai_content_detector.pth so all callers find it
  3. API key via Colab Secrets (userdata) — never via input()
  4. Gemini generation: proper resume from partial file, quota handling
  5. CPU-safe training: batch_size=8 on CPU, 16 on GPU

LABEL MAPPING:  0 = Human  |  1 = AI-Generated

DO NOT use ISOT/Fake.csv as AI data — it is human-written fake news.
"""

import sys
import json
import time
import warnings
import shutil
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings("ignore")
print(f"✅ Project root: {PROJECT_ROOT}")

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score,
    roc_auc_score, average_precision_score,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

import subprocess
for pkg in ["google-generativeai", "newspaper3k", "lxml_html_clean"]:
    subprocess.run(["pip", "install", pkg, "-q"], check=False)

# ─────────────────────────────────────────────────────────────────────────────
# Feature extractor
# ─────────────────────────────────────────────────────────────────────────────
from src.feature_engineering.combined_features import CombinedFeatureExtractor

print("\nInitialising feature extractors...")
FEATURE_EXTRACTOR = CombinedFeatureExtractor()
print(f"✓ Feature vector: {FEATURE_EXTRACTOR.feature_dim()}-dim")

# ────────────────────────��────────────────────────────────────────────────────
# PART 1 — Gemini Data Generation
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("PART 1: Data Generation — Gemini-2.0-flash")
print("─" * 60)

import google.generativeai as genai
import os

# ── API key: Colab Secrets first, env var second, input last resort ───────────
API_KEY = None
try:
    from google.colab import userdata
    API_KEY = userdata.get("GEMINI_API_KEY")
    if API_KEY:
        print("✓ Gemini API key loaded from Colab Secrets")
except Exception:
    pass

if not API_KEY:
    API_KEY = os.environ.get("GEMINI_API_KEY")
    if API_KEY:
        print("✓ Gemini API key loaded from environment variable")

if not API_KEY:
    print("⚠ No API key found in Colab Secrets or environment.")
    print("  To avoid exposing keys: Colab sidebar → 🔑 Secrets → Add GEMINI_API_KEY")
    API_KEY = input("Paste your Gemini API key (will not be stored): ").strip()

if not API_KEY:
    raise ValueError(
        "No Gemini API key provided.\n"
        "Add it to Colab Secrets: sidebar → 🔑 → GEMINI_API_KEY"
    )

genai.configure(api_key=API_KEY)
gemini = genai.GenerativeModel("gemini-2.0-flash")
print("✓ Gemini configured")

# ── Load ISOT headlines for prompts ──────────────────────────────────────────
ISOT_PATH = PROJECT_ROOT / "data/raw/ISOT/True.csv"
df_isot   = pd.read_csv(ISOT_PATH).dropna(subset=["title", "text"])
df_isot   = df_isot[df_isot["text"].str.len() > 200]
print(f"✓ ISOT True.csv: {len(df_isot)} human articles")

AI_GEN_PATH = PROJECT_ROOT / "data/raw/ai_content/gemini"
AI_GEN_PATH.mkdir(parents=True, exist_ok=True)
AI_GEN_CSV  = AI_GEN_PATH / "gemini_news_500.csv"
N_GENERATE  = 500

PROMPT_TEMPLATE = (
    "Write a Reuters-style news article for the following headline.\n"
    "150-250 words, journalistic style, include quotes from named sources.\n"
    "Start directly with the article — no preamble.\n\n"
    "Headline: {headline}"
)

# ── FIX 1: Safe CSV loader — empty/corrupt file → fresh start ─────────────────
def _safe_load_csv(path: Path) -> pd.DataFrame:
    """Load CSV safely. Returns empty DataFrame on any error."""
    if not path.exists():
        return pd.DataFrame(columns=["text", "headline", "label", "source"])
    try:
        df = pd.read_csv(path)
        # Validate: must have rows AND required columns
        if df.empty or "text" not in df.columns or "headline" not in df.columns:
            raise ValueError(f"Empty or missing columns: {df.columns.tolist()}")
        print(f"✓ Resuming from existing file: {len(df)} articles")
        return df
    except Exception as e:
        print(f"  ↳ Existing CSV unusable ({e}) — starting fresh")
        path.unlink(missing_ok=True)   # delete corrupt file
        return pd.DataFrame(columns=["text", "headline", "label", "source"])


df_ai_gen = _safe_load_csv(AI_GEN_CSV)

# ── Generate remaining articles ───────────────────────────────────────────────
if len(df_ai_gen) < N_GENERATE:
    need          = N_GENERATE - len(df_ai_gen)
    generated     = df_ai_gen.to_dict("records")
    already_done  = set(df_ai_gen["headline"].values) if len(df_ai_gen) > 0 else set()
    headlines     = df_isot["title"].sample(
        min(N_GENERATE + 50, len(df_isot)), random_state=42   # +50 buffer for skips
    ).values
    failed        = 0
    quota_hit     = False

    print(f"Generating {need} more articles (have {len(df_ai_gen)}, need {N_GENERATE})...")

    for headline in headlines:
        if len(generated) >= N_GENERATE or quota_hit:
            break
        if headline in already_done:
            continue
        try:
            response = gemini.generate_content(
                PROMPT_TEMPLATE.format(headline=headline),
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=400, temperature=0.9,
                ),
            )
            text = response.text.strip()
            if len(text) > 100:
                generated.append({
                    "text":     text,
                    "headline": headline,
                    "label":    1,
                    "source":   "gemini",
                })
                already_done.add(headline)

            # Save checkpoint every 50 articles
            if len(generated) % 50 == 0 and len(generated) > 0:
                pd.DataFrame(generated).to_csv(AI_GEN_CSV, index=False)
                print(f"  ✓ Checkpoint: {len(generated)} articles saved")

            time.sleep(4.1)   # stay within 15 RPM free tier

        except Exception as e:
            err_str = str(e)
            failed += 1
            if "429" in err_str:
                print(f"  ⚠ Rate limit (429) — waiting 65s...")
                time.sleep(65)
            elif any(x in err_str for x in ["PerDay", "quota", "RESOURCE_EXHAUSTED"]):
                print(f"  ⚠ Daily quota hit — stopping at {len(generated)} articles")
                quota_hit = True
            else:
                print(f"  ⚠ Error on '{headline[:50]}': {err_str[:80]}")
                if failed > 10:
                    print("  ⚠ Too many failures — stopping generation")
                    break

    # Final save
    df_ai_gen = pd.DataFrame(generated)
    df_ai_gen.to_csv(AI_GEN_CSV, index=False)
    print(f"✓ Generation complete: {len(df_ai_gen)} AI articles saved")
else:
    print(f"✓ Already have {len(df_ai_gen)} articles — skipping generation")

# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Build Dataset
# NOTE: ISOT/Fake.csv is NOT used — it is human-written fake news, not AI text
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("PART 2: Building Training Dataset")
print("─" * 60)

# ── Human sources ────���────────────────────────────────────────────────────────
df_human_news           = df_isot[["text"]].sample(
    min(len(df_isot), 3000), random_state=42
).copy()
df_human_news["label"]  = 0
df_human_news["source"] = "isot_human"

EXT_PATH = PROJECT_ROOT / "data/external/ai_vs_human_text.csv"
df_ext   = pd.read_csv(EXT_PATH, engine="python", on_bad_lines="skip")

df_ext_human           = df_ext[df_ext["generated"] == 0][["text"]].copy()
df_ext_human["label"]  = 0
df_ext_human["source"] = "essay_human"

print(f"✓ Human — ISOT news  : {len(df_human_news)}")
print(f"✓ Human — essays     : {len(df_ext_human)}")

# ── AI sources ────────────────────────────────────────────────────────────────
ai_dfs = []

if len(df_ai_gen) > 0:
    df_g           = df_ai_gen[["text"]].copy()
    df_g["label"]  = 1
    df_g["source"] = "gemini_ai"
    ai_dfs.append(df_g)
    print(f"✓ AI — Gemini news   : {len(df_g)}")

df_ext_ai           = df_ext[df_ext["generated"] == 1][["text"]].copy()
df_ext_ai["label"]  = 1
df_ext_ai["source"] = "essay_ai"
ai_dfs.append(df_ext_ai)
print(f"✓ AI — essays        : {len(df_ext_ai)}")

# Optional: Claude / GPT / Perplexity folders
for folder_name, source_label in [
    ("claude",     "claude_ai"),
    ("gpt",        "gpt_ai"),
    ("perplexity", "perplexity_ai"),
]:
    folder = PROJECT_ROOT / "data/raw/ai_content" / folder_name
    if folder.exists():
        txts = [
            f.read_text(errors="ignore").strip()
            for f in folder.glob("*.txt")
            if len(f.read_text(errors="ignore").strip()) > 100
        ]
        if txts:
            df_f           = pd.DataFrame({"text": txts})
            df_f["label"]  = 1
            df_f["source"] = source_label
            ai_dfs.append(df_f)
            print(f"✓ AI — {source_label:<14}: {len(df_f)}")

# ── Combine and balance ───────────────────────────────────────────────────────
df_human_all = pd.concat([df_human_news, df_ext_human], ignore_index=True)
df_ai_all    = pd.concat(ai_dfs, ignore_index=True)

df_all       = pd.concat([df_human_all, df_ai_all], ignore_index=True)
df_all["text"] = df_all["text"].astype(str).str.strip()
df_all       = df_all[df_all["text"].str.len() > 100].drop_duplicates(subset=["text"])

n_per = min(
    int((df_all["label"] == 0).sum()),
    int((df_all["label"] == 1).sum()),
    2500,
)

df_balanced = pd.concat([
    df_all[df_all["label"] == 0].sample(n_per, random_state=42),
    df_all[df_all["label"] == 1].sample(n_per, random_state=42),
]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n✓ Balanced dataset: {len(df_balanced)} samples ({n_per} per class)")
print("Source breakdown:")
print(df_balanced["source"].value_counts().to_string())

texts  = df_balanced["text"].values
labels = df_balanced["label"].values

X_train, X_tmp, y_train, y_tmp = train_test_split(
    texts, labels, test_size=0.3, stratify=labels, random_state=42,
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42,
)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Train Model
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("PART 3: Training Binary AI Detector")
print("─" * 60)

from src.models.ai_content_classifier import AIContentClassifier

# Smaller batch on CPU to avoid RAM OOM
_batch = 8 if DEVICE.type == "cpu" else 16
print(f"Batch size: {_batch}  (device={DEVICE})")

classifier = AIContentClassifier(
    n_classes=2,
    batch_size=_batch,
    epochs=10,
    lr_bert=1e-5,
    lr_head=3e-5,
    patience=3,
    min_delta=0.003,
)
classifier.train(X_train, y_train, X_val, y_val)

# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — Evaluate
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("PART 4: Evaluation")
print("─" * 60)

preds, probs, _ = classifier.predict(X_test)

print("\nClassification Report:")
print(classification_report(
    y_test, preds,
    target_names=["Human", "AI-Generated"],
    digits=4,
))

acc   = accuracy_score(y_test, preds)
auroc = roc_auc_score(y_test, probs[:, 1])
ap    = average_precision_score(y_test, probs[:, 1])

print(f"Accuracy : {acc:.4f}")
print(f"AUROC    : {auroc:.4f}  (target: >0.90)")
print(f"Avg Prec : {ap:.4f}")

# ── P(AI) direction check — critical sanity test ──────────────────────────────
ai_probs  = probs[:, 1]
is_human  = (y_test == 0)
is_ai_lbl = (y_test == 1)
mean_p_ai_human = ai_probs[is_human].mean()
mean_p_ai_ai    = ai_probs[is_ai_lbl].mean()
direction_ok    = mean_p_ai_human < 0.35 and mean_p_ai_ai > 0.65

print(f"\nP(AI) direction check:")
print(f"  True Human — mean P(AI): {mean_p_ai_human:.3f}  "
      f"{'✓' if mean_p_ai_human < 0.35 else '⚠'} (want < 0.35)")
print(f"  True AI    — mean P(AI): {mean_p_ai_ai:.3f}  "
      f"{'✓' if mean_p_ai_ai > 0.65 else '⚠'} (want > 0.65)")
if not direction_ok:
    print("  ⚠ P(AI) direction wrong — check HUMAN_CLASS_IDX in classifier")

# ── Confusion matrix ─────────────────────────────────────────────────────────
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Human", "AI-Generated"],
    yticklabels=["Human", "AI-Generated"],
)
plt.title(f"AI Detection  (acc={acc:.3f}  AUROC={auroc:.3f})")
plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# PART 5 — Save
# FIX 2: Save to BOTH paths so all callers find the model
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("PART 5: Saving Model")
print("─" * 60)

MODEL_DIR = PROJECT_ROOT / "models/ai_content"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Primary path — what AIDetectionAgent looks for first
PRIMARY_PATH = MODEL_DIR / "ai_detector_research_v1.pt"
classifier.save(PRIMARY_PATH)
print(f"✓ Saved (primary) → {PRIMARY_PATH}")

# Secondary alias — fallback path in AIDetectionAgent.__init__
ALIAS_PATH = MODEL_DIR / "ai_content_detector.pth"
shutil.copy(PRIMARY_PATH, ALIAS_PATH)
print(f"✓ Copied (alias)  → {ALIAS_PATH}")

# Legacy name from v1.1 (keep for backward compat)
LEGACY_PATH = MODEL_DIR / "ai_content_detector_external_ft.pth"
shutil.copy(PRIMARY_PATH, LEGACY_PATH)
print(f"✓ Copied (legacy) → {LEGACY_PATH}")

# ── Save metrics ──────────────────────────────────────────────────────────────
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

metrics = {
    "accuracy":          round(float(acc),   4),
    "auroc":             round(float(auroc), 4),
    "avg_precision":     round(float(ap),    4),
    "n_train":           int(len(X_train)),
    "n_val":             int(len(X_val)),
    "n_test":            int(len(X_test)),
    "mean_p_ai_human":   round(float(mean_p_ai_human), 4),
    "mean_p_ai_ai":      round(float(mean_p_ai_ai),    4),
    "direction_ok":      direction_ok,
    "batch_size":        _batch,
    "device":            str(DEVICE),
    "version":           "v1.2",
    "fixes":             [
        "EmptyDataError safe CSV loader",
        "Save to all 3 path aliases",
        "ISOT Fake.csv NOT used as AI data",
        "API key via Colab Secrets",
        "CPU-safe batch size",
    ],
}
metrics_path = RESULTS_DIR / "ai_detection_metrics_v1.2.json"
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"✓ Metrics saved → {metrics_path}")

print("\n" + "=" * 60)
print("✅ AI detection training complete (v1.2)")
print(f"   Accuracy : {acc:.4f}")
print(f"   AUROC    : {auroc:.4f}")
print(f"   Direction: {'✓ correct' if direction_ok else '⚠ CHECK P(AI) DIRECTION'}")
print(f"   Models at: {MODEL_DIR}/")
print(f"     → ai_detector_research_v1.pt   (primary)")
print(f"     → ai_content_detector.pth       (alias)")
print(f"     → ai_content_detector_external_ft.pth  (legacy)")
print("\nNext: run notebooks/13_complete_pipeline_test.py")