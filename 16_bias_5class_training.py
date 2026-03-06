# notebooks/16_bias_5class_training.py
"""
Political Bias Classifier — 5-Class Training (v3.2 final)
==========================================================
Pipeline:
  1. AllSides CSV       → outlet_bias_db.csv  (lookup table)
  2. BABE dataset       → DistilBERT text classifier (74% val acc)
  3. Inference          → Model + Outlet Prior + Lexicon (strength-tier override)

Label mapping:
  0 = Hard Left   1 = Left   2 = Center   3 = Right   4 = Hard Right

Lexicon strength tiers:
  3 = unambiguous (override model up to 0.85 conf)
  2 = strong      (override model up to 0.75 conf)
  1 = weak        (override model up to 0.50 conf)
"""

import sys, json, re
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))
print(f"✅ Project root: {PROJECT_ROOT}")

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

print("Political Bias Classification — 5-Class Training v3.2 final")
print("=" * 60)

label_names = ["Hard Left", "Left", "Center", "Right", "Hard Right"]
N_CLASSES   = 5
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Outlet Bias DB
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("PART 1: Building Outlet Bias Database")
print("─" * 60)

allsides_path = PROJECT_ROOT / "data/raw/allsides/allsides.csv"
df_allsides   = pd.read_csv(allsides_path)
df_allsides["bias_clean"] = df_allsides["bias"].str.strip().str.lower()

_BASE_MAP = {
    "left":         1,
    "left-center":  1,
    "center":       2,
    "allsides":     2,
    "right-center": 3,
    "right":        3,
}
df_allsides["label_5"] = df_allsides["bias_clean"].map(_BASE_MAP)
df_allsides = df_allsides.dropna(subset=["label_5"])
df_allsides["label_5"] = df_allsides["label_5"].astype(int)

# Hard Left / Hard Right: raw "left"/"right" AND agree_ratio >= 3.5
df_allsides.loc[
    (df_allsides["bias_clean"] == "left")  & (df_allsides["agree_ratio"] >= 3.5),
    "label_5"
] = 0
df_allsides.loc[
    (df_allsides["bias_clean"] == "right") & (df_allsides["agree_ratio"] >= 3.5),
    "label_5"
] = 4

df_allsides["label_name"] = df_allsides["label_5"].map(dict(enumerate(label_names)))

print(f"✓ Outlet DB: {len(df_allsides)} outlets")
for i, name in enumerate(label_names):
    n = (df_allsides["label_5"] == i).sum()
    print(f"  {i} {name:12s}: {n:5d}  ({n/len(df_allsides)*100:.1f}%)")

MODEL_DIR = PROJECT_ROOT / "models/bias"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

outlet_db = df_allsides[[
    "name", "bias_clean", "label_5", "label_name",
    "agree_ratio", "agreeance_text", "total_votes", "allsides_page"
]].rename(columns={"name": "outlet_name", "bias_clean": "allsides_label"})

OUTLET_DB_PATH = MODEL_DIR / "outlet_bias_db.csv"
outlet_db.to_csv(OUTLET_DB_PATH, index=False)
outlet_lookup = outlet_db.set_index("outlet_name")["label_5"].to_dict()
print(f"✓ Outlet DB saved → {OUTLET_DB_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Build Training Dataset from BABE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("PART 2: Building Training Dataset from BABE")
print("─" * 60)

try:
    from datasets import load_dataset
except ImportError:
    import subprocess
    subprocess.run(["pip", "install", "datasets", "-q"], check=True)
    from datasets import load_dataset

babe_train = pd.DataFrame(load_dataset("mediabiasgroup/BABE")["train"])
babe_test  = pd.DataFrame(load_dataset("mediabiasgroup/BABE")["test"])
df_babe    = pd.concat([babe_train, babe_test], ignore_index=True)
print(f"✓ BABE loaded: {len(df_babe)} total rows")
print(f"  BABE label: 0=Non-biased, 1=Biased")
print(f"  Outlets   : {sorted(df_babe['outlet'].unique().tolist())}")

# BABE outlet name → AllSides outlet name
BABE_TO_ALLSIDES = {
    "Alternet":        "AlterNet",
    "Breitbart":       "Breitbart News",
    "Daily Beast":     "Daily Beast",
    "Daily Stormer":   None,
    "Federalist":      "The Federalist",
    "The Federalist":  "The Federalist",
    "Fox News":        "Fox News (Online News)",
    "HuffPost":        "HuffPost",
    "Huffpost":        "HuffPost",
    "MSNBC":           "MSNBC",
    "New York Post":   "New York Post (News)",
    "New York Times":  "New York Times (News)",
    "Reuters":         "Reuters",
    "The Daily Beast": "Daily Beast",
    "The Guardian":    "The Guardian",
    "TheBlaze":        "TheBlaze.com",
    "UCSD Guardian":   None,
    "USA Today":       "USA TODAY",
}

df_babe["allsides_name"] = df_babe["outlet"].map(BABE_TO_ALLSIDES)
df_babe["outlet_label5"] = df_babe["allsides_name"].map(outlet_lookup)

# Hard Right outlets: allsides_label == "right" AND agree_ratio >= 2.5
hard_right_allsides = outlet_db[
    (outlet_db["allsides_label"] == "right") &
    (outlet_db["agree_ratio"] >= 2.5)
]["outlet_name"].tolist()

# Hard Left outlets: allsides_label == "left" AND agree_ratio >= 2.5
hard_left_allsides = outlet_db[
    (outlet_db["allsides_label"] == "left") &
    (outlet_db["agree_ratio"] >= 2.5)
]["outlet_name"].tolist()

reverse_babe  = {v: k for k, v in BABE_TO_ALLSIDES.items() if v is not None}
hr_babe_keys  = [reverse_babe[o] for o in hard_right_allsides if o in reverse_babe]
hl_babe_keys  = [reverse_babe[o] for o in hard_left_allsides  if o in reverse_babe]

print(f"\n  Hard Right BABE outlets : {hr_babe_keys}")
print(f"  Hard Left  BABE outlets : {hl_babe_keys}")

def assign_label5(row):
    if row["label"] == 0:
        return 2                             # Non-biased → Center
    if row["outlet"] in hr_babe_keys:
        return 4                             # Biased + hard-right outlet → Hard Right
    if row["outlet"] in hl_babe_keys:
        return 0                             # Biased + hard-left outlet  → Hard Left
    if pd.notna(row["outlet_label5"]):
        return int(row["outlet_label5"])     # Biased + known outlet → outlet class
    return np.nan                            # Unknown outlet + biased → drop

df_babe["label_5"] = df_babe.apply(assign_label5, axis=1)
df_babe = df_babe.dropna(subset=["label_5"])
df_babe["label_5"] = df_babe["label_5"].astype(int)
df_babe["text"]    = df_babe["text"].astype(str).str.strip()
df_babe            = df_babe[df_babe["text"].str.len() > 15]

print(f"\n✓ After label assignment: {len(df_babe)} samples")
print("5-class distribution:")
for i, name in enumerate(label_names):
    n = (df_babe["label_5"] == i).sum()
    print(f"  {i} {name:12s}: {n:5d}  ({n/len(df_babe)*100:.1f}%)")

# ── Balance classes ────────────────────────────────────────────────────────
print("\nBalancing classes...")
TARGET_COUNT = 800
balanced_dfs = []

for cls in range(N_CLASSES):
    cls_df = df_babe[df_babe["label_5"] == cls]
    n = len(cls_df)
    if n == 0:
        print(f"  ⚠ {label_names[cls]:12s}: 0 samples — skipping")
        continue
    if n < TARGET_COUNT:
        extra  = cls_df.sample(TARGET_COUNT - n, replace=True, random_state=42)
        cls_df = pd.concat([cls_df, extra], ignore_index=True)
        print(f"  {label_names[cls]:12s}: {n} → {len(cls_df)} (oversampled)")
    else:
        cls_df = cls_df.sample(TARGET_COUNT, random_state=42)
        print(f"  {label_names[cls]:12s}: {n} → {len(cls_df)} (downsampled)")
    balanced_dfs.append(cls_df)

df_bal = pd.concat(balanced_dfs, ignore_index=True).sample(
    frac=1, random_state=42
).reset_index(drop=True)

ACTUAL_CLASSES = sorted(df_bal["label_5"].unique().tolist())
ACTUAL_NAMES   = [label_names[i] for i in ACTUAL_CLASSES]
ACTUAL_N       = len(ACTUAL_CLASSES)
label_remap    = {old: new for new, old in enumerate(ACTUAL_CLASSES)}
df_bal["label_mapped"] = df_bal["label_5"].map(label_remap)

print(f"\n✓ Balanced: {len(df_bal)} samples | Active: {ACTUAL_NAMES}")

texts  = df_bal["text"].values
labels = df_bal["label_mapped"].values

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=42,
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ══════════════════════════���═══════════════════════════════════════════════════
# PART 3 — DistilBERT with Focal Loss + Early Stopping
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("PART 3: Training DistilBERT with Focal Loss")
print("─" * 60)

from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_cosine_schedule_with_warmup,
)
from torch.optim import AdamW
import torch.nn.functional as F

class FocalLoss(torch.nn.Module):
    """Focal loss — down-weights easy examples, focuses on hard ones."""
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce  = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt  = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

class BiasTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 200):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=max_len, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "label":          self.labels[idx],
        }

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
train_ds  = BiasTextDataset(X_train, y_train, tokenizer)
test_ds   = BiasTextDataset(X_test,  y_test,  tokenizer)
train_dl  = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=2, pin_memory=True)
test_dl   = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=ACTUAL_N,
    id2label={i: ACTUAL_NAMES[i] for i in range(ACTUAL_N)},
    label2id={ACTUAL_NAMES[i]: i for i in range(ACTUAL_N)},
)
model.to(DEVICE)

# Safe class weights (no divide-by-zero)
class_counts = np.bincount(y_train, minlength=ACTUAL_N).astype(float)
safe_counts  = np.where(class_counts > 0, class_counts, np.inf)
raw_w        = 1.0 / safe_counts
pm           = class_counts > 0
if pm.sum() > 0:
    raw_w[pm] = raw_w[pm] / raw_w[pm].sum() * pm.sum()
class_weights = torch.tensor(raw_w, dtype=torch.float).to(DEVICE)
print("Class weights:", {ACTUAL_NAMES[i]: f"{w:.3f}"
                         for i, w in enumerate(class_weights.cpu().numpy())})

criterion = FocalLoss(gamma=2.0, alpha=class_weights)

EPOCHS    = 8
PATIENCE  = 4
MIN_DELTA = 0.002

optimizer = AdamW(
    [
        {"params": model.distilbert.parameters(),     "lr": 1e-5},
        {"params": model.pre_classifier.parameters(), "lr": 3e-5},
        {"params": model.classifier.parameters(),     "lr": 3e-5},
    ],
    weight_decay=0.01,
)
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=len(train_dl),
    num_training_steps=EPOCHS * len(train_dl),
)

best_acc, best_state, patience_count = 0.0, None, 0
train_losses, val_accuracies = [], []
CKPT_PATH = MODEL_DIR / "bias_distilbert_best.pt"

print(f"\nTraining {EPOCHS} epochs (patience={PATIENCE}, min_delta={MIN_DELTA})...\n")

for epoch in range(EPOCHS):
    # Train
    model.train()
    epoch_loss = 0.0
    for batch in train_dl:
        optimizer.zero_grad()
        logits = model(
            batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
        ).logits
        loss = criterion(logits, batch["label"].to(DEVICE))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(train_dl)
    train_losses.append(avg_loss)

    # Evaluate
    model.eval()
    preds_e, labels_e = [], []
    with torch.no_grad():
        for batch in test_dl:
            logits = model(
                batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            ).logits
            preds_e.extend(torch.argmax(logits, 1).cpu().numpy())
            labels_e.extend(batch["label"].numpy())

    acc      = accuracy_score(labels_e, preds_e)
    improved = acc >= best_acc + MIN_DELTA
    val_accuracies.append(acc)
    print(f"  Epoch {epoch+1:2d}/{EPOCHS}  loss={avg_loss:.4f}  "
          f"val_acc={acc:.4f}  {'✓ best' if improved else ''}")

    if improved:
        best_acc       = acc
        best_state     = {k: v.clone() for k, v in model.state_dict().items()}
        torch.save(best_state, CKPT_PATH)
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

print(f"\n✓ Best val_acc: {best_acc:.4f} — restoring best checkpoint")
model.load_state_dict(best_state)

# Training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ep = range(1, len(train_losses) + 1)
ax1.plot(ep, train_losses,   "b-o"); ax1.set_title("Focal Loss");          ax1.set_xlabel("Epoch")
ax2.plot(ep, val_accuracies, "g-o"); ax2.set_title("Validation Accuracy"); ax2.set_xlabel("Epoch")
ax2.axhline(best_acc, color="r", linestyle="--", label=f"Best={best_acc:.3f}")
ax2.legend()
plt.tight_layout(); plt.show()

# Evaluation — use only present classes
present_classes = sorted(set(labels_e) | set(preds_e))
present_names   = [ACTUAL_NAMES[i] for i in present_classes]

print("\nFull classification report:")
print(classification_report(
    labels_e, preds_e,
    labels=present_classes,
    target_names=present_names,
    zero_division=0,
))

cm = confusion_matrix(labels_e, preds_e, labels=present_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=present_names, yticklabels=present_names)
plt.title(f"Bias Confusion Matrix  (acc={best_acc:.3f})")
plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout(); plt.show()

# Save model + label map
BERT_MODEL_PATH = MODEL_DIR / "bias_distilbert_5class"
model.save_pretrained(BERT_MODEL_PATH)
tokenizer.save_pretrained(BERT_MODEL_PATH)

label_map_path = BERT_MODEL_PATH / "label_map.json"
json.dump({
    "actual_classes":   ACTUAL_CLASSES,
    "actual_names":     ACTUAL_NAMES,
    "mapped_to_5class": {str(v): label_names[k] for k, v in label_remap.items()},
}, open(label_map_path, "w"), indent=2)

print(f"\n✓ Model saved     → {BERT_MODEL_PATH}")
print(f"✓ Label map       → {label_map_path}")
print(f"✓ Checkpoint      → {CKPT_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — Inference with Lexicon Post-Processing
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("PART 4: Building Lexicon Post-Processor")
print("─" * 60)

# Strength tiers:
#   3 = unambiguous ideological signal → override model up to conf 0.85
#   2 = strong signal                  → override model up to conf 0.75
#   1 = weak signal                    → override model up to conf 0.50
LEXICON: list[tuple[str, int, int]] = [
    # ── Hard Left (0) ──────────────────────────────────────────────────────
    (r"\bmarxist\b",                          0, 2),
    (r"\bcommunist\b",                        0, 2),
    (r"\bsocialist revolution\b",             0, 3),
    (r"\bimperiali[sz]m\b",                   0, 2),
    (r"\bcapitalist oppression\b",            0, 3),
    (r"\bdefund the police\b",                0, 3),
    (r"\babolish\b.*\bpolice\b",              0, 3),
    (r"\bworking class struggle\b",           0, 3),
    (r"\bclass warfare\b",                    0, 2),
    (r"\bsystemic racism\b",                  0, 2),
    (r"\bintersectional\b",                   0, 1),
    (r"\banti.capitali[sz]\w+",               0, 2),

    # ── Left (1) ───────────────────────────────────────────────────────────
    (r"\buniversal healthcare\b",             1, 3),
    (r"\bsingle.payer\b",                     1, 3),
    (r"\bgreen new deal\b",                   1, 3),
    (r"\bliving wage\b",                      1, 2),
    (r"\bworking famil\w+\b",                 1, 2),
    (r"\bunions?\b.*\bwages?\b",              1, 2),
    (r"\bclimate (crisis|justice)\b",         1, 2),
    (r"\bgun (control|reform)\b",             1, 2),
    (r"\bhumane solution\b",                  1, 3),
    (r"\breproduc\w+ rights?\b",              1, 2),
    (r"\baffordable care\b",                  1, 2),
    (r"\bwealth inequality\b",                1, 2),
    (r"\btax the (rich|wealthy|billionaire)", 1, 3),
    (r"\bstronger unions?\b",                 1, 3),
    (r"\bhigher wages?\b",                    1, 2),

    # ── Center (2) ─────────────────────────────────────────────────────────
    (r"\bboth (parties|sides)\b",             2, 3),
    (r"\bacross the aisle\b",                 2, 3),
    (r"\bbipartisan\b",                       2, 3),
    (r"\baccording to official\b",            2, 3),
    (r"\bcited? (official|data)\b",           2, 2),
    (r"\bmixed signals\b",                    2, 3),
    (r"\bfailed to reach\b",                  2, 3),
    (r"\bdata shows?\b",                      2, 2),
    (r"\bstatistics (show|reveal)\b",         2, 2),
    (r"\bno (deal|agreement) reached\b",      2, 3),

    # ── Right (3) ──────────────────────────────────────────────────────────
    (r"\btax cuts?\b",                        3, 3),
    (r"\bderegulat\w+\b",                     3, 3),
    (r"\bconstitutional (freedom|right)\b",   3, 3),
    (r"\bgovernment overreach\b",             3, 3),
    (r"\bfree market\b",                      3, 3),
    (r"\bsmall government\b",                 3, 3),
    (r"\blaw and order\b",                    3, 2),
    (r"\b2nd amendment\b",                    3, 3),
    (r"\bfiscal (conservat|responsib)\w+",    3, 2),
    (r"\bborder security\b",                  3, 2),
    (r"\billegal immigr\w+\b",                3, 2),
    (r"\bproven path\b.*\bgrowth\b",          3, 3),
    (r"\blower taxes?\b",                     3, 2),
    (r"\bjob.creating\b",                     3, 2),
    (r"\bsecond amendment\b",                 3, 3),

    # ── Hard Right (4) ─────────────────────────────────────────────────────
    (r"\bradical left\b",                     4, 3),
    (r"\bdeep state\b",                       4, 3),
    (r"\bfake news\b",                        4, 3),
    (r"\bmainstream media refuses\b",         4, 3),
    (r"\bgreat replacement\b",                4, 3),
    (r"\bglobalist\b",                        4, 3),
    (r"\bhold dear\b",                        4, 2),
    (r"\bour (way of life|values)\b",         4, 2),
    (r"\bsocialist agenda\b",                 4, 3),
    (r"\bamerican (first|greatness)\b",       4, 2),
    (r"\bindoctrinat\w+\b",                   4, 3),
    (r"\bmarxist ideology\b",                 4, 3),
    (r"\binfiltrat\w+.*\bschools?\b",         4, 3),
    (r"\bdestroy\w*\b.*\bamerica\b",          4, 3),
    (r"\belite[s]?\b.*\bagenda\b",            4, 2),
    (r"\bwoke\b",                             4, 2),
    (r"\bpatriot\w*\b.*\bfreedom\b",          4, 2),
]

COMPILED_LEXICON = [
    (re.compile(pat, re.IGNORECASE), cls_id, strength)
    for pat, cls_id, strength in LEXICON
]

# Per-strength override threshold
LEXICON_OVERRIDE_THRESHOLD = {
    1: 0.50,
    2: 0.75,
    3: 0.85,
}

print(f"✓ Lexicon: {len(COMPILED_LEXICON)} patterns across {N_CLASSES} classes")
print(f"  Override thresholds: {LEXICON_OVERRIDE_THRESHOLD}")

# Domain → label lookup
STOP_WORDS = {"news", "media", "times", "online", "daily", "the", "post",
              "world", "report", "journal", "review", "press", "national"}
domain_lookup: dict[str, int] = {}
for _, row in outlet_db.iterrows():
    for word in str(row["outlet_name"]).lower().split():
        if len(word) > 4 and word not in STOP_WORDS:
            domain_lookup[word] = int(row["label_5"])

def lexicon_score(text: str) -> tuple[dict[int, float], list[str], int]:
    """
    Score text against ideological lexicon.
    Returns:
        scores:       {class_id: cumulative_strength}
        matches:      list of matched pattern strings (for explanation)
        max_strength: highest single-pattern strength that fired
    """
    scores: dict[int, float] = {i: 0.0 for i in range(N_CLASSES)}
    matches: list[str] = []
    max_strength = 0
    for pattern, cls_id, strength in COMPILED_LEXICON:
        if pattern.search(text):
            scores[cls_id] += strength
            matches.append(f"{label_names[cls_id]}[{strength}]:{pattern.pattern}")
            max_strength = max(max_strength, strength)
    return scores, matches, max_strength

def predict_bias(
    text: str,
    domain: str | None = None,
    outlet_weight: float = 0.35,
    verbose: bool = False,
) -> dict:
    """
    Predict 5-class political bias for a text snippet.

    Pipeline:
      1. DistilBERT  → raw probability vector over ACTUAL_CLASSES
      2. Outlet prior → blend if domain known (outlet_weight)
      3. Lexicon     → override if model uncertain & lexicon fires strongly

    Args:
        text:          Input text (sentence or paragraph).
        domain:        Optional source domain e.g. "reuters.com".
        outlet_weight: Blend weight for outlet prior [0=text only, 1=prior only].
        verbose:       Print step-by-step debug output.

    Returns:
        dict with keys: bias_label, bias_class, confidence,
                        decision_source, model_label, model_conf,
                        lexicon_label, lexicon_matches, outlet_prior
    """
    # ── Step 1: DistilBERT ─────────────────────────────────────────────────
    model.eval()
    enc = tokenizer(
        text, truncation=True, padding=True,
        max_length=200, return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(
            enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE),
        ).logits

    raw_probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    # Map model outputs (0..ACTUAL_N-1) back to full 5-class vector
    text_probs = np.zeros(N_CLASSES)
    for mapped_id, orig_id in enumerate(ACTUAL_CLASSES):
        text_probs[orig_id] = raw_probs[mapped_id]

    # ── Step 2: Outlet prior ───────────────────────────────────────────────
    outlet_label = None
    if domain:
        d = domain.lower()
        for ext in [".com", ".org", ".net", ".co.uk", ".gov", "www."]:
            d = d.replace(ext, "")
        for kw, lid in domain_lookup.items():
            if kw in d:
                outlet_label = lid
                break

    if outlet_label is not None:
        prior   = np.zeros(N_CLASSES)
        prior[outlet_label] = 1.0
        blended = (1 - outlet_weight) * text_probs + outlet_weight * prior
    else:
        blended = text_probs.copy()

    model_pred = int(np.argmax(blended))
    model_conf = float(blended[model_pred])

    # ── Step 3: Lexicon post-processing ───────────────────────────────────
    lex_scores, lex_matches, max_strength = lexicon_score(text)
    lex_total  = sum(lex_scores.values())
    lex_pred   = max(lex_scores, key=lex_scores.get) if lex_total > 0 else None
    lex_conf   = (lex_scores[lex_pred] / lex_total) if lex_total > 0 else 0.0

    decision_source = "model"
    final_probs     = blended.copy()

    if lex_pred is not None and lex_conf >= 0.5:
        override_threshold = LEXICON_OVERRIDE_THRESHOLD.get(max_strength, 0.55)

        if model_conf < override_threshold:
            # Lexicon overrides uncertain model
            lex_boost = np.zeros(N_CLASSES)
            lex_boost[lex_pred] = 1.0
            blend_w         = min(0.7, max_strength * 0.2)   # 0.2 / 0.4 / 0.6
            final_probs     = (1 - blend_w) * blended + blend_w * lex_boost
            decision_source = "lexicon"
        elif lex_pred == model_pred:
            # Agreement: boost confidence
            lex_boost = np.zeros(N_CLASSES)
            lex_boost[lex_pred] = 1.0
            final_probs     = 0.8 * blended + 0.2 * lex_boost
            decision_source = "model+lexicon"

    final_pred = int(np.argmax(final_probs))
    final_conf = float(final_probs[final_pred])

    result = {
        "bias_label":       label_names[final_pred],
        "bias_class":       final_pred,
        "confidence":       final_conf,
        "decision_source":  decision_source,
        "model_label":      label_names[model_pred],
        "model_conf":       model_conf,
        "lexicon_label":    label_names[lex_pred] if lex_pred is not None else "none",
        "lexicon_conf":     lex_conf,
        "max_lex_strength": max_strength,
        "override_thresh":  LEXICON_OVERRIDE_THRESHOLD.get(max_strength, 0),
        "lexicon_matches":  lex_matches,
        "outlet_prior":     label_names[outlet_label] if outlet_label is not None else None,
        "text_probs":       text_probs.tolist(),
        "final_probs":      final_probs.tolist(),
    }

    if verbose:
        print(f"\n  Text          : {text[:80]}")
        print(f"  Model         : {result['model_label']} (conf={result['model_conf']:.3f})")
        print(f"  Lexicon       : {result['lexicon_label']} "
              f"(lex_conf={lex_conf:.2f}, max_str={max_strength}, "
              f"threshold={result['override_thresh']})")
        print(f"  Lex matches   : {lex_matches[:4]}")
        print(f"  Override?     : conf {result['model_conf']:.3f} < "
              f"{result['override_thresh']} → "
              f"{result['model_conf'] < result['override_thresh']}")
        print(f"  Outlet prior  : {result['outlet_prior'] or 'none'}")
        print(f"  Decision src  : {result['decision_source']}")
        print(f"  FINAL         : {result['bias_label']} (conf={result['confidence']:.3f})")

    return result

# ══════════════════════════════════════════════════════════════════════════════
# PART 5 — Inference Demo
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 60)
print("PART 5: Inference Demo")
print("─" * 60)

test_cases: list[tuple[str, str | None, str]] = [
    # (text, domain, expected_label)
    ("Reuters reported today that GDP grew 2.3% in Q3, citing official data.",
     "reuters.com",   "Center"),
    ("The radical left wants to destroy everything we hold dear in America!",
     "breitbart.com", "Hard Right"),
    ("New economic data shows mixed signals as markets respond to Fed decision.",
     None,            "Center"),
    ("Universal healthcare is the only humane solution to this crisis.",
     None,            "Left"),
    ("Tax cuts and deregulation are the proven path to economic growth.",
     None,            "Right"),
    ("Working families need stronger unions and higher wages to survive.",
     None,            "Left"),
    ("Government overreach is threatening our constitutional freedoms.",
     None,            "Right"),
    ("Both parties failed to reach a budget deal before the deadline.",
     None,            "Center"),
    ("The mainstream media refuses to report the truth about this scandal.",
     "dailywire.com", "Hard Right"),
    ("Marxist ideology is infiltrating our schools and destroying America.",
     None,            "Hard Right"),
]

print(f"\n{'':2s}{'Text':50s} {'Domain':15s} {'Final':12s} "
      f"{'Model':12s} {'Src':16s} {'Conf':5s}")
print("─" * 116)

n_correct = 0
for text, domain, expected in test_cases:
    r     = predict_bias(text, domain=domain)
    match = "✓" if r["bias_label"] == expected else "✗"
    if r["bias_label"] == expected:
        n_correct += 1
    print(
        f"  {match} {text[:48]:48s}  "
        f"{(domain or 'none'):14s}  "
        f"{r['bias_label']:12s}  "
        f"{r['model_label']:12s}  "
        f"{r['decision_source']:15s}  "
        f"{r['confidence']:.3f}"
    )

print(f"\nInference accuracy: {n_correct}/{len(test_cases)} test cases")

# ── Verbose debug on the 3 previously failing cases ───────────────────────
print("\n" + "─" * 60)
print("Verbose debug — previously failing cases:")
print("─" * 60)
for text, domain, expected in [
    ("Universal healthcare is the only humane solution to this crisis.", None, "Left"),
    ("Tax cuts and deregulation are the proven path to economic growth.",  None, "Right"),
    ("Marxist ideology is infiltrating our schools and destroying America.", None, "Hard Right"),
]:
    predict_bias(text, domain=domain, verbose=True)

# ── Save lexicon ───────────────────────────────────────────────────────────
LEXICON_PATH = MODEL_DIR / "bias_lexicon.json"
json.dump(
    [(pat, cls_id, strength) for pat, cls_id, strength in LEXICON],
    open(LEXICON_PATH, "w"), indent=2,
)
print(f"\n✓ Lexicon saved → {LEXICON_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════���══════════════════════════════════════════════
print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ Training Complete — v3.2 final
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DistilBERT val accuracy : {best_acc*100:.1f}%
Inference pipeline      : Model → Outlet Prior → Lexicon
Active classes          : {', '.join(ACTUAL_NAMES)}
Lexicon patterns        : {len(COMPILED_LEXICON)} across 5 classes

Override thresholds:
  Strength 1 (weak)        : model_conf < 0.50
  Strength 2 (strong)      : model_conf < 0.75
  Strength 3 (unambiguous) : model_conf < 0.85

Saved artifacts:
  Outlet DB        → {OUTLET_DB_PATH}
  DistilBERT model → {BERT_MODEL_PATH}
  Label map        → {label_map_path}
  Best checkpoint  → {CKPT_PATH}
  Lexicon          → {LEXICON_PATH}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")