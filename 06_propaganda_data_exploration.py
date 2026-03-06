# ===============================================================
# Project root (Drive-based)
# ===============================================================
import sys
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")

if not PROJECT_ROOT.exists():
    raise RuntimeError("❌ Project root not found")

sys.path.insert(0, str(PROJECT_ROOT))
print("✅ Project root:", PROJECT_ROOT)

# ===============================================================
# Imports
# ===============================================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from src.preprocessing.propaganda_data_loader import PropagandaDataLoader
from src.utils.helpers import load_config

# ===============================================================
# Load config
# ===============================================================
config = load_config(PROJECT_ROOT / "config.yaml")

DATA_PROCESSED = PROJECT_ROOT / config["paths"]["data_processed"]
RESULTS_DIR = PROJECT_ROOT / config["paths"]["results"]

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ===============================================================
# Load SemEval propaganda dataset
# ===============================================================
print("\nPropaganda Data Exploration")
print("=" * 60)

semeval_dir = PROJECT_ROOT / "data/raw/semeval_propaganda"
loader = PropagandaDataLoader(semeval_dir)

# Extract article IDs from filenames
article_ids = sorted(
    p.stem.replace("article", "")
    for p in (semeval_dir / "train-articles").glob("article*.txt")
)

dataset = loader.create_dataset(article_ids)

print(f"Total articles loaded: {len(dataset)}")
print("\nSample article:\n")
print(dataset[0]["text"][:500])

# ===============================================================
# Dataset statistics
# ===============================================================
stats = loader.get_statistics(dataset)

print("\nDataset Statistics")
print("=" * 60)
for k, v in stats.items():
    print(f"{k}: {v}")

# ===============================================================
# Technique distribution
# ===============================================================
tech_dist = pd.Series(stats["technique_distribution"]).sort_values(ascending=False)

plt.figure(figsize=(14, 8))
tech_dist.plot(kind="barh")
plt.title("Propaganda Technique Distribution")
plt.xlabel("Count")
plt.grid(axis="x")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "propaganda_technique_distribution.png", dpi=300)
plt.show()

# ===============================================================
# Sentence-level dataset
# ===============================================================
sentence_df = loader.create_sentence_level_dataset(article_ids)

print("\nSentence-level dataset shape:", sentence_df.shape)
print("Propaganda sentences:", sentence_df["has_propaganda"].sum())
print("Non-propaganda sentences:", (~sentence_df["has_propaganda"]).sum())

sentence_df.to_csv(DATA_PROCESSED / "propaganda_sentences.csv", index=False)

with open(DATA_PROCESSED / "propaganda_articles.pkl", "wb") as f:
    pickle.dump(dataset, f)

print("\n✓ Saved sentence-level and article-level datasets")