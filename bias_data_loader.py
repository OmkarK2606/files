# src/preprocessing/bias_data_loader.py
"""
BiasDataLoader — loads and normalises AllSides + LIAR datasets.

FIXED:
  - load_allsides_data(): robust label mapping handles all AllSides
    rating formats. Returns '3class_label' (0/1/2) AND 'bias' columns.
  - Drops rows with unmappable labels instead of crashing.
  - Raises a clear error if the resulting dataset has < 2 classes.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# AllSides label → 3-class integer
_ALLSIDES_MAP = {
    # Standard names
    "Left":        0, "Lean Left":    0,
    "Center":      1,
    "Lean Right":  2, "Right":        2,
    # Lowercase / variations
    "left":        0, "lean left":    0,
    "center":      1, "centre":       1,
    "lean right":  2, "right":        2,
    # Hard variants
    "hard left":   0, "hard right":   2,
    # AllSides-prefixed (some scrapers add this)
    "allsides left":       0,
    "allsides lean left":  0,
    "allsides center":     1,
    "allsides lean right": 2,
    "allsides right":      2,
}

_LABEL_NAMES = {0: "Left", 1: "Center", 2: "Right"}


def _map_allsides_label(raw) -> int | None:
    if pd.isna(raw):
        return None
    s = str(raw).strip().lower()
    return _ALLSIDES_MAP.get(s)


class BiasDataLoader:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    def load_allsides_data(self) -> pd.DataFrame:
        """
        Load AllSides CSV and return a DataFrame with columns:
            text, bias (raw string), 3class_label (0/1/2)

        Raises FileNotFoundError if allsides.csv is missing.
        Raises ValueError if fewer than 2 classes survive label mapping.
        """
        csv_path = self.data_dir / "allsides.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"AllSides CSV not found: {csv_path}\n"
                "Run allsides_scrape.py to generate it."
            )

        df = pd.read_csv(csv_path)

        # Find the text column (may be named 'text', 'content', 'article', etc.)
        text_col = None
        for candidate in ["text", "content", "article", "body"]:
            if candidate in df.columns:
                text_col = candidate
                break
        if text_col is None:
            raise ValueError(
                f"No text column found in allsides.csv. "
                f"Columns: {list(df.columns)}"
            )
        if text_col != "text":
            df = df.rename(columns={text_col: "text"})

        # Find the bias column
        bias_col = None
        for candidate in ["bias", "rating", "political_bias", "allsides_rating"]:
            if candidate in df.columns:
                bias_col = candidate
                break
        if bias_col is None:
            raise ValueError(
                f"No bias column found in allsides.csv. "
                f"Columns: {list(df.columns)}"
            )
        if bias_col != "bias":
            df = df.rename(columns={bias_col: "bias"})

        # Map labels
        df["3class_label"] = df["bias"].apply(_map_allsides_label)

        before = len(df)
        df = df.dropna(subset=["3class_label", "text"])
        df["3class_label"] = df["3class_label"].astype(int)
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"].str.len() > 50].reset_index(drop=True)
        dropped = before - len(df)

        print(f"✓ AllSides loaded: {len(df)} rows (dropped {dropped} unmappable)")
        print("  Label distribution:")
        for lbl, cnt in df["3class_label"].value_counts().sort_index().items():
            print(f"    {_LABEL_NAMES[lbl]}: {cnt}")

        n_classes = df["3class_label"].nunique()
        if n_classes < 2:
            raise ValueError(
                f"Only {n_classes} class(es) found after mapping.\n"
                f"Raw bias values in file: {df['bias'].value_counts().to_dict()}\n"
                "Check that allsides.csv has correct bias ratings."
            )

        return df

    def load_liar_data(self, split: str = "train") -> pd.DataFrame:
        """
        Load LIAR dataset TSV.
        Returns DataFrame with columns: text, label (0=False, 1=True), raw_label.
        """
        tsv_path = self.data_dir.parent / "liar" / f"{split}.tsv"
        if not tsv_path.exists():
            raise FileNotFoundError(f"LIAR {split}.tsv not found: {tsv_path}")

        # LIAR has 14 columns, no header
        cols = [
            "id", "label", "statement", "subject", "speaker",
            "job_title", "state_info", "party_affiliation",
            "barely_true", "false", "half_true", "mostly_true",
            "pants_on_fire", "context",
        ]
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=cols,
                         on_bad_lines="skip")

        # Map to binary
        binary_map = {
            "true":         1,
            "mostly-true":  1,
            "half-true":    1,
            "barely-true":  0,
            "false":        0,
            "pants-fire":   0,
            "pants on fire":0,
        }
        df["raw_label"] = df["label"]
        df["label"]     = df["label"].str.lower().map(binary_map)
        df = df.dropna(subset=["label", "statement"])
        df["label"] = df["label"].astype(int)
        df = df.rename(columns={"statement": "text"})
        df["text"] = df["text"].astype(str).str.strip()

        print(f"✓ LIAR {split}: {len(df)} rows")
        print(f"  Label: {df['label'].value_counts().to_dict()}")
        return df[["text", "label", "raw_label"]]