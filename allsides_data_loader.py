# src/preprocessing/allsides_data_loader.py
"""
AllSides + LIAR Data Loader for Bias Classification
=====================================================
FIXES:
  1. Properly reads allsides.json — tries multiple key patterns
     (text, content, body, snippet, article_text)
  2. Falls back to allsides.csv with flexible column detection
  3. Merges LIAR dataset with improved label mapping
  4. Adds data augmentation via ISOT if available
  5. Returns clean DataFrame with 'text' and 'bias_label' columns
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Label normalization
# ─────────────────────────────────────────────────────────────────────────────

# AllSides raw label → 3-class
ALLSIDES_LABEL_MAP = {
    "left":          "Left",
    "lean left":     "Left",
    "left-center":   "Left",
    "center":        "Center",
    "center-right":  "Right",
    "lean right":    "Right",
    "right":         "Right",
    "allsides":      "Center",
}

# LIAR speaker affiliation → 3-class bias
# Key insight: LIAR labels are TRUTHFULNESS not bias.
# We use SPEAKER'S party affiliation as bias proxy.
LIAR_PARTY_MAP = {
    "democrat":           "Left",
    "democratic":         "Left",
    "liberal":            "Left",
    "progressive":        "Left",
    "republican":         "Right",
    "gop":                "Right",
    "conservative":       "Right",
    "libertarian":        "Right",
    "none":               "Center",
    "independent":        "Center",
    "nonpartisan":        "Center",
    "organization":       "Center",
    "journalist":         "Center",
    "newsmaker":          "Center",
}

# LIAR truthfulness → bias weight (used as secondary signal)
LIAR_TRUTH_TO_BIAS = {
    "true":           "Center",
    "mostly-true":    "Center",
    "half-true":      "Center",
    "barely-true":    None,   # skip — ambiguous
    "false":          None,   # skip — can be any bias
    "pants-fire":     None,   # skip — extreme but not bias-specific
}


class AllSidesDataLoader:
    """
    Loads bias-labeled text from AllSides + LIAR datasets.
    
    Usage:
        loader = AllSidesDataLoader(PROJECT_ROOT / "data/raw")
        df = loader.load(min_per_class=800)
        # df columns: text, bias_label (Left/Center/Right)
    """

    def __init__(self, raw_data_dir: Path):
        self.raw_dir = Path(raw_data_dir)

    def load(self, min_per_class: int = 600) -> pd.DataFrame:
        """
        Load and combine all available bias data sources.
        Returns balanced DataFrame with columns: text, bias_label
        """
        frames = []

        # Source 1: AllSides JSON
        df_as = self._load_allsides_json()
        if df_as is not None and len(df_as) > 0:
            frames.append(df_as)
            print(f"  ✓ AllSides JSON: {len(df_as)} samples")
        else:
            print("  ⚠ AllSides JSON: no usable samples")

        # Source 2: AllSides CSV
        df_csv = self._load_allsides_csv()
        if df_csv is not None and len(df_csv) > 0:
            frames.append(df_csv)
            print(f"  ✓ AllSides CSV:  {len(df_csv)} samples")
        else:
            print("  ⚠ AllSides CSV: no usable samples")

        # Source 3: LIAR (party-affiliation based)
        df_liar = self._load_liar()
        if df_liar is not None and len(df_liar) > 0:
            frames.append(df_liar)
            print(f"  ✓ LIAR:          {len(df_liar)} samples")
        else:
            print("  ⚠ LIAR: no usable samples")

        # Source 4: ISOT (True=Center, Fake=split Left/Right)
        df_isot = self._load_isot()
        if df_isot is not None and len(df_isot) > 0:
            frames.append(df_isot)
            print(f"  ✓ ISOT:          {len(df_isot)} samples")

        if not frames:
            raise ValueError("No bias data sources could be loaded!")

        df = pd.concat(frames, ignore_index=True)
        df = df[["text", "bias_label"]].copy()
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"].str.len() > 50]
        df = df[df["bias_label"].isin(["Left", "Center", "Right"])]
        df = df.drop_duplicates(subset=["text"])

        print(f"\n  Raw combined: {len(df)} samples")
        print(f"  Distribution: {df['bias_label'].value_counts().to_dict()}")

        # Balance classes
        df = self._balance(df, min_per_class)
        print(f"  After balance: {len(df)} samples "
              f"({len(df)//3} per class)")

        return df.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── AllSides JSON ─────────────────────────────────────────────────────

    def _load_allsides_json(self) -> pd.DataFrame | None:
        json_path = self.raw_dir / "allsides" / "allsides.json"
        if not json_path.exists():
            return None
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"    JSON parse error: {e}")
            return None

        # Handle both list and dict formats
        if isinstance(data, dict):
            records = list(data.values()) if data else []
        elif isinstance(data, list):
            records = data
        else:
            return None

        rows = []
        TEXT_KEYS  = ["text", "content", "body", "article_text",
                      "snippet", "description", "title", "headline",
                      "article", "summary"]
        BIAS_KEYS  = ["bias", "bias_rating", "political_bias",
                      "lean", "rating", "label", "category"]

        for rec in records:
            if not isinstance(rec, dict):
                continue

            # Extract text
            text = None
            for k in TEXT_KEYS:
                v = rec.get(k, "")
                if isinstance(v, str) and len(v.strip()) > 40:
                    text = v.strip()
                    break
            if text is None:
                continue

            # Extract bias label
            bias_raw = None
            for k in BIAS_KEYS:
                v = rec.get(k, "")
                if v:
                    bias_raw = str(v).lower().strip()
                    break
            if bias_raw is None:
                continue

            bias_label = ALLSIDES_LABEL_MAP.get(bias_raw)
            if bias_label is None:
                # Try partial match
                for pattern, label in ALLSIDES_LABEL_MAP.items():
                    if pattern in bias_raw:
                        bias_label = label
                        break
            if bias_label is None:
                continue

            rows.append({"text": text, "bias_label": bias_label})

        return pd.DataFrame(rows) if rows else None

    # ── AllSides CSV ──────────────────────────────────────────────────────

    def _load_allsides_csv(self) -> pd.DataFrame | None:
        csv_path = self.raw_dir / "allsides" / "allsides.csv"
        if not csv_path.exists():
            return None
        try:
            df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
        except Exception as e:
            print(f"    CSV read error: {e}")
            return None

        # Find text column
        text_col = None
        for c in ["text", "content", "body", "article", "snippet",
                  "description", "title", "headline"]:
            if c in df.columns and df[c].dtype == object:
                valid = df[c].dropna()
                if (valid.str.len() > 40).mean() > 0.3:
                    text_col = c
                    break

        # Find bias column
        bias_col = None
        for c in ["bias", "bias_rating", "political_bias", "lean",
                  "rating", "label", "category", "side"]:
            if c in df.columns:
                bias_col = c
                break

        if text_col is None or bias_col is None:
            print(f"    CSV columns found: {list(df.columns)}")
            return None

        df = df[[text_col, bias_col]].dropna()
        df.columns = ["text", "bias_raw"]
        df["bias_raw"] = df["bias_raw"].astype(str).str.lower().str.strip()
        df["bias_label"] = df["bias_raw"].map(ALLSIDES_LABEL_MAP)

        # Partial match for unmapped
        mask = df["bias_label"].isna()
        for pattern, label in ALLSIDES_LABEL_MAP.items():
            df.loc[mask & df["bias_raw"].str.contains(pattern, na=False),
                   "bias_label"] = label

        df = df.dropna(subset=["bias_label"])
        df["text"] = df["text"].astype(str).str.strip()
        return df[["text", "bias_label"]] if len(df) > 0 else None

    # ── LIAR ──────────────────────────────────────────────────────────────

    def _load_liar(self) -> pd.DataFrame | None:
        """
        LIAR TSV columns:
          0:id, 1:label, 2:statement, 3:subject, 4:speaker,
          5:speaker_job, 6:state, 7:party, 8:barely_true_cnt,
          9:false_cnt, 10:half_true_cnt, 11:mostly_true_cnt,
          12:pants_on_fire_cnt, 13:context
        We use statement (col 2) + party (col 7) for bias proxy.
        """
        liar_dir = self.raw_dir / "liar"
        frames   = []

        for split in ["train.tsv", "valid.tsv", "test.tsv"]:
            path = liar_dir / split
            if not path.exists():
                continue
            try:
                df = pd.read_csv(path, sep="\t", header=None,
                                 quoting=3, on_bad_lines="skip")
            except Exception as e:
                print(f"    LIAR {split} error: {e}")
                continue

            if df.shape[1] < 8:
                continue

            df.columns = (
                ["id", "truth_label", "statement", "subject",
                 "speaker", "speaker_job", "state", "party"]
                + list(range(df.shape[1] - 8))
            )

            # Use party affiliation as bias proxy
            df["party_clean"] = (
                df["party"].fillna("none")
                  .astype(str).str.lower().str.strip()
            )
            df["bias_label"] = df["party_clean"].apply(
                self._map_party_to_bias
            )

            # Keep only unambiguous mappings + long enough statements
            df = df.dropna(subset=["bias_label"])
            df["text"] = df["statement"].astype(str).str.strip()
            df = df[df["text"].str.len() > 30]

            frames.append(df[["text", "bias_label"]])

        if not frames:
            return None

        combined = pd.concat(frames, ignore_index=True)
        return combined if len(combined) > 0 else None

    def _map_party_to_bias(self, party: str) -> str | None:
        """Map party string → Left/Center/Right or None."""
        party = party.lower().strip()
        for key, label in LIAR_PARTY_MAP.items():
            if key in party:
                return label
        return None

    # ── ISOT ──────────────────────────────────────────────────────────────

    def _load_isot(self) -> pd.DataFrame | None:
        """
        True.csv → Center (fact-based reporting)
        Fake.csv → split: politically charged → Left/Right heuristic
        """
        isot_dir = self.raw_dir / "ISOT"
        rows = []

        # True.csv → Center
        true_path = isot_dir / "True.csv"
        if true_path.exists():
            df_true = pd.read_csv(true_path, on_bad_lines="skip")
            if "text" in df_true.columns:
                sample = df_true[df_true["text"].str.len() > 100].sample(
                    min(800, len(df_true)), random_state=42
                )
                for _, row in sample.iterrows():
                    rows.append({"text": str(row["text"])[:800],
                                 "bias_label": "Center"})

        # Fake.csv → Left/Right based on keyword heuristic
        fake_path = isot_dir / "Fake.csv"
        if fake_path.exists():
            df_fake = pd.read_csv(fake_path, on_bad_lines="skip")
            if "text" in df_fake.columns:
                df_fake = df_fake[df_fake["text"].str.len() > 100]
                for _, row in df_fake.sample(
                    min(600, len(df_fake)), random_state=42
                ).iterrows():
                    text = str(row["text"])[:800]
                    label = self._heuristic_fake_bias(text)
                    rows.append({"text": text, "bias_label": label})

        return pd.DataFrame(rows) if rows else None

    def _heuristic_fake_bias(self, text: str) -> str:
        """Simple keyword heuristic to split fake news into L/R."""
        text_low = text.lower()
        left_kws  = ["trump", "republican", "gop", "conservative",
                     "fox news", "breitbart", "right-wing", "maga"]
        right_kws = ["clinton", "democrat", "liberal", "obama",
                     "mainstream media", "deep state", "left-wing", "socialist"]
        l_count = sum(k in text_low for k in left_kws)
        r_count = sum(k in text_low for k in right_kws)
        if l_count > r_count:
            return "Right"   # attacks left → right-leaning fake news
        elif r_count > l_count:
            return "Left"    # attacks right → left-leaning fake news
        return "Center"

    # ── Balancing ─────────────────────────────────────────────────────────

    @staticmethod
    def _balance(df: pd.DataFrame, min_per_class: int) -> pd.DataFrame:
        counts      = df["bias_label"].value_counts()
        target      = max(min_per_class, int(counts.min()))
        target      = min(target, int(counts.min()))  # can't exceed smallest class
        frames      = []
        for label in ["Left", "Center", "Right"]:
            subset = df[df["bias_label"] == label]
            if len(subset) >= target:
                frames.append(subset.sample(target, random_state=42))
            else:
                # Oversample if needed
                frames.append(subset.sample(target, replace=True, random_state=42))
        return pd.concat(frames, ignore_index=True)