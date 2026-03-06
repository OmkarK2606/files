# notebooks/_bias_data_utils.py
"""
Shared bias data loading utilities used by both:
  - 10_bias_classifier_training.py
  - 14_bias_detector_retrain.py

Import with:
    from notebooks._bias_data_utils import load_liar_with_bias, load_isot_with_bias

Or if running from project root:
    sys.path.insert(0, str(PROJECT_ROOT))
    from notebooks._bias_data_utils import ...
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ────────────────────────��────────────────────────────────────
# LIAR dataset column names
# ─────────────────────────────────────────────────────────────
LIAR_COLUMNS = [
    "id", "label", "statement", "subject", "speaker",
    "speaker_job", "state_info", "party_affiliation",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts", "context",
]

# LIAR veracity → bias label
# True/mostly-true/half-true → Center (neutral framing)
# For partisan claims use party affiliation
LIAR_VERACITY_TO_BIAS = {
    "half-true":   1,   # Center
    "mostly-true": 1,   # Center
    "true":        1,   # Center
    # pants-fire, false, barely-true → use party affiliation
}

LIAR_PARTY_TO_BIAS = {
    "democrat":     0,   # Left
    "liberal":      0,
    "progressive":  0,
    "republican":   2,   # Right
    "conservative": 2,
    "tea party":    2,
    "libertarian":  1,   # Center
    "independent":  1,
    "none":         1,
}

# Outlet → bias label (for ISOT strategy)
OUTLET_LABEL_MAP = {
    "huffpost": 0, "msnbc": 0, "guardian": 0, "salon": 0,
    "motherjones": 0, "vox": 0, "slate": 0, "thenation": 0,
    "nytimes": 0, "washingtonpost": 0, "npr": 0,
    "theintercept": 0, "newrepublic": 0,
    "reuters": 1, "apnews": 1, "bbc": 1, "pbs": 1,
    "thehill": 1, "axios": 1, "bloomberg": 1, "usatoday": 1,
    "economist": 1, "ft": 1, "csmonitor": 1, "cbsnews": 1,
    "foxnews": 2, "wsj": 2, "nationalreview": 2, "nypost": 2,
    "breitbart": 2, "dailywire": 2, "oann": 2, "newsmax": 2,
    "washingtonexaminer": 2, "townhall": 2, "theblaze": 2,
    "redstate": 2, "dailycaller": 2,
}


def load_liar_with_bias(liar_dir: Path) -> pd.DataFrame:
    """
    Load LIAR train/test/valid TSV files and map to bias labels.
    Returns DataFrame with columns: text, bias_label
    """
    liar_dir = Path(liar_dir)
    dfs = []
    for split in ["train.tsv", "test.tsv", "valid.tsv"]:
        fpath = liar_dir / split
        if not fpath.exists():
            print(f"  ⚠ {split} not found at {fpath}, skipping")
            continue
        try:
            df = pd.read_csv(
                fpath, sep="\t", header=None,
                names=LIAR_COLUMNS, engine="python",
                on_bad_lines="skip",
            )
            dfs.append(df)
            print(f"  ✓ Loaded {split}: {len(df)} rows")
        except Exception as e:
            print(f"  ⚠ Failed to load {split}: {e}")

    if not dfs:
        return pd.DataFrame(columns=["text", "bias_label"])

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["statement"])
    df["text"] = df["statement"].astype(str)

    bias_labels = []
    for _, row in df.iterrows():
        veracity = str(row.get("label", "")).lower().strip()
        party    = str(row.get("party_affiliation", "")).lower().strip()

        direct_map = LIAR_VERACITY_TO_BIAS.get(veracity)
        if direct_map is not None:
            bias_labels.append(direct_map)
            continue

        found = False
        for keyword, label in LIAR_PARTY_TO_BIAS.items():
            if keyword in party:
                bias_labels.append(label)
                found = True
                break
        if not found:
            bias_labels.append(1)   # default center

    df["bias_label"] = bias_labels
    df = df[df["text"].str.len() > 30]

    counts = pd.Series(bias_labels).value_counts().sort_index().to_dict()
    print(f"  LIAR total: {len(df)} | dist: {counts}")
    return df[["text", "bias_label"]].reset_index(drop=True)


def load_isot_with_bias(data_dir: Path) -> pd.DataFrame:
    """
    Load ISOT True.csv (Reuters=Center) and Fake.csv with outlet-inferred bias.
    Returns DataFrame with columns: text, bias_label
    """
    data_dir  = Path(data_dir)
    true_path = data_dir / "raw/ISOT/True.csv"
    fake_path = data_dir / "raw/ISOT/Fake.csv"

    dfs = []
    if true_path.exists():
        df_true = pd.read_csv(true_path)
        df_true["source_label"] = "true"
        dfs.append(df_true)
        print(f"  ✓ ISOT True.csv: {len(df_true)} rows")
    else:
        print(f"  ⚠ ISOT True.csv not found at {true_path}")

    if fake_path.exists():
        df_fake = pd.read_csv(fake_path)
        df_fake["source_label"] = "fake"
        dfs.append(df_fake)
        print(f"  ✓ ISOT Fake.csv: {len(df_fake)} rows")
    else:
        print(f"  ⚠ ISOT Fake.csv not found at {fake_path}")

    if not dfs:
        return pd.DataFrame(columns=["text", "bias_label"])

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str)

    bias_labels = []
    for _, row in df.iterrows():
        title   = str(row.get("title", "")).lower()
        subject = str(row.get("subject", "")).lower()
        src     = str(row.get("source_label", ""))

        # ISOT True.csv is predominantly Reuters → Center
        if src == "true":
            bias_labels.append(1)
            continue

        # For fake.csv, try to infer from title/subject keywords
        inferred = -1
        combined = title + " " + subject
        for keyword, label in OUTLET_LABEL_MAP.items():
            if keyword in combined:
                inferred = label
                break

        bias_labels.append(inferred if inferred >= 0 else 1)

    df["bias_label"] = bias_labels
    df = df[df["text"].str.len() > 100]

    # Sample for balance — ISOT True is big, don't let it dominate
    n_center = min(500, int((np.array(df["bias_label"].values) == 1).sum()))
    n_left   = min(300, int((np.array(df["bias_label"].values) == 0).sum()))
    n_right  = min(300, int((np.array(df["bias_label"].values) == 2).sum()))

    parts = []
    for label, n in [(1, n_center), (0, n_left), (2, n_right)]:
        subset = df[df["bias_label"] == label]
        if len(subset) > 0:
            parts.append(subset.sample(min(n, len(subset)), random_state=42))

    sampled = pd.concat(parts).reset_index(drop=True) if parts else df

    counts = sampled["bias_label"].value_counts().sort_index().to_dict()
    print(f"  ISOT total: {len(sampled)} (sampled for balance) | dist: {counts}")
    return sampled[["text", "bias_label"]]