import pandas as pd
from pathlib import Path

class RealAIContentLoader:
    """
    Phase-3 loader:
    - Loads real human / AI datasets if available
    - Falls back to synthetic generator otherwise
    """

    LABEL_MAP = {
        "human": 0,
        "gpt": 1,
        "claude": 2,
        "perplexity": 3,
        "mixed": 4,
    }

    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)

    def load_all(self):
        rows = []

        for source, label in self.LABEL_MAP.items():
            path = self.base_dir / source
            if path.exists():
                rows += self._load_folder(path, source, label)

        if not rows:
            raise RuntimeError(
                "❌ No real AI content found. Phase-2 generator must be used."
            )

        df = pd.DataFrame(rows)
        return df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    def _load_folder(self, folder, source, label):
        rows = []
        for csv in folder.glob("*.csv"):
            df = pd.read_csv(csv)

            text_col = self._find_text_column(df)
            if text_col is None:
                continue

            for text in df[text_col].dropna():
                rows.append({
                    "text": str(text),
                    "label": label,
                    "source": source,
                    "length": len(str(text).split())
                })

        return rows

    def _find_text_column(self, df):
        for col in ["text", "content", "article", "body"]:
            if col in df.columns:
                return col
        return None