# src/feature_engineering/combined_features.py
"""
CombinedFeatureExtractor — 32-dim feature vector.

Layout:
  [0  - 14]  StylometricFeaturesV2   (15 features)
  [15 - 28]  NewsSpecificFeatures    (14 features)
  [29 - 31]  PerplexityFeatures      (3  features)
  ─────────────────────────────────────────────────
  Total: 32 features
"""

import numpy as np
import torch

from src.feature_engineering.stylometric_features  import StylometricFeaturesV2
from src.feature_engineering.news_specific_features import NewsSpecificFeatures
from src.feature_engineering.perplexity_features    import PerplexityFeatures


class CombinedFeatureExtractor:
    """
    Combines all three feature extractors into a single 32-dim vector.
    Instantiate once and share across training + inference.

    Usage:
        extractor = CombinedFeatureExtractor()
        vec = extractor.extract("Some news article text...")
        # vec.shape == (32,)
    """

    def __init__(self, device: str = None):
        self.stylo = StylometricFeaturesV2()
        self.news  = NewsSpecificFeatures()
        self.ppl   = PerplexityFeatures(device=device)
        self._dim  = (
            self.stylo.feature_dim() +
            self.news.feature_dim()  +
            self.ppl.feature_dim()
        )
        assert self._dim == 32, (
            f"Expected 32-dim vector, got {self._dim}"
        )

    def extract(self, text: str) -> np.ndarray:
        """
        Extract 32-dim feature vector for a single text.
        Always returns float32 array of length 32.
        """
        s = self.stylo.extract(text)   # (15,)
        n = self.news.extract(text)    # (14,)
        p = self.ppl.extract(text)     # (3,)
        return np.concatenate([s, n, p]).astype(np.float32)

    def feature_dim(self) -> int:
        return self._dim

    def feature_names(self) -> list:
        return (
            self.stylo.feature_names() +
            self.news.feature_names()  +
            self.ppl.feature_names()
        )

    # ── Index helpers ──────────────────────────────────────
    @property
    def stylo_slice(self):
        return slice(0, 15)

    @property
    def news_slice(self):
        return slice(15, 29)

    @property
    def ppl_slice(self):
        return slice(29, 32)