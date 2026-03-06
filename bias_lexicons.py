# src/feature_engineering/bias_lexicons.py
"""
Political Bias Lexicons & Feature Extractor
=============================================
CHANGES v2:
  1. extract() now produces a 12-dim vector (was 9) with 3 new features
     derived from the newsmediabias-full.csv dataset fields:
       [9]  toxic_signal        — proportion of toxic-flagged patterns
       [10] identity_mention    — identity-group mention density
       [11] biased_word_density — lexical bias word density (from known lists)

  2. _FEATURE_DIM updated to 12.

  3. BiasLexiconExtractor alias retained (backwards compat).
"""

import numpy as np
import re


class BiasLexicons:
    """
    Lexicon-based political bias indicators.
    Expanded with toxic/identity signals from newsmediabias dataset.
    """

    def __init__(self):
        self.left = {
            "inequality", "living wage", "climate crisis", "systemic racism",
            "universal healthcare", "corporate greed", "wealth tax",
            "social justice", "workers rights", "environmental justice",
        }
        self.right = {
            "free market", "capitalism", "tax cuts", "limited government",
            "border security", "traditional values", "national sovereignty",
            "law and order", "constitutional rights", "free enterprise",
        }
        self.center = {
            "bipartisan", "compromise", "moderate", "consensus",
            "balanced approach", "middle ground", "pragmatic",
        }
        self.left_frames = {
            "experts warn", "advocates say", "studies show",
            "activists argue", "community leaders",
        }
        self.right_frames = {
            "critics argue", "raises concerns", "so-called",
            "mainstream media", "elite agenda",
        }
        self.emotional_intensifiers = {
            "very", "extremely", "radical", "dangerous", "catastrophic",
            "destroy", "threaten", "crisis",
        }
        # Toxic/manipulative patterns derived from newsmediabias toxic=1 samples
        self.toxic_patterns = {
            "impending doom", "disgusting", "vile", "pathetic", "idiots",
            "morons", "evil", "destroy", "filth", "garbage", "trash",
            "stupid", "insane", "lunatic", "radical left", "radical right",
            "libtard", "snowflake", "fascist", "nazi", "commie",
        }
        # Identity group mentions (identity_mention=YES in dataset)
        self.identity_groups = {
            "women", "men", "black", "white", "hispanic", "latino", "asian",
            "muslim", "christian", "jewish", "gay", "lesbian", "transgender",
            "lgbtq", "immigrant", "refugee", "elderly", "disabled",
        }
        # Known biased/loaded words (from biased_words column patterns)
        self.loaded_words = {
            "regime", "radical", "extreme", "militant", "puppet",
            "shill", "propaganda", "narrative", "agenda", "brainwash",
            "indoctrinate", "elite", "globalist", "deep state", "cabal",
            "invasion", "replacement", "grooming", "woke", "based",
        }

    def _count_matches(self, text, lexicon):
        return sum(1 for term in lexicon if term in text)

    def score_text_lexicon(self, text):
        text = text.lower()
        left   = self._count_matches(text, self.left)
        right  = self._count_matches(text, self.right)
        center = self._count_matches(text, self.center)
        total  = left + right
        bias_score = 0.0 if total == 0 else (right - left) / total
        return {
            "bias_score":   bias_score,
            "total_left":   left,
            "total_right":  right,
            "total_center": center,
        }


class BiasFeatureExtractor:
    """
    Converts lexicon + stylistic signals into a 12-dim feature vector.

    Feature vector layout:
      [0]  left_term_ratio
      [1]  right_term_ratio
      [2]  center_term_ratio
      [3]  left_frame_ratio
      [4]  right_frame_ratio
      [5]  intensifier_ratio
      [6]  exclamation_ratio
      [7]  question_ratio
      [8]  quote_ratio
      [9]  toxic_pattern_ratio       ← NEW (from newsmediabias toxic=1)
      [10] identity_mention_ratio    ← NEW (from newsmediabias identity_mention)
      [11] loaded_word_ratio         ← NEW (from newsmediabias biased_words)
    """

    _FEATURE_DIM = 12

    def __init__(self):
        self.lexicons = BiasLexicons()

    def extract(self, text: str) -> np.ndarray:
        text_lower = text.lower()
        words      = re.findall(r"\b\w+\b", text_lower)
        word_count = max(len(words), 1)

        left         = self.lexicons._count_matches(text_lower, self.lexicons.left)
        right        = self.lexicons._count_matches(text_lower, self.lexicons.right)
        center       = self.lexicons._count_matches(text_lower, self.lexicons.center)
        left_frames  = self.lexicons._count_matches(text_lower, self.lexicons.left_frames)
        right_frames = self.lexicons._count_matches(text_lower, self.lexicons.right_frames)
        intensifiers = self.lexicons._count_matches(
            text_lower, self.lexicons.emotional_intensifiers
        )
        toxic        = self.lexicons._count_matches(text_lower, self.lexicons.toxic_patterns)
        identity     = self.lexicons._count_matches(text_lower, self.lexicons.identity_groups)
        loaded       = self.lexicons._count_matches(text_lower, self.lexicons.loaded_words)

        exclamations = text_lower.count("!")
        questions    = text_lower.count("?")
        quotes       = text_lower.count('"')

        return np.array([
            left         / word_count,
            right        / word_count,
            center       / word_count,
            left_frames  / word_count,
            right_frames / word_count,
            intensifiers / word_count,
            exclamations / word_count,
            questions    / word_count,
            quotes       / word_count,
            toxic        / word_count,   # [9]
            identity     / word_count,   # [10]
            loaded       / word_count,   # [11]
        ], dtype=np.float32)

    def extract_all_features(self, text: str) -> np.ndarray:
        """Alias for extract(). Kept for backwards compatibility."""
        return self.extract(text)

    def feature_dim(self) -> int:
        return self._FEATURE_DIM

    def feature_names(self) -> list:
        return [
            "left_term_ratio",
            "right_term_ratio",
            "center_term_ratio",
            "left_frame_ratio",
            "right_frame_ratio",
            "intensifier_ratio",
            "exclamation_ratio",
            "question_ratio",
            "quote_ratio",
            "toxic_pattern_ratio",
            "identity_mention_ratio",
            "loaded_word_ratio",
        ]


# Class alias — both names refer to the same class
BiasLexiconExtractor = BiasFeatureExtractor