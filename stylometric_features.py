# src/feature_engineering/stylometric_features.py
"""
StylometricFeaturesV2 — 15 stylometric features.
Indices 0-14 of the 32-dim combined feature vector.

Changes from v1 (9 features):
  Added features 9-14:
    9:  burstiness_score
    10: hedging_ratio
    11: transition_density
    12: passive_voice_ratio
    13: conclusion_marker_ratio
    14: filler_phrase_ratio
"""

import re
import math
import numpy as np
from collections import Counter


class StylometricFeaturesV2:
    """
    15 stylometric features for AI content detection.

    Properties:
    - Model-agnostic
    - Resistant to paraphrasing
    - Stable across domains
    - Complements transformer embeddings
    """

    STOPWORDS = {
        "the", "is", "in", "at", "of", "and", "to", "a", "an",
        "on", "for", "with", "as", "by", "that", "this", "it", "from",
    }
    FUNCTION_WORDS = {
        "however", "therefore", "moreover", "thus", "hence",
        "although", "because", "while", "whereas", "despite",
    }
    HEDGE_PHRASES = [
        "it is important to note",
        "it should be noted",
        "it is worth noting",
        "notably",
        "it is crucial",
        "one must consider",
        "it is essential",
    ]
    TRANSITION_WORDS = [
        "furthermore", "moreover", "however", "therefore",
        "consequently", "nevertheless", "additionally",
        "subsequently", "in contrast", "on the other hand",
    ]
    CONCLUSION_MARKERS = [
        "in conclusion", "in summary", "to summarize",
        "overall", "in closing", "to conclude",
        "ultimately", "in essence",
    ]
    FILLER_PHRASES = [
        "it is important to",
        "it is worth",
        "one could argue",
        "it can be said",
        "needless to say",
        "as previously mentioned",
        "as mentioned earlier",
    ]

    # ── Public API ─────────────────────────────────────────
    def extract(self, text: str) -> np.ndarray:
        text = text.strip()
        if not text:
            return np.zeros(self.feature_dim(), dtype=np.float32)

        words     = self._tokenize_words(text)
        sentences = self._tokenize_sentences(text)
        text_low  = text.lower()
        n_words   = len(words) or 1
        n_sents   = len(sentences) or 1

        # ── Original 9 features (unchanged) ───────────────
        sent_lens = [len(s.split()) for s in sentences]

        f0  = float(np.std(sent_lens))  if len(sent_lens) > 1 else 0.0
        f1  = float(np.mean(sent_lens)) if sent_lens else 0.0
        f2  = len(set(words)) / n_words

        counts = Counter(words)
        total  = n_words
        f3 = -sum(
            (c / total) * math.log2(c / total)
            for c in counts.values()
        )

        f4  = float(np.mean([len(w) for w in words]))
        f5  = len(re.findall(r"[,.!?;:]", text)) / n_words
        f6  = sum(w in self.STOPWORDS for w in words) / n_words
        f7  = sum(w in self.FUNCTION_WORDS for w in words) / n_words

        tokens = re.findall(r"\b\w+\b", text)
        f8  = sum(t.isupper() for t in tokens) / (len(tokens) or 1)

        # ── New 6 features ─────────────────────────────────

        # f9 — Burstiness: (std - mean) / (std + mean)
        # Human text: high burstiness (varied sentence lengths)
        # AI text: low burstiness (uniform sentence lengths)
        mu    = float(np.mean(sent_lens)) if sent_lens else 0.0
        sigma = float(np.std(sent_lens))  if sent_lens else 0.0
        f9    = (sigma - mu) / (sigma + mu + 1e-6)

        # f10 — Hedging ratio
        f10 = sum(
            text_low.count(p) for p in self.HEDGE_PHRASES
        ) / n_sents

        # f11 — Transition word density
        f11 = sum(
            text_low.count(w) for w in self.TRANSITION_WORDS
        ) / n_sents

        # f12 — Passive voice ratio
        # Heuristic: "was/were/been/is/are/be + \w+ed"
        passive = len(re.findall(
            r"\b(was|were|been|is|are|be)\b\s+\w+ed\b",
            text_low,
        ))
        f12 = passive / n_sents

        # f13 — Conclusion marker ratio
        f13 = sum(
            text_low.count(p) for p in self.CONCLUSION_MARKERS
        ) / n_sents

        # f14 — Filler phrase ratio
        f14 = sum(
            text_low.count(p) for p in self.FILLER_PHRASES
        ) / n_sents

        return np.array(
            [f0, f1, f2, f3, f4, f5, f6, f7, f8,
             f9, f10, f11, f12, f13, f14],
            dtype=np.float32,
        )

    def feature_dim(self) -> int:
        """MUST match CombinedFeatureExtractor stylo slice (0-14)."""
        return 15

    def feature_names(self) -> list:
        return [
            "sent_len_std",
            "sent_len_mean",
            "type_token_ratio",
            "word_entropy",
            "avg_word_len",
            "punct_ratio",
            "stopword_ratio",
            "func_word_ratio",
            "caps_ratio",
            "burstiness",
            "hedge_ratio",
            "transition_density",
            "passive_ratio",
            "conclusion_ratio",
            "filler_ratio",
        ]

    # ── Tokenisation ───────────────────────────────────────
    def _tokenize_words(self, text: str) -> list:
        return re.findall(r"\b\w+\b", text.lower())

    def _tokenize_sentences(self, text: str) -> list:
        return [
            s for s in re.split(r"[.!?]+", text)
            if s.strip()
        ]


# Backwards-compatible alias
StylometricFeatureExtractor = StylometricFeaturesV2