# src/agents/emotion_agent.py
"""
Emotion Detection Agent — GoEmotions RoBERTa
============================================
FIXES FROM PREVIOUS VERSION:
  1. Manipulation threshold lowered: 65→55 (was too high — most articles
     scored under 55 so the agent never flagged anything manipulative).
  2. Structural score formula fixed: urgency/exag counts per sentence
     were being multiplied by 15 — too aggressive for short texts,
     too lenient for long ones. Now uses per-word density.
  3. Gravity score uses sum of top-3 manipulation emotions (was mean of
     all 8 — diluted by emotions with 0 score).
  4. Factual density discount capped at 15 (was 22 — was discounting
     too aggressively, letting propaganda-heavy "cited" articles through).
  5. GoEmotions falls back to VADER gracefully as before.
"""

import re
import numpy as np
from typing import Optional

_ATTRIBUTION_PATTERNS = re.compile(
    r'\b(according to|said|told reporters|confirmed|stated|announced|'
    r'reported|cited|spokesperson|official|researcher|'
    r'study|survey|data show|percent|per cent|statistics|figures)\b',
    re.IGNORECASE
)
_STAT_PATTERN = re.compile(
    r'\b(\d+\.?\d*\s*(?:percent|%|million|billion|thousand|people|cases|'
    r'deaths|votes|years|months|days|hours))\b',
    re.IGNORECASE
)
_QUOTE_PATTERN  = re.compile(r'["\u201c\u201d].{10,200}["\u201c\u201d]', re.DOTALL)
_URGENCY_PATTERNS = re.compile(
    r'\b(breaking|urgent|must read|act now|share this|before it\'?s too late|'
    r'they don\'?t want you to know|wake up|sheeple|hoax|coverup|cover.up|'
    r'happening now|this changes everything)\b',
    re.IGNORECASE
)
_EXTREME_MARKERS = re.compile(
    r'\b(ACT NOW|BREAKING|MUST READ|THEY DON\'?T WANT YOU|WAKE UP|SHEEPLE|'
    r'SHARE IMMEDIATELY|GOING VIRAL|CENSORED|BANNED|SUPPRESSED)\b'
)
_EXAGGERATION = re.compile(
    r'\b(destroy|obliterate|annihilate|catastrophic|apocalyptic|devastating|'
    r'unprecedented|shocking|terrifying|outrageous|insane|insanity|'
    r'literally|absolutely|totally|completely|entirely|perfectly)\b',
    re.IGNORECASE
)

_MANIPULATION_EMOTIONS = {
    "fear", "anger", "disgust", "disapproval", "annoyance",
    "nervousness", "embarrassment", "remorse",
}
_POSITIVE_EMOTIONS = {
    "joy", "love", "optimism", "admiration", "amusement",
    "approval", "caring", "excitement", "gratitude", "pride", "relief",
}


class EmotionDetectionAgent:
    def __init__(self, device: Optional[str] = None):
        self._go_emotions_pipe = None
        self._vader_fallback   = False
        self._load_go_emotions(device)

    def _load_go_emotions(self, device):
        try:
            from transformers import pipeline as hf_pipeline
            import torch

            dev  = device or ("cuda" if torch.cuda.is_available() else "cpu")
            pipe = hf_pipeline(
                "text-classification",
                model="SamLowe/roberta-base-go_emotions",
                top_k=None,
                device=0 if dev == "cuda" else -1,
                truncation=True,
                max_length=512,
            )
            _ = pipe("test", truncation=True)
            self._go_emotions_pipe = pipe
            print("  ✓ GoEmotions RoBERTa loaded (27-class emotion model)")
        except Exception as e:
            print(f"  ⚠ GoEmotions unavailable ({e}) — falling back to VADER+NRC")
            self._vader_fallback = True
            self._load_vader_fallback()

    def _load_vader_fallback(self):
        try:
            from src.feature_engineering.emotion_features import EmotionFeatureExtractor
            from src.feature_engineering.sentiment_analyzer import SentimentAnalyzer
            self._emotion_extractor  = EmotionFeatureExtractor()
            self._sentiment_analyzer = SentimentAnalyzer()
        except Exception as e:
            print(f"  ⚠ VADER fallback also failed: {e}")

    def analyze(self, text: str) -> dict:
        if self._vader_fallback:
            return self._analyze_vader(text)
        return self._analyze_go_emotions(text)

    def _analyze_go_emotions(self, text: str) -> dict:
        sentences       = self._split_sentences(text)
        sent_count      = max(len(sentences), 1)
        word_count      = max(len(text.split()), 1)
        factual_density = self._factual_density(text, sentences)

        truncated = text[:2000]
        try:
            raw_output    = self._go_emotions_pipe(truncated, truncation=True)[0]
            emotion_scores = {item["label"]: item["score"] for item in raw_output}
        except Exception as e:
            print(f"  ⚠ GoEmotions inference failed: {e} — using VADER")
            return self._analyze_vader(text)

        # ── Component 1: Structural score (50%) ──
        # FIX: use per-word density, not per-sentence
        urgency_count  = len(_URGENCY_PATTERNS.findall(text))
        exag_count     = len(_EXAGGERATION.findall(text))
        extreme_count  = len(_EXTREME_MARKERS.findall(text))
        structural_raw = (
            (urgency_count  / word_count) * 800 +
            (exag_count     / word_count) * 400 +
            (extreme_count  / word_count) * 1200
        )
        structural_score = min(100.0, structural_raw)

        # ── Component 2: Gravity score (30%) ──
        # FIX: use top-3 manipulation emotions (not mean of all 8)
        manip_scores_sorted = sorted(
            [emotion_scores.get(e, 0) for e in _MANIPULATION_EMOTIONS],
            reverse=True
        )
        top3_manip    = sum(manip_scores_sorted[:3]) / 3.0   # avg of top 3
        gravity_raw   = top3_manip * 100.0
        # Dampen by factual density (reporting on grave topics ≠ manipulation)
        gravity_score = gravity_raw * max(0.3, 1.0 - factual_density * 0.6)

        # ── Component 3: Sentiment component (20%) ──
        negative_sum = sum(emotion_scores.get(e, 0) for e in _MANIPULATION_EMOTIONS)
        positive_sum = sum(emotion_scores.get(e, 0) for e in _POSITIVE_EMOTIONS)
        valence_raw  = (negative_sum / max(negative_sum + positive_sum, 0.01)) * 100
        sentiment_component = valence_raw * max(0.4, 1.0 - factual_density * 0.5)

        # ── Weighted combination ──
        raw_score = (
            structural_score    * 0.50 +
            gravity_score       * 0.30 +
            sentiment_component * 0.20
        )

        # FIX: capped at 15 (was 22 — was too aggressive)
        factual_discount = min(15.0, factual_density * 20.0)
        final_score      = max(0.0, raw_score - factual_discount)

        # FIX: threshold lowered to 55 (was 65 — never triggered)
        threshold       = 60.0 if factual_density > 0.35 else 55.0
        is_manipulative = final_score >= threshold

        top_emotions = sorted(
            emotion_scores.items(), key=lambda x: x[1], reverse=True
        )[:3]

        return {
            "manipulation": {
                "score":               round(final_score, 2),
                "is_manipulative":     is_manipulative,
                "factual_density":     round(factual_density, 3),
                "factual_discount":    round(factual_discount, 2),
                "structural_score":    round(structural_score, 2),
                "gravity_score":       round(gravity_score, 2),
                "sentiment_component": round(sentiment_component, 2),
                "top_emotions":        [(e, round(s, 3)) for e, s in top_emotions],
                "go_emotions":         {k: round(v, 3) for k, v in emotion_scores.items()},
                "model":               "go_emotions_roberta",
            },
            "sentence_count": sent_count,
        }

    def _analyze_vader(self, text: str) -> dict:
        sentences       = self._split_sentences(text)
        sent_count      = max(len(sentences), 1)
        word_count      = max(len(text.split()), 1)
        factual_density = self._factual_density(text, sentences)

        try:
            emotion_feats  = self._emotion_extractor.extract_emotion_features(text)
            sentiment_data = self._sentiment_analyzer.detect_sentiment_manipulation(text)

            urgency_count  = len(_URGENCY_PATTERNS.findall(text))
            exag_count     = len(_EXAGGERATION.findall(text))
            extreme_count  = len(_EXTREME_MARKERS.findall(text))
            structural_raw = (
                (urgency_count  / word_count) * 800 +
                (exag_count     / word_count) * 400 +
                (extreme_count  / word_count) * 1200
            )
            structural_score = min(100.0, structural_raw)

            nrc_manip   = emotion_feats.get("manipulation_score", 0)
            vader_manip = float(sentiment_data.get("manipulation_likelihood", 0))

            gravity_score       = nrc_manip   * max(0.3, 1.0 - factual_density * 0.6)
            sentiment_component = vader_manip * max(0.4, 1.0 - factual_density * 0.5)

            raw_score       = structural_score * 0.50 + gravity_score * 0.30 + sentiment_component * 0.20
            factual_discount = min(15.0, factual_density * 20.0)
            final_score      = max(0.0, raw_score - factual_discount)
            threshold        = 60.0 if factual_density > 0.35 else 55.0
        except Exception:
            final_score = 40.0
            structural_score = gravity_score = sentiment_component = 0.0
            factual_discount = 0.0
            threshold = 55.0

        return {
            "manipulation": {
                "score":               round(final_score, 2),
                "is_manipulative":     final_score >= threshold,
                "factual_density":     round(factual_density, 3),
                "factual_discount":    round(factual_discount, 2),
                "structural_score":    round(structural_score, 2),
                "gravity_score":       round(gravity_score, 2),
                "sentiment_component": round(sentiment_component, 2),
                "top_emotions":        [],
                "go_emotions":         {},
                "model":               "vader_nrc_fallback",
            },
            "sentence_count": sent_count,
        }

    def _split_sentences(self, text: str) -> list:
        return [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 10]

    def _factual_density(self, text: str, sentences: list) -> float:
        word_count        = max(len(text.split()), 1)
        attribution_count = len(_ATTRIBUTION_PATTERNS.findall(text))
        stat_count        = len(_STAT_PATTERN.findall(text))
        quote_count       = len(_QUOTE_PATTERN.findall(text))
        sent_count        = max(len(sentences), 1)

        attr_density  = min(1.0, attribution_count / (sent_count * 0.5))
        stat_density  = min(1.0, stat_count / (word_count * 0.02))
        quote_density = min(1.0, quote_count / (sent_count * 0.3))

        return min(1.0, attr_density * 0.5 + stat_density * 0.3 + quote_density * 0.2)