# src/agents/propaganda_agent.py
"""
Propaganda Detection Agent — Span-Level Scoring (Improvement #6)
=================================================================
CHANGES FROM ORIGINAL:
  1. Span-level sentence scoring: each sentence gets a propaganda score,
     not just the article-level aggregate. Top flagged sentences reported.

  2. Exempt techniques: Appeal_to_Authority and Repetition are NOT penalised
     as harshly — these appear in legitimate journalism too.

  3. propaganda_score: normalised 0-100 (was sometimes >100 due to linear scaling)

  4. Graceful degradation: if model file missing, returns score=0 with error flag
     instead of crashing the orchestrator.

  5. Top flagged sentences: returns up to 3 highest-scoring sentences for
     ExplanationGenerator to include in report.

  FIX v2:
  6. Sentence-level scoring now uses a SINGLE batched predict_proba() call
     instead of one forward pass per sentence — ~30x faster.

  7. __init__ accepts BOTH model_path AND multilabel_model_path (legacy alias)
     so old callers don't break.
"""

from pathlib import Path
from typing import Union, Optional
import numpy as np


# Techniques that are common in legitimate journalism — dampened weight
EXEMPT_TECHNIQUES = {
    "Appeal_to_Authority",
    "Repetition",
    "Presenting_Irrelevant_Data",
}

# Strong disinformation signals — full weight
HIGH_SIGNAL_TECHNIQUES = {
    "Loaded_Language",
    "Name_Calling,Labeling",
    "Appeal_to_fear-prejudice",
    "Black-and-White_Fallacy",
    "Reductio_ad_hitlerum",
    "Bandwagon,Reductio_ad_hitlerum",
    "Causal_Oversimplification",
    "Whataboutism,Straw_Men,Red_Herring",
}

# Technique weights
_TECH_WEIGHT = {
    "exempt":      0.3,
    "high_signal": 1.5,
    "standard":    1.0,
}


def _technique_weight(technique: str) -> float:
    if technique in EXEMPT_TECHNIQUES:
        return _TECH_WEIGHT["exempt"]
    if technique in HIGH_SIGNAL_TECHNIQUES:
        return _TECH_WEIGHT["high_signal"]
    return _TECH_WEIGHT["standard"]


class PropagandaDetectionAgent:
    """
    Runs the multilabel propaganda technique classifier.
    Produces article-level score + sentence-level breakdown.
    """

    def __init__(
        self,
        model_path: Union[str, Path, None] = None,
        # ── Legacy alias — old callers used this name ──────────────────
        multilabel_model_path: Union[str, Path, None] = None,
    ):
        self._model     = None
        self._available = False

        # Resolve whichever parameter was passed
        resolved = model_path or multilabel_model_path
        self._load_model(resolved)

    # ── Model loading ─────────────────────────────────────────────────────

    def _load_model(self, model_path):
        if model_path is None:
            print("  ⚠ Propaganda Agent — no model path provided")
            return

        path = Path(model_path)
        if not path.exists():
            print(f"  ⚠ Propaganda model not found: {path}")
            print(f"     Train it with: notebooks/09_propaganda_multilabel.py")
            return

        try:
            from src.models.propaganda_multilabel_classifier import (
                PropagandaTechniqueDetector,
            )
            self._model     = PropagandaTechniqueDetector.load(str(path))
            self._available = True
            print(
                f"  ✓ Propaganda Agent loaded  "
                f"({len(self._model.techniques)} techniques, "
                f"threshold={self._model.best_threshold:.2f})"
            )
        except Exception as e:
            print(f"  ⚠ Propaganda Agent load failed: {e}")

    # ── Public API ────────────────────────────────────────────────────────

    def analyze(self, text: str) -> dict:
        if not self._available or self._model is None:
            return self._unavailable_result()

        if not text or not text.strip():
            return self._empty_result()

        try:
            return self._analyze_text(text)
        except Exception as e:
            print(f"  ⚠ Propaganda analysis error: {e}")
            return {**self._empty_result(), "error": str(e)}

    # ── Core analysis ─────────────────────────────────────────────────────

    def _analyze_text(self, text: str) -> dict:
        import re

        threshold = self._model.best_threshold

        # ── Article-level prediction ──────────────────────────────────────
        _, article_probs = self._model.predict([text], threshold=threshold)
        tech_probs = article_probs[0]   # shape: (n_classes,)

        found_techniques = []
        found_exempt     = []

        score_sum  = 0.0
        weight_sum = 0.0

        for i, technique in enumerate(self._model.techniques):
            prob   = float(tech_probs[i])
            weight = _technique_weight(technique)
            score_sum  += prob * weight
            weight_sum += weight

            if prob >= threshold:
                entry = {"technique": technique, "confidence": round(prob, 3)}
                if technique in EXEMPT_TECHNIQUES:
                    found_exempt.append(entry)
                else:
                    found_techniques.append(entry)

        raw_score   = (score_sum / weight_sum) * 100 if weight_sum > 0 else 0.0
        final_score = min(100.0, max(0.0, raw_score))

        # ── Sentence-level scoring — SINGLE batched call ──────────────────
        # FIX: previously called predict() once per sentence (~30 forward passes)
        # Now: one predict_proba() call for all sentences at once
        sentences = [
            s.strip()
            for s in re.split(r"[.!?]+", text)
            if len(s.strip()) > 15
        ]
        top_sentences = self._score_sentences_batched(
            sentences[:30], threshold   # cap at 30 sentences
        )

        return {
            "propaganda_score":      round(final_score, 2),
            "techniques":            sorted(
                found_techniques, key=lambda x: x["confidence"], reverse=True
            ),
            "exempt_techniques":     sorted(
                found_exempt, key=lambda x: x["confidence"], reverse=True
            ),
            "top_flagged_sentences": top_sentences,
            "num_techniques_found":  len(found_techniques),
            "threshold_used":        threshold,
        }

    def _score_sentences_batched(
        self, sentences: list, threshold: float
    ) -> list:
        """
        Score all sentences in ONE forward pass instead of one per sentence.
        Returns top-3 highest-scoring sentences.
        """
        if not sentences:
            return []

        try:
            # Single batched call — shape: (n_sentences, n_classes)
            all_probs = self._model.predict_proba(sentences)
        except Exception as e:
            print(f"  ⚠ Sentence scoring error: {e}")
            return []

        sentence_scores = []
        for sent, probs in zip(sentences, all_probs):
            s_score  = 0.0
            w_sum    = 0.0
            for i, technique in enumerate(self._model.techniques):
                w      = _technique_weight(technique)
                s_score += float(probs[i]) * w
                w_sum   += w
            score = (s_score / w_sum) * 100 if w_sum > 0 else 0.0
            sentence_scores.append({
                "sentence": sent[:120],
                "score":    round(score, 1),
            })

        return sorted(sentence_scores, key=lambda x: x["score"], reverse=True)[:3]

    # ── Result templates ──────────────────────────────────────────────────

    @staticmethod
    def _empty_result() -> dict:
        return {
            "propaganda_score":      0.0,
            "techniques":            [],
            "exempt_techniques":     [],
            "top_flagged_sentences": [],
            "num_techniques_found":  0,
            "threshold_used":        0.5,
        }

    @staticmethod
    def _unavailable_result() -> dict:
        return {
            "propaganda_score":      0.0,
            "techniques":            [],
            "exempt_techniques":     [],
            "top_flagged_sentences": [],
            "num_techniques_found":  0,
            "threshold_used":        0.5,
            "error":                 "Model not available",
        }