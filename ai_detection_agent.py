# src/agents/ai_detection_agent.py
"""
AI Detection Agent — Research Grade v1.1
=========================================
FIX v1.1:
  - When Binoculars inference fails (e.g. CUDA OOM), fall back to
    stylometric classifier instead of returning neutral 20.0.
  - Stylometric model is now ALWAYS loaded as a fallback even when
    Binoculars init succeeds — ensures fallback is always available.
  - OOM detection: catches torch.cuda.OutOfMemoryError specifically
    and offloads Binoculars to avoid repeated OOM on subsequent calls.

UNCHANGED from v1.0:
  - Binary label map {0: Human, 1: AI-Generated}
  - P(AI) direction fix
  - Uncertainty gate (CONFIDENCE_FLOOR=0.60)
  - Same output interface
  - batch_analyze()
"""

from pathlib import Path
from typing  import Optional, Union
import numpy as np

HUMAN_CLASS_IDX  = 0
LABEL_NAMES      = {0: "Human", 1: "AI-Generated"}
CONFIDENCE_FLOOR = 0.60

DEFAULT_MODEL_PATH = "models/ai_content/ai_detector_research_v1.pt"


class AIDetectionAgent:
    """
    AI-generated content detector.

    Primary:  BinocularsDetector (Hans et al. 2024)
    Fallback: Binary DistilBERT stylometric classifier  ← always loaded

    The stylometric model is loaded regardless of whether Binoculars
    is available, so OOM / inference failures always have a fallback.
    """

    def __init__(
        self,
        model_path:            Union[str, Path, None] = None,
        use_binoculars:        bool  = True,
        binoculars_threshold:  float = 0.9,
        binoculars_8bit:       bool  = False,
        device:                Optional[str] = None,
    ):
        self._binoculars          = None
        self._stylometric         = None
        self._backend             = "neutral"
        self._binoculars_dead     = False   # set True after OOM to skip retries

        # ── ALWAYS load stylometric first (guaranteed fallback) ────────────
        _path = model_path or DEFAULT_MODEL_PATH
        try:
            from src.models.ai_content_classifier import AIContentClassifier
            clf = AIContentClassifier()
            clf.load(Path(_path))
            self._stylometric = clf
            self._backend     = "stylometric"
            print("  ✓ AI Detection — stylometric backend loaded (fallback ready)")
        except Exception as e:
            print(f"  ⚠ Stylometric load failed: {e}")
            print(f"     Path tried: {_path}")

        # ── Try Binoculars as primary (better accuracy, needs >14GB VRAM) ──
        if use_binoculars:
            try:
                from src.models.binoculars_detector import BinocularsDetector
                detector = BinocularsDetector(
                    threshold=binoculars_threshold,
                    device=device,
                    load_in_8bit=binoculars_8bit,
                )
                if detector.is_available:
                    self._binoculars = detector
                    self._backend    = "binoculars"
                    print("  ✓ AI Detection Agent — Binoculars backend (SOTA)")
                    print("    ↳ Stylometric fallback also ready")
            except Exception as e:
                print(f"  ⚠ Binoculars init failed (will use stylometric): {e}")

        if self._backend == "neutral":
            print("  ⚠ AI Detection Agent — neutral scores only (no model loaded)")

    # ── Public API ─────────────────────────────────────────────────────────

    def analyze(self, text: str) -> dict:
        if self._backend == "binoculars" and not self._binoculars_dead:
            result = self._analyze_binoculars(text)
            # If Binoculars returned neutral due to failure, try stylometric
            if result["backend"] == "neutral" and self._stylometric is not None:
                print("    ↳ Binoculars failed — using stylometric fallback")
                return self._analyze_stylometric(text)
            return result

        if self._stylometric is not None:
            return self._analyze_stylometric(text)

        return self._neutral_result()

    def batch_analyze(self, texts: list) -> list:
        return [self.analyze(t) for t in texts]

    # ── Binoculars path ────────────────────────────────────────────────────

    def _analyze_binoculars(self, text: str) -> dict:
        import torch
        try:
            result = self._binoculars.score(text)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            err = str(e)
            if "out of memory" in err.lower() or "CUDA" in err:
                print(f"  ⚠ Binoculars OOM — disabling for session, using stylometric")
                self._binoculars_dead = True
                # Free VRAM
                try:
                    del self._binoculars
                    self._binoculars = None
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            else:
                print(f"  ⚠ Binoculars inference error: {e}")
            return self._neutral_result()
        except Exception as e:
            print(f"  ⚠ Binoculars inference error: {e}")
            return self._neutral_result()

        ai_prob   = float(result["ai_probability"])
        is_ai     = bool(result["is_ai"])
        uncertain = bool(result["is_uncertain"])
        ai_score  = 20.0 if uncertain else ai_prob * 100.0

        return {
            "ai_score":          round(ai_score, 2),
            "ai_probability":    round(ai_prob, 4),
            "human_probability": round(1.0 - ai_prob, 4),
            "predicted_source":  "AI-Generated" if is_ai else "Human",
            "is_uncertain":      uncertain,
            "ai_confidence":     round(
                abs(result["binoculars_score"] - self._binoculars.threshold) + 0.5, 3
            ) if self._binoculars else 0.5,
            "backend":           "binoculars",
            "binoculars_score":  result["binoculars_score"],
            "class_probs": {
                "Human":        round(1.0 - ai_prob, 3),
                "AI-Generated": round(ai_prob, 3),
            },
        }

    # ── Stylometric path ───────────────────────────────────────────────────

    def _analyze_stylometric(self, text: str) -> dict:
        try:
            preds, probs, _ = self._safe_predict([text])
        except Exception as e:
            print(f"  ⚠ Stylometric inference error: {e}")
            return self._neutral_result()

        pred_class     = int(preds[0])
        prob_vec       = probs[0]
        max_conf       = float(prob_vec.max())
        human_prob     = float(prob_vec[HUMAN_CLASS_IDX])
        ai_probability = 1.0 - human_prob
        is_uncertain   = max_conf < CONFIDENCE_FLOOR
        ai_score       = 20.0 if is_uncertain else ai_probability * 100.0

        return {
            "ai_score":          round(ai_score, 2),
            "ai_probability":    round(ai_probability, 4),
            "human_probability": round(human_prob, 4),
            "predicted_source":  LABEL_NAMES.get(pred_class, "Unknown"),
            "is_uncertain":      is_uncertain,
            "ai_confidence":     round(max_conf, 3),
            "backend":           "stylometric",
            "binoculars_score":  None,
            "class_probs": {
                LABEL_NAMES[i]: round(float(prob_vec[i]), 3)
                for i in range(len(prob_vec))
            },
        }

    def _safe_predict(self, texts: list):
        result = self._stylometric.predict(texts)
        if len(result) == 3:   return result
        if len(result) == 2:   return result[0], result[1], None
        raise ValueError(f"Unexpected predict() return length: {len(result)}")

    @staticmethod
    def _neutral_result() -> dict:
        return {
            "ai_score":          20.0,
            "ai_probability":    0.2,
            "human_probability": 0.8,
            "predicted_source":  "Unknown",
            "is_uncertain":      True,
            "ai_confidence":     0.0,
            "backend":           "neutral",
            "binoculars_score":  None,
            "class_probs":       {},
        }