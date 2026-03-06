# src/agents/orchestrator.py
"""
Multi-Agent Orchestrator — v4 (newsmediabias integration)
==========================================================
CHANGES FROM v3:
  - BiasInferenceAgent now uses 4-class newsmediabias model
  - toxic_flag from bias agent triggers an additional credibility penalty
  - FusionEngine._bias_score reads credibility_score (unchanged interface)
  - All other agents/weights unchanged from v3 (already correct)
"""

import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional


class MultiAgentOrchestrator:
    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.agents       = {}
        self._initialize_agents()

    def _initialize_agents(self):
        from src.agents.propaganda_agent   import PropagandaDetectionAgent
        from src.agents.emotion_agent      import EmotionDetectionAgent
        from src.agents.ai_detection_agent import AIDetectionAgent

        print("Initializing Multi-Agent System...")

        # ── Propaganda ────────────────────────────────────────
        try:
            model_path = self.project_root / "models/propaganda/multilabel_propaganda_detector.pth"
            self.agents["propaganda"] = PropagandaDetectionAgent(model_path)
            print("  ✓ Propaganda Agent")
        except Exception as e:
            print(f"  ⚠ Propaganda Agent error: {e}")

        # ── Bias ──────────────────────────────────────────────
        try:
            from src.models.bias_classifier            import BiasInferenceAgent
            from src.feature_engineering.bias_lexicons import BiasLexiconExtractor

            extractor = BiasLexiconExtractor()
            bias_path = self.project_root / "models/bias/political_bias_classifier.pth"
            self.agents["bias"] = BiasInferenceAgent(bias_path, extractor)
            print("  ✓ Bias Agent  (4-class newsmediabias model)")
        except Exception as e:
            print(f"  ⚠ Bias Agent error: {e}")

        # ── Emotion ───────────────────────────────────────────
        try:
            self.agents["emotion"] = EmotionDetectionAgent()
            print("  ✓ Emotion Agent")
        except Exception as e:
            print(f"  ⚠ Emotion Agent error: {e}")

        # ��─ AI Detection ──────────────────────────────────────
        try:
            ai_path = self.project_root / "models/ai_content/ai_detector_research_v1.pt"
            if not ai_path.exists():
                ai_path = self.project_root / "models/ai_content/ai_content_detector.pth"
            self.agents["ai_detection"] = AIDetectionAgent(model_path=ai_path)
            print("  ✓ AI Detection Agent")
        except Exception as e:
            print(f"  ⚠ AI Detection Agent error: {e}")

        # ── Optional: Source Credibility ──────────────────────
        try:
            from src.agents.source_credibility_agent import SourceCredibilityAgent
            self.agents["source_credibility"] = SourceCredibilityAgent()
            print("  ✓ Source Credibility Agent")
        except Exception as e:
            print(f"  ⚠ Source Credibility Agent (optional): {e}")

        # ── Optional: Fact Verification ───────────────────────
        try:
            from src.agents.fact_verification_agent import FactVerificationAgent
            self.agents["fact_verification"] = FactVerificationAgent(
                max_claims=5, top_k_evidence=3,
            )
            print("  ✓ Fact Verification Agent")
        except Exception as e:
            print(f"  ⚠ Fact Verification Agent (optional): {e}")

        print(f"\n  {len(self.agents)} agents initialized")
        print("Multi-Agent System Ready!\n")

    def analyze_text(self, text: str, url: Optional[str] = None) -> dict:
        results = {
            "timestamp": datetime.now().isoformat(),
            "agents":    {},
            "url":       url,
        }

        domain = None
        if url:
            from urllib.parse import urlparse
            host   = urlparse(url).netloc or ""
            domain = host.replace("www.", "").split(":")[0] or None

        for name, agent in self.agents.items():
            try:
                print(f"  → {name.replace('_',' ').title()} Agent...")
                if name == "bias" and domain:
                    results["agents"][name] = agent.analyze(text, domain=domain)
                else:
                    results["agents"][name] = agent.analyze(text)
            except Exception as e:
                print(f"  ⚠ {name} failed: {e}")
                results["agents"][name] = {"error": str(e)}

        print("  ✓ Analysis complete")
        return results

    def analyze_url(self, url: str) -> tuple:
        try:
            from src.agents.fact_verification_agent import ArticleScraper
            title, text, _ = ArticleScraper.scrape(url)
        except Exception:
            import requests
            from bs4 import BeautifulSoup
            resp  = requests.get(url, timeout=15,
                                 headers={"User-Agent": "Mozilla/5.0"})
            soup  = BeautifulSoup(resp.text, "html.parser")
            paras = [p.get_text(strip=True) for p in soup.find_all("p")
                     if len(p.get_text(strip=True)) > 50]
            text  = " ".join(paras[:30])
            title = soup.title.string if soup.title else url

        analysis = self.analyze_text(text, url=url)
        analysis["article_title"] = title
        analysis["article_url"]   = url
        return title, text, analysis


# ─────────────────────────────────────────────────────────────
# FUSION ENGINE
# ─────────────────────────────────────────────────────────────

class FusionEngine:
    BASE_WEIGHTS = {
        "source_credibility": 0.15,
        "fact_verification":  0.25,
        "propaganda":         0.20,
        "bias":               0.15,
        "emotion":            0.15,
        "ai_detection":       0.10,
    }

    def __init__(self, weights=None):
        self.weights = weights or self.BASE_WEIGHTS.copy()

    def _normalise_weights(self, available_agents: set) -> dict:
        active = {k: v for k, v in self.weights.items() if k in available_agents}
        if not active:
            return {}
        total = sum(active.values())
        return {k: v / total for k, v in active.items()}

    def calculate_credibility_score(self, analysis_results: dict) -> dict:
        agents    = analysis_results.get("agents", {})
        available = {k for k, v in agents.items() if isinstance(v, dict) and "error" not in v and v}

        scores = {}
        if "source_credibility" in available:
            scores["source_credibility"] = self._source_score(agents)
        if "fact_verification"  in available:
            scores["fact_verification"]  = self._fact_score(agents)
        if "propaganda"         in available:
            scores["propaganda"]         = self._propaganda_score(agents)
        if "bias"               in available:
            scores["bias"]               = self._bias_score(agents)
        if "emotion"            in available:
            scores["emotion"]            = self._emotion_score(agents)
        if "ai_detection"       in available:
            scores["ai_detection"]       = self._ai_score(agents)

        # Neutral defaults for missing optional agents
        for k in ["propaganda", "bias", "emotion", "ai_detection"]:
            scores.setdefault(k, 65.0)

        w     = self._normalise_weights(set(scores.keys()))
        final = sum(scores[k] * w.get(k, 0.0) for k in scores)

        # ── Penalty multipliers ───────────────────────────────
        prop_raw  = agents.get("propaganda", {}).get("propaganda_score", 0)
        manip_raw = agents.get("emotion", {}).get("manipulation", {}).get("score", 0)

        penalty = 1.0
        if prop_raw  > 55:  penalty *= 0.88
        if manip_raw > 65:  penalty *= 0.92

        # Additional toxic penalty from bias agent
        bias_result = agents.get("bias", {})
        if isinstance(bias_result, dict) and bias_result.get("toxic_flag", False):
            penalty *= 0.85   # -15% for highly biased + toxic content

        final *= penalty

        # ── Veto logic ────────────────────────────────────────
        src           = agents.get("source_credibility", {})
        flags         = src.get("orchestrator_flags", {}) if isinstance(src, dict) else {}
        veto_override = flags.get("veto_override", False)

        fc   = agents.get("fact_verification", {})
        veto = False
        if not veto_override and isinstance(fc, dict):
            veto = fc.get("veto_triggered", False)

        if veto:
            final = min(final, 25.0)

        final = round(min(100.0, max(0.0, final)), 2)

        return {
            "credibility_score": final,
            "component_scores":  scores,
            "weights":           w,
            "credibility_level": self._level(final),
            "veto_applied":      veto,
            "penalty_applied":   round(penalty, 3),
        }

    # ── Score extractors ──────────────────────────────────────

    def _source_score(self, agents):
        s = agents.get("source_credibility", {})
        return float(s.get("credibility_score", 65.0)) if s and "error" not in s else 65.0

    def _fact_score(self, agents):
        fc = agents.get("fact_verification", {})
        return float(fc.get("credibility_score", 50.0)) if fc and "error" not in fc else 50.0

    def _propaganda_score(self, agents):
        p = agents.get("propaganda", {})
        if not p or "error" in p:
            return 70.0
        return max(0.0, 100.0 - float(p.get("propaganda_score", 0)))

    def _bias_score(self, agents):
        b = agents.get("bias", {})
        if not b or "error" in b:
            return 75.0
        return float(b.get("credibility_score", 75.0))

    def _emotion_score(self, agents):
        e = agents.get("emotion", {})
        if not e or "error" in e:
            return 70.0
        return max(0.0, 100.0 - float(e.get("manipulation", {}).get("score", 0)))

    def _ai_score(self, agents):
        a = agents.get("ai_detection", {})
        if not a or "error" in a:
            return 75.0
        return max(0.0, 100.0 - float(a.get("ai_score", 0)) * 0.30)

    @staticmethod
    def _level(s):
        if s >= 75: return "HIGH"
        if s >= 55: return "MODERATE"
        if s >= 35: return "LOW"
        return "VERY LOW"


# ─────────────────────────────────────────────────────────────
# EXPLANATION GENERATOR
# ─────────────────────────────────────────────────────────────

class ExplanationGenerator:
    def generate_detailed_report(self, text, analysis_results, credibility_results):
        agents = analysis_results.get("agents", {})

        fc               = agents.get("fact_verification", {})
        fact_explanation = fc.get("explanation", "") if isinstance(fc, dict) else ""
        claim_details    = []
        if hasattr(fc, "claim_verdicts"):
            for cv in fc.claim_verdicts:
                claim_details.append({
                    "claim":       cv.claim.text,
                    "verdict":     cv.verdict.value,
                    "confidence":  round(cv.confidence, 3),
                    "explanation": cv.explanation,
                })

        src = agents.get("source_credibility", {})
        src_detail = {
            "domain":   src.get("domain"),
            "tier":     src.get("credibility_tier", "UNKNOWN"),
            "score":    src.get("credibility_score", 65),
        } if src and "error" not in src else {}

        bias = agents.get("bias", {})
        bias_detail = {
            "label":        bias.get("bias_label", "Unknown"),
            "confidence":   bias.get("bias_confidence", 0),
            "uncertain":    bias.get("is_uncertain", False),
            "toxic_flag":   bias.get("toxic_flag", False),
            "class_probs":  bias.get("class_probs", {}),
        } if bias and "error" not in bias else {}

        prop = agents.get("propaganda", {})
        prop_detail = {
            "score":             prop.get("propaganda_score", 0),
            "techniques":        [t.get("technique","") for t in prop.get("techniques",[])[:5]],
            "flagged_sentences": prop.get("top_flagged_sentences", []),
        } if prop and "error" not in prop else {}

        emo   = agents.get("emotion", {})
        manip = emo.get("manipulation", {})
        emo_detail = {
            "score":        manip.get("score", 0),
            "top_emotions": manip.get("top_emotions", []),
            "model":        manip.get("model", "unknown"),
        } if emo and "error" not in emo else {}

        ai = agents.get("ai_detection", {})
        ai_detail = {
            "ai_score":  ai.get("ai_score", 0),
            "source":    ai.get("predicted_source", "Unknown"),
            "uncertain": ai.get("is_uncertain", False),
        } if ai and "error" not in ai else {}

        return {
            "summary": {
                "credibility_score": credibility_results["credibility_score"],
                "credibility_level": credibility_results["credibility_level"],
                "preview":           text[:200],
                "veto_applied":      credibility_results.get("veto_applied", False),
                "penalty":           credibility_results.get("penalty_applied", 1.0),
            },
            "components":   credibility_results["component_scores"],
            "source":       src_detail,
            "fact_check":   {"explanation": fact_explanation, "claim_verdicts": claim_details},
            "bias":         bias_detail,
            "propaganda":   prop_detail,
            "emotion":      emo_detail,
            "ai_detection": ai_detail,
        }