# src/pipeline/complete_pipeline.py
"""
Complete Misinformation Detection Pipeline — v4
================================================
CHANGES:
  - Fusion weights rebalanced: fact_verification and source_credibility
    are optional premium agents; core agents (propaganda, bias, emotion,
    ai_detection) carry the full weight when premium agents are absent.
  - The FusionEngine now handles missing-agent normalisation internally,
    so weights here are just the "ideal" starting point.
  - Added score interpretation helper for human-readable output.
"""

from pathlib import Path


# Expected score ranges (for interpretation / testing)
CREDIBILITY_RANGES = {
    "HIGH":      (72, 100),
    "MODERATE":  (52, 72),
    "LOW":       (32, 52),
    "VERY LOW":  (0,  32),
}


class CompleteMisinformationDetector:
    """
    End-to-end misinformation detection pipeline.
    Supports both plain-text and URL inputs.
    """

    def __init__(self, project_root: Path):
        self.project_root          = Path(project_root)
        self.orchestrator          = None
        self.fusion_engine         = None
        self.explanation_generator = None
        self._initialize_pipeline()

    def _initialize_pipeline(self):
        from src.agents.orchestrator import (
            MultiAgentOrchestrator,
            FusionEngine,
            ExplanationGenerator,
        )

        print("=" * 70)
        print("INITIALIZING COMPLETE MISINFORMATION DETECTION PIPELINE")
        print("=" * 70)

        self.orchestrator = MultiAgentOrchestrator(self.project_root)
        print("✓ Multi-Agent Orchestrator loaded")

        # These are the "ideal" weights when all 6 agents run.
        # FusionEngine.calculate_credibility_score() re-normalises
        # automatically if some agents are absent or errored.
        fusion_weights = {
            "source_credibility": 0.15,
            "fact_verification":  0.25,
            "propaganda":         0.20,
            "bias":               0.15,
            "emotion":            0.15,
            "ai_detection":       0.10,
        }
        self.fusion_engine = FusionEngine(fusion_weights)
        print("✓ Fusion Engine initialized")
        print(f"  Ideal weights (re-normalised at runtime): {fusion_weights}")

        self.explanation_generator = ExplanationGenerator()
        print("✓ Explanation Generator initialized")
        print("\nPIPELINE READY 🚀")
        print("=" * 70 + "\n")

    def analyze(self, text: str, generate_report: bool = True) -> dict:
        """Analyze raw article text."""
        analysis    = self.orchestrator.analyze_text(text)
        credibility = self.fusion_engine.calculate_credibility_score(analysis)
        report      = None
        if generate_report:
            report = self.explanation_generator.generate_detailed_report(
                text, analysis, credibility
            )
        return self._build_output(credibility, report, analysis)

    def analyze_url(self, url: str, generate_report: bool = True) -> dict:
        """Scrape article from URL, then run full analysis."""
        title, text, analysis = self.orchestrator.analyze_url(url)
        credibility = self.fusion_engine.calculate_credibility_score(analysis)
        report      = None
        if generate_report:
            report = self.explanation_generator.generate_detailed_report(
                text, analysis, credibility
            )
        out = self._build_output(credibility, report, analysis)
        out["article_title"] = title
        out["article_url"]   = url
        out["article_text"]  = text
        return out

    def batch_analyze(self, texts: list) -> list:
        return [self.analyze(t, generate_report=False) for t in texts]

    @staticmethod
    def _build_output(credibility: dict, report, analysis: dict) -> dict:
        agents = analysis.get("agents", {})
        fc     = agents.get("fact_verification") or {}
        src    = agents.get("source_credibility") or {}

        fact_explanation = ""
        if hasattr(fc, "explanation"):
            fact_explanation = fc.explanation
        elif isinstance(fc, dict):
            fact_explanation = fc.get("explanation", "")

        score = credibility["credibility_score"]
        level = credibility["credibility_level"]

        return {
            "credibility_score":  score,
            "credibility_level":  level,
            "component_scores":   credibility["component_scores"],
            "weights_used":       credibility.get("weights", {}),
            "veto_applied":       credibility.get("veto_applied", False),
            "source_tier":        src.get("credibility_tier", "UNKNOWN"),
            "source_domain":      src.get("domain"),
            "fact_explanation":   fact_explanation,
            "detailed_report":    report,
            "raw_analysis":       analysis,
            "explanation": (
                fact_explanation
                or f"Credibility: {score}/100 ({level}). "
                   f"Penalty applied: {credibility.get('penalty_applied', 1.0):.3f}. "
                   f"Agents used: {list(credibility.get('weights', {}).keys())}"
            ),
        }

    @staticmethod
    def interpret_score(score: float) -> str:
        """Human-readable interpretation of a credibility score."""
        if score >= 72:
            return (f"{score:.1f}/100 — HIGH credibility. "
                    "Content appears factual and balanced.")
        elif score >= 52:
            return (f"{score:.1f}/100 — MODERATE credibility. "
                    "Some concerns detected; verify important claims.")
        elif score >= 32:
            return (f"{score:.1f}/100 — LOW credibility. "
                    "Significant bias, manipulation, or propaganda signals detected.")
        else:
            return (f"{score:.1f}/100 — VERY LOW credibility. "
                    "Strong indicators of misinformation or propaganda.")