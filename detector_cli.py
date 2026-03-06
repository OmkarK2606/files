# src/cli/detector_cli.py
"""
Misinformation Detection System — Command Line Interface
=========================================================
CHANGES FROM ORIGINAL:
  1. CompleteMisinformationDetector(config) → CompleteMisinformationDetector(PROJECT_ROOT)
     The pipeline __init__ takes a Path, not a config dict. This was a crash bug.

  2. Detailed report display updated to match new report structure:
     fact_check.claim_verdicts instead of old evidence/recommendations lists.

  3. Added --url flag — runs analyze_url() instead of analyze() so you can
     pass a news article URL directly from the command line.

  4. Added --project-root flag so the CLI works from any working directory.
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT_DEFAULT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT_DEFAULT))

from src.pipeline.complete_pipeline import CompleteMisinformationDetector


def main():
    parser = argparse.ArgumentParser(
        description="MisinfoGuard — Analyze news articles for credibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze pasted text
  python detector_cli.py "The president signed the bill today."

  # Analyze a text file
  python detector_cli.py article.txt --detailed

  # Analyze a URL
  python detector_cli.py --url https://www.bbc.com/news/article-12345

  # Analyze URL with detailed report
  python detector_cli.py --url https://reuters.com/article/xyz --detailed
        """
    )

    parser.add_argument(
        "text",
        type=str,
        nargs="?",
        default=None,
        help="Text to analyze, or path to a .txt file (omit when using --url)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="URL of a news article to scrape and analyze",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Show per-claim fact-check verdicts in the report",
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(PROJECT_ROOT_DEFAULT),
        help="Path to the misinformation-detector project root",
    )

    args = parser.parse_args()

    # ── Validate inputs ───────────────────────────────────────────────────
    if args.url is None and args.text is None:
        parser.error("Provide either text/file argument or --url flag.")

    if args.url is not None and args.text is not None:
        parser.error("Provide either text/file OR --url, not both.")

    # ── Initialize detector ───────────────────────────────────────────────
    project_root = Path(args.project_root)
    print("Initializing MisinfoGuard...\n")

    # FIX: pass project_root (Path), not config dict
    detector = CompleteMisinformationDetector(project_root)

    # ── Run analysis ──────────────────────────────────────────────────────
    print("Analyzing...\n")

    if args.url:
        # URL mode — scrape then analyze
        result = detector.analyze_url(args.url, generate_report=args.detailed)
        title  = result.get("article_title", "")
        if title:
            print(f"Article: {title}")
        print(f"URL:     {args.url}\n")
        text_for_display = args.url
    else:
        # Text / file mode
        text = args.text
        if Path(text).exists():
            with open(text, "r", encoding="utf-8") as f:
                text = f.read()
        result = detector.analyze(text, generate_report=args.detailed)
        text_for_display = text

    # ── Display results ───────────────────────────────────────────────────
    print("=" * 60)
    print("CREDIBILITY ASSESSMENT")
    print("=" * 60)
    print(f"Score:  {result['credibility_score']}/100")
    print(f"Level:  {result['credibility_level']}")

    if result.get("veto_applied"):
        print("\n⛔ VETO TRIGGERED — majority of claims contradicted by evidence")

    print(f"\nFact-check: {result.get('fact_explanation', result.get('explanation', ''))}")

    # Component breakdown
    comp = result.get("component_scores", {})
    if comp:
        print("\nComponent Scores:")
        for k, v in comp.items():
            bar = "█" * int(v / 5)
            print(f"  {k:<20} {v:5.1f}  {bar}")

    # ── Detailed report ───────────────────────────────────────────────────
    if args.detailed and result.get("detailed_report"):
        report = result["detailed_report"]

        # Fact-check claim verdicts (NEW structure)
        fc = report.get("fact_check", {})
        claims = fc.get("claim_verdicts", [])
        if claims:
            print(f"\n{'='*60}")
            print(f"FACT-CHECK — {len(claims)} CLAIMS VERIFIED")
            print("=" * 60)
            ICONS = {
                "SUPPORTS": "✅", "REFUTES": "❌",
                "CONFLICTING": "⚠️", "NOT_ENOUGH_INFO": "❓",
            }
            for i, cv in enumerate(claims, 1):
                icon = ICONS.get(cv.get("verdict", ""), "❓")
                print(f"\n  {i}. {icon} {cv.get('verdict','')}"
                      f"  (conf={cv.get('confidence',0):.2f})")
                print(f"     Claim: {cv.get('claim','')[:120]}")
                print(f"     {cv.get('explanation','')}")
                for src in cv.get("supporting", [])[:1]:
                    print(f"     ✓ {src}")
                for src in cv.get("refuting", [])[:1]:
                    print(f"     ✗ {src}")

        # Propaganda details
        prop = report.get("propaganda", {})
        if prop and prop.get("techniques"):
            print(f"\nPropaganda techniques detected: {', '.join(prop['techniques'])}")
        if prop and prop.get("exempt"):
            print(f"Journalism-structural (exempt): {', '.join(prop['exempt'])}")

        # Bias details
        bias = report.get("bias", {})
        if bias:
            uncertain = " (uncertain)" if bias.get("uncertain") else ""
            print(f"\nBias:  {bias.get('label','?')}{uncertain}  "
                  f"(conf={bias.get('confidence',0):.2f}, "
                  f"center_prob={bias.get('center_prob',0):.2f})")

        # Emotion details
        emo = report.get("emotion", {})
        if emo:
            print(f"\nEmotion manipulation score: {emo.get('score',0):.1f}")
            print(f"  Factual density:   {emo.get('factual_density',0):.3f}")
            print(f"  Factual discount:  -{emo.get('discount',0):.1f} pts")
            print(f"  Structural score:  {emo.get('structural',0):.1f}")


if __name__ == "__main__":
    main()
