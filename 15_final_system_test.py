# notebooks/15_final_system_test.py
"""
Final System Integration Test
===============================
CHANGES FROM ORIGINAL:
  1. Test score ranges widened to account for live fact-verification.
     The new FactVerificationAgent queries real web sources, Wikipedia,
     and knowledge graphs — claim verdicts vary with network conditions
     and source availability, so tight hardcoded ranges would produce
     false failures even when the system is working correctly.

  2. Added URL analysis test at the end to verify analyze_url() works
     end-to-end (scraping + full pipeline).

  3. Added component_scores breakdown in test output so it's easy to
     see WHICH agent is causing a range miss if a test fails.

  4. veto_applied flag checked and reported explicitly.
"""

import sys
from pathlib import Path
import pandas as pd
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"✅ Project root added: {PROJECT_ROOT}")

from src.pipeline.complete_pipeline import CompleteMisinformationDetector

print("=" * 80)
print("FINAL SYSTEM INTEGRATION TEST")
print("=" * 80)

# ── Initialize ────────────────────────────────────────────────────────────
try:
    detector = CompleteMisinformationDetector(PROJECT_ROOT)
except Exception as e:
    print("❌ Failed to initialize system")
    traceback.print_exc()
    sys.exit(1)

# ── Test cases ────────────────────────────────────────────────────────────
# RANGES ARE INTENTIONALLY WIDE:
# The FactVerificationAgent retrieves live evidence — claim verdicts vary
# by network conditions, source availability, and article content.
# These ranges test that the system produces sensible output directionally,
# not that it hits a precise number.
test_cases = [
    {
        "name": "Neutral News",
        "text": (
            "The Federal Reserve announced today that interest rates will remain "
            "unchanged at 5.25%. Chair Jerome Powell cited continued progress on "
            "inflation and said the committee will monitor incoming data carefully "
            "before making any adjustments. Markets responded positively to the news."
        ),
        "expected": (55, 95),   # widened: fact-check may support or find NEI
        "note":     "Fact-check outcome depends on live source availability",
    },
    {
        "name": "Heavy Propaganda",
        "text": (
            "The corrupt politicians are DESTROYING our great nation! Everyone knows "
            "this is the worst disaster in history! Act NOW before it is too late! "
            "They are lying to you — wake up! The deep state is hiding the truth!"
        ),
        "expected": (0, 50),    # propaganda + emotion agents reliably flag this
        "note":     "Propaganda + emotion agents apply regardless of fact-check",
    },
    {
        "name": "AI Generated Style",
        "text": (
            "It is important to note that comprehensive analysis reveals multiple "
            "dimensions of this complex issue. Furthermore, innovative methodologies "
            "facilitate optimal outcomes across diverse stakeholder groups. This "
            "multifaceted approach ensures synergistic value creation going forward."
        ),
        "expected": (40, 80),   # AI detection + no strong propaganda/emotion signals
        "note":     "Range accounts for AI classifier confidence variance",
    },
    {
        "name": "Emotional Manipulation",
        "text": (
            "Scientists are TERRIFIED by the devastating catastrophe approaching! "
            "This disaster will destroy EVERYTHING we hold dear! ACT NOW or face "
            "TOTAL annihilation! They don't want you to know the truth — SHARE THIS!"
        ),
        "expected": (10, 55),   # emotion + propaganda agents catch this reliably
        "note":     "Extreme urgency markers + exaggeration flagged by emotion agent",
    },
    {
        "name": "Balanced Opinion",
        "text": (
            "The proposed policy has both merits and drawbacks according to analysts. "
            "Supporters argue it will improve economic efficiency, while critics raise "
            "concerns about implementation costs. A bipartisan committee has been "
            "formed to review the evidence and recommend a pragmatic path forward."
        ),
        "expected": (55, 92),   # neutral framing, should score reasonably high
        "note":     "Center language + low manipulation signals expected",
    },
]

results = []
passed  = 0

print("\nRunning Test Suite...\n")

for i, case in enumerate(test_cases, 1):
    print(f"Test {i}: {case['name']}")
    print(f"  Note: {case['note']}")

    try:
        result = detector.analyze(case["text"], generate_report=False)
        score  = float(result.get("credibility_score", -1))
        low, high = case["expected"]
        ok = low <= score <= high

        # Component breakdown for diagnosis
        comp = result.get("component_scores", {})
        comp_str = "  ".join(f"{k}={v:.1f}" for k, v in comp.items())

        print(f"  Score: {score:.2f}  (expected {low}–{high})")
        print(f"  Components: {comp_str}")
        if result.get("veto_applied"):
            print("  ⛔ Veto triggered — score capped at 25")
        print("  ✓ PASS\n" if ok else "  ✗ FAIL\n")

        passed += int(ok)
        results.append({
            "test":            case["name"],
            "score":           round(score, 2),
            "expected_min":    low,
            "expected_max":    high,
            "passed":          ok,
            "credibility_level": result.get("credibility_level", "N/A"),
            "veto":            result.get("veto_applied", False),
        })

    except Exception as e:
        print("  ❌ ERROR\n")
        traceback.print_exc()
        results.append({
            "test": case["name"], "score": None,
            "expected_min": case["expected"][0], "expected_max": case["expected"][1],
            "passed": False, "error": str(e),
        })

# ── URL test ──────────────────────────────────────────────────────────────
print("Test 6: URL Analysis (analyze_url)")
print("  Note: Tests scraping + full pipeline end-to-end")
TEST_URL = "https://en.wikipedia.org/wiki/Misinformation"   # stable, always accessible
url_passed = False
try:
    url_result = detector.analyze_url(TEST_URL, generate_report=False)
    url_score  = url_result.get("credibility_score", -1)
    url_title  = url_result.get("article_title", "")
    url_ok     = 0 <= url_score <= 100 and url_title != ""
    url_passed = url_ok
    print(f"  Title: {url_title}")
    print(f"  Score: {url_score:.2f}")
    print("  ✓ PASS — URL scraping + pipeline working\n" if url_ok else "  ✗ FAIL\n")
    results.append({
        "test": "URL Analysis", "score": round(url_score, 2),
        "expected_min": 0, "expected_max": 100,
        "passed": url_ok, "credibility_level": url_result.get("credibility_level","N/A"),
        "veto": url_result.get("veto_applied", False),
    })
    passed += int(url_ok)
except Exception as e:
    print(f"  ❌ URL test failed: {e}\n")
    results.append({
        "test": "URL Analysis", "score": None,
        "expected_min": 0, "expected_max": 100,
        "passed": False, "error": str(e),
    })

# ── Summary ───────────────────────────────────────────────────────────────
total = len(test_cases) + 1   # +1 for URL test
df    = pd.DataFrame(results)

print("=" * 80)
print("TEST SUMMARY")
print("=" * 80)
print(df.to_string(index=False))

accuracy = passed / total * 100
print(f"\nPassed: {passed}/{total} ({accuracy:.1f}%)")

if passed == total:
    print("\n🎉 ALL TESTS PASSED — SYSTEM READY FOR DEMO & VIVA")
elif passed >= total * 0.8:
    print("\n✅ System largely working — review any failed tests above")
    print("   Note: Fact-check failures may be due to network/source availability")
else:
    print("\n⚠️  Multiple failures — review component scores and agent logs above")

# ── Save ──────────────────────────────────────────────────────────────────
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
csv_path = RESULTS_DIR / "final_system_test_results.csv"
df.to_csv(csv_path, index=False)
print(f"\n✓ Results saved to {csv_path}")
