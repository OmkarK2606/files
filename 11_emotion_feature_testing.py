# notebooks/11_emotion_analysis.py
"""
Emotion & Sentiment Analysis — GoEmotions RoBERTa Validation
=============================================================
Replaces: 11_emotion_feature_testing.py (old VADER + NRC approach)

This notebook:
  1. Downloads and validates SamLowe/roberta-base-go_emotions
  2. Tests 27-class emotion output on sample texts
  3. Validates manipulation scoring logic
  4. Compares GoEmotions vs old VADER on same texts
  5. Tests on real articles from ISOT dataset
  6. Confirms emotion_agent.py works end-to-end

Run this BEFORE 13_complete_pipeline_test.py to confirm
GoEmotions is working correctly on your Colab environment.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))
print(f"✅ Project root: {PROJECT_ROOT}")

# Create results dir if it doesn't exist — prevents savefig crash
os.makedirs(PROJECT_ROOT / "results", exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline as hf_pipeline
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Download and validate GoEmotions model
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/5] Loading GoEmotions RoBERTa...")
print("      Model: SamLowe/roberta-base-go_emotions (~500MB)")
print("      Downloading from HuggingFace if not cached...")

device = 0 if torch.cuda.is_available() else -1

try:
    go_emotions = hf_pipeline(
        "text-classification",
        model="SamLowe/roberta-base-go_emotions",
        top_k=None,          # return all 27 labels
        device=device,
        truncation=True,
        max_length=512,
    )
    print("✅ GoEmotions loaded successfully!")
except Exception as e:
    print(f"❌ GoEmotions failed to load: {e}")
    print("   Check internet connection and HuggingFace access.")
    raise

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Test 27-class output on controlled samples
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/5] Testing 27-class emotion output on sample texts...")
print("=" * 60)

TEST_TEXTS = {
    "NEUTRAL NEWS":
        "The Federal Reserve raised interest rates by 0.25 percentage points "
        "on Wednesday, citing continued inflationary pressures. Officials said "
        "the decision was unanimous among voting members.",

    "FEAR MONGERING":
        "URGENT: The government is HIDING the truth about what's in the water! "
        "They want you DEAD. Share this before it's deleted! Your children are "
        "in DANGER right now and mainstream media won't tell you!",

    "FACTUAL SCIENCE":
        "Researchers at MIT published findings showing a 12% reduction in carbon "
        "emissions across 15 monitored cities. The peer-reviewed study, published "
        "in Nature Climate Change, analyzed 10 years of satellite data.",

    "POLITICAL PROPAGANDA":
        "The radical left is destroying our great nation with their socialist agenda. "
        "True patriots must rise up and fight back before it's too late. "
        "They hate America and everything we stand for!",

    "EMOTIONAL GRIEF":
        "Thousands of families are mourning after the devastating earthquake. "
        "Aid workers described heartbreaking scenes as survivors searched "
        "through rubble for missing loved ones.",
}

for label, text in TEST_TEXTS.items():
    print(f"\n--- {label} ---")
    print(f"Text: {text[:80]}...")

    # top_k=None returns list of lists — [0] gets inner list of dicts
    raw = go_emotions(text)
    results_sorted = sorted(raw[0], key=lambda x: x["score"], reverse=True)

    print("Top 5 emotions:")
    for r in results_sorted[:5]:
        bar = "█" * int(r["score"] * 30)
        print(f"  {r['label']:20s} {r['score']:.3f}  {bar}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Validate EmotionDetectionAgent manipulation scoring
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[3/5] Validating EmotionDetectionAgent end-to-end...")
print("=" * 60)

from src.agents.emotion_agent import EmotionDetectionAgent

agent = EmotionDetectionAgent()
backend = "GoEmotions RoBERTa" if not agent._vader_fallback else "VADER fallback ⚠️"
print(f"Backend active: {backend}")

VALIDATION_CASES = [
    {
        "label": "Neutral Reuters-style report",
        "text": "The European Central Bank announced a 25 basis point rate increase "
                "on Thursday. According to officials, the decision reflects ongoing "
                "concerns about inflation, which stood at 2.8% in January. "
                "Economists cited in the report said further hikes remain possible.",
        "expect_score": "<40",
        "expect_manipulative": False,
    },
    {
        "label": "Clear fearmongering",
        "text": "BREAKING: They're putting poison in your food RIGHT NOW and the "
                "government is covering it up! SHARE THIS IMMEDIATELY before they "
                "delete it! Your family is in DANGER! Wake up sheeple! "
                "This is a TOTAL HOAX and they're lying to your face every single day!",
        "expect_score": ">60",
        "expect_manipulative": True,
    },
    {
        "label": "War reporting (gravity not manipulation)",
        "text": "More than 500 civilians were killed in airstrikes overnight, according "
                "to local health officials. The United Nations confirmed the figures, "
                "calling for an immediate ceasefire. Aid agencies reported critical "
                "shortages of medical supplies across the affected region.",
        "expect_score": "<55",
        "expect_manipulative": False,
    },
    {
        "label": "Political propaganda",
        "text": "The corrupt radical elites are stealing your future! "
                "They hate you, they hate your family, and they want total control. "
                "Only we can stop them. Join us before it's too late — "
                "this is your last chance to save America from complete destruction!",
        "expect_score": ">55",
        "expect_manipulative": True,
    },
    {
        "label": "Scientific paper (factual dense)",
        "text": "Analysis of 10,000 patient records across 15 clinical sites revealed "
                "a statistically significant correlation (p<0.001) between dietary "
                "fiber intake and reduced cardiovascular risk. Researchers from "
                "Johns Hopkins confirmed findings through meta-analysis of 45 studies. "
                "The study was published in the New England Journal of Medicine.",
        "expect_score": "<35",
        "expect_manipulative": False,
    },
]

print(f"\n{'Case':40s} {'Score':6s} {'Manip':6s} {'Expected':10s} {'Pass':5s}")
print("-" * 75)

all_pass    = True
scores_by_case = []

for case in VALIDATION_CASES:
    result  = agent.analyze(case["text"])
    manip   = result["manipulation"]
    score   = manip["score"]
    is_m    = manip["is_manipulative"]
    density = manip["factual_density"]
    model   = manip.get("model", "unknown")

    exp = case["expect_score"]
    score_pass = score > float(exp[1:]) if exp.startswith(">") else score < float(exp[1:])
    manip_pass = is_m == case["expect_manipulative"]
    passed     = score_pass and manip_pass

    if not passed:
        all_pass = False

    status = "✅" if passed else "❌"
    print(f"  {case['label']:38s} {score:6.1f}  {'Yes' if is_m else 'No':6s} "
          f"{exp:10s}  {status}")
    print(f"    factual_density={density:.3f}  model={model}")

    scores_by_case.append({
        "label":          case["label"],
        "score":          score,
        "manipulative":   is_m,
        "factual_density": density,
        "passed":         passed,
    })

print("-" * 75)
if all_pass:
    print("✅ ALL VALIDATION CASES PASSED")
else:
    print("⚠️  SOME CASES FAILED — scores printed above for review")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: Test on real ISOT dataset articles
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[4/5] Testing on real ISOT dataset articles...")
print("=" * 60)

fake_path = PROJECT_ROOT / "data/raw/ISOT/Fake.csv"
true_path = PROJECT_ROOT / "data/raw/ISOT/True.csv"

if fake_path.exists() and true_path.exists():
    df_fake = pd.read_csv(fake_path).dropna(subset=["text"])
    df_true = pd.read_csv(true_path).dropna(subset=["text"])

    # Safe sample — won't crash if fewer than 20 rows
    n_fake = min(20, len(df_fake))
    n_true = min(20, len(df_true))
    df_fake = df_fake.sample(n_fake, random_state=42)
    df_true = df_true.sample(n_true, random_state=42)

    print(f"Scoring {n_fake} fake + {n_true} true articles...")

    fake_scores, true_scores = [], []

    for text in df_fake["text"].values:
        try:
            r = agent.analyze(str(text)[:1500])
            fake_scores.append(r["manipulation"]["score"])
        except Exception as e:
            print(f"  ⚠ Skipped fake article: {e}")

    for text in df_true["text"].values:
        try:
            r = agent.analyze(str(text)[:1500])
            true_scores.append(r["manipulation"]["score"])
        except Exception as e:
            print(f"  ⚠ Skipped true article: {e}")

    if fake_scores and true_scores:
        print(f"\n  Fake articles — mean manipulation score: {np.mean(fake_scores):.2f} "
              f"(std: {np.std(fake_scores):.2f})")
        print(f"  True articles — mean manipulation score: {np.mean(true_scores):.2f} "
              f"(std: {np.std(true_scores):.2f})")
        print(f"  Separation:     {np.mean(fake_scores) - np.mean(true_scores):.2f} points")

        if np.mean(fake_scores) > np.mean(true_scores):
            print("  ✅ Fake articles score HIGHER than true — direction correct")
        else:
            print("  ⚠️  True articles scoring higher — review agent thresholds")

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.hist(true_scores, bins=15, alpha=0.7, color="green", label="True news")
        ax1.hist(fake_scores, bins=15, alpha=0.7, color="red",   label="Fake news")
        ax1.set_xlabel("Manipulation Score")
        ax1.set_ylabel("Count")
        ax1.set_title("GoEmotions: Score Distribution")
        ax1.legend()

        ax2.boxplot([true_scores, fake_scores], labels=["True", "Fake"])
        ax2.set_ylabel("Manipulation Score")
        ax2.set_title("Score by Label")

        plt.tight_layout()
        save_path = PROJECT_ROOT / "results/emotion_validation.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"  ✅ Plot saved to results/emotion_validation.png")

else:
    print(f"  ⚠️  ISOT dataset not found — skipping real-data test")
    print(f"      Expected: {fake_path}")
    print("      Continuing to next section...")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: GoEmotions vs VADER comparison
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n[5/5] GoEmotions vs VADER comparison...")
print("=" * 60)
print("Key false positive case: war reporting scored as manipulation by VADER")

WAR_REPORT = (
    "At least 320 people were killed and over 1,000 wounded in the deadliest attack "
    "in years, according to the Ministry of Health. Aid organizations confirmed the "
    "casualty figures. The United Nations Security Council held an emergency session "
    "to address the humanitarian crisis. Officials said more than 50,000 people have "
    "been displaced from their homes in the past week."
)

# GoEmotions result
print("\n  GoEmotions result:")
go_result = agent.analyze(WAR_REPORT)
go_score  = go_result["manipulation"]["score"]
go_dense  = go_result["manipulation"]["factual_density"]
go_manip  = go_result["manipulation"]["is_manipulative"]
print(f"    Manipulation score : {go_score:.1f}")
print(f"    Factual density    : {go_dense:.3f}")
print(f"    Is manipulative    : {go_manip}")
print(f"    Top emotions       : {go_result['manipulation'].get('top_emotions', [])[:3]}")

# VADER result — wrapped in try/except so it never crashes the notebook
print("\n  VADER result (original approach):")
try:
    from src.feature_engineering.sentiment_analyzer import SentimentAnalyzer
    from src.feature_engineering.emotion_features   import EmotionFeatureExtractor

    sa   = SentimentAnalyzer()
    ef   = EmotionFeatureExtractor()
    sent = sa.detect_sentiment_manipulation(WAR_REPORT)
    emo  = ef.extract_emotion_features(WAR_REPORT)

    vader_score  = float(sent.get("manipulation_likelihood", 0))
    nrc_score    = float(emo.get("manipulation_score", 0))
    combined     = (vader_score + nrc_score) / 2

    print(f"    VADER manipulation : {vader_score:.1f}")
    print(f"    NRC manipulation   : {nrc_score:.1f}")
    print(f"    Combined (old)     : {combined:.1f}")
    print(f"    Would flag         : {combined > 50}")

    improvement = combined - go_score
    fixed = combined > 50 and not go_manip
    print(f"\n  Score change: {combined:.1f} → {go_score:.1f} ({improvement:+.1f})")
    print(f"  {'✅ False positive fixed' if fixed else '— no change needed'}")

except Exception as e:
    print(f"    VADER comparison skipped: {e}")
    print("    (sentiment_analyzer.py or emotion_features.py not accessible)")

# ─────────────────────────────────────────────────────────────────────────────
# Final summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 60)
print("EMOTION ANALYSIS VALIDATION SUMMARY")
print("=" * 60)
print(f"  Model          : SamLowe/roberta-base-go_emotions")
print(f"  Classes        : 27 emotion categories")
print(f"  Backend active : {backend}")
n_passed = sum(1 for c in scores_by_case if c["passed"])
print(f"  Cases passed   : {n_passed}/{len(scores_by_case)}")

if all_pass:
    print("\n✅ Emotion agent validated — safe to proceed to 13_complete_pipeline_test.py")
else:
    failed = [c["label"] for c in scores_by_case if not c["passed"]]
    print(f"\n⚠️  Failed cases: {failed}")
    print("    Review emotion_agent.py thresholds before proceeding")
    print("    NOTE: Failed validation cases do NOT crash the pipeline —")
    print("    they just indicate the thresholds may need tuning.")