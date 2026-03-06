# ==================================================
# System Performance Evaluation (FINAL)
# ==================================================

import sys
from pathlib import Path
import time
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Project root fix
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"✅ Project root added: {PROJECT_ROOT}")

# --------------------------------------------------
from src.pipeline.complete_pipeline import CompleteMisinformationDetector

print("\nSystem Performance Evaluation")
print("=" * 60)

# --------------------------------------------------
# Initialize detector
# --------------------------------------------------
detector = CompleteMisinformationDetector(PROJECT_ROOT)

# --------------------------------------------------
# Test texts
# --------------------------------------------------
test_texts = {
    "short": "This is a short test sentence.",
    "medium": " ".join(["This is a medium length article."] * 20),
    "long": " ".join(["This is a longer article with more content."] * 100),
}

print("\nPerformance Benchmarks:")
print("=" * 60)

performance_data = []

for length_type, text in test_texts.items():
    start = time.time()
    result = detector.analyze(text, generate_report=False)
    elapsed = time.time() - start

    print(f"\n{length_type.upper()} TEXT")
    print(f"  Characters: {len(text)}")
    print(f"  Words: {len(text.split())}")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Credibility Score: {result['credibility_score']}")

    performance_data.append({
        "length": length_type,
        "characters": len(text),
        "words": len(text.split()),
        "time_sec": elapsed,
        "score": result["credibility_score"]
    })

# --------------------------------------------------
# Visualization
# --------------------------------------------------
df = pd.DataFrame(performance_data)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(df["length"], df["time_sec"], edgecolor="black")
axes[0].set_title("Processing Time vs Text Length", fontweight="bold")
axes[0].set_ylabel("Seconds")
axes[0].grid(axis="y", alpha=0.3)

axes[1].scatter(df["words"], df["time_sec"], s=200, edgecolor="black")
axes[1].set_title("Words vs Processing Time", fontweight="bold")
axes[1].set_xlabel("Words")
axes[1].set_ylabel("Seconds")
axes[1].grid(alpha=0.3)

plt.tight_layout()

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

out_path = RESULTS_DIR / "system_performance.png"
plt.savefig(out_path, dpi=300)
plt.show()

print(f"\n✓ Performance plot saved to {out_path}")
print("✓ System evaluation complete")