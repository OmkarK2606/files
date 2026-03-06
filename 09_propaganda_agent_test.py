import sys
from pathlib import Path

# ------------------------------------------------------------------
# Project root setup (FINAL)
# ------------------------------------------------------------------
PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
sys.path.insert(0, str(PROJECT_ROOT))
print(f"✅ Project root added: {PROJECT_ROOT}")

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------
from src.agents.propaganda_agent import PropagandaDetectionAgent

# ------------------------------------------------------------------
# Model path (ONLY multilabel)
# ------------------------------------------------------------------
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "propaganda"
    / "multilabel_propaganda_detector.pth"
)

# ------------------------------------------------------------------
# Initialize agent
# ------------------------------------------------------------------
agent = PropagandaDetectionAgent(
    multilabel_model_path=str(MODEL_PATH)
)

print("\nPropaganda Detection Agent Ready")
print("=" * 60)

# ------------------------------------------------------------------
# Test cases
# ------------------------------------------------------------------
tests = [
    "The corrupt elite are destroying our country!",
    "According to a peer-reviewed study, emissions have decreased.",
    "Everyone knows this is the only solution.",
    "The president announced new economic reforms today.",
]

for i, text in enumerate(tests, 1):
    print(f"\n{i}. Text: {text}")
    result = agent.analyze(text)

    print(f"   Has Propaganda: {result['has_propaganda']}")
    print(f"   Score: {result['propaganda_score']}")
    if result["techniques"]:
        print("   Techniques:")
        for t in result["techniques"]:
            print(f"     - {t['technique']} ({t['confidence']:.3f})")
    else:
        print("   Techniques: None")

    print("-" * 60)