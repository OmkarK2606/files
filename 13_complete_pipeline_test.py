# notebooks/13_complete_pipeline_test.py
"""
Complete Misinformation Detection Pipeline Test
================================================
ALL 6 AGENTS:
  1. PropagandaDetectionAgent    models/propaganda/multilabel_propaganda_detector.pth
  2. BiasInferenceAgent          models/bias/political_bias_classifier.pth  (5-class Baly)
  3. EmotionDetectionAgent       GoEmotions RoBERTa  (VADER fallback)
  4. AIDetectionAgent            Binoculars → OOM → stylometric fallback
  5. FactVerificationAgent       DuckDuckGo + Wikipedia + NLI (DeBERTa)
  6. SourceCredibilityAgent      MBFC database + domain signals

FIXES APPLIED vs previous version:
  F1  propaganda init  — model_path= not multilabel_model_path=
  F2  bias init        — BiasInferenceAgent not PoliticalBiasClassifier
  F3  emotion init     — EmotionDetectionAgent not EmotionFeatureExtractor
  F4  ai detection     — stylometric ALWAYS loaded as Binoculars fallback
                         OOM detected, VRAM freed, fallback auto-engaged
  F5  source cred      — analyze(url=...) not analyze(text)
                         test articles have no URL → returns UNKNOWN/65
  F6  fact verification— SPARQLWrapper installed before agent init
  F7  fusion           — missing agents excluded from weight pool (re-normalised)
                         broken placeholder scores (50.0, 37.0) never enter fusion
  F8  heatmap          — RdYlGn (green=credible) not RdYlGn_r
  F9  expected ranges  — updated to match 6-agent fusion output range
"""

import subprocess
import sys
from pathlib import Path

# ── Install missing dependencies FIRST (before any agent imports) ─────────────
print("Checking dependencies...")
subprocess.run([
    "pip", "install", "-q",
    "SPARQLWrapper",        # FactVerificationAgent — Wikidata SPARQL
    "rank-bm25",            # FactVerificationAgent — BM25 evidence retrieval
    "duckduckgo-search",    # FactVerificationAgent — live evidence
], check=False)
subprocess.run(
    ["python", "-m", "spacy", "download", "en_core_web_sm", "-q"],
    check=False,
)
print("✓ Dependencies ready\n")

PROJECT_ROOT = Path("/content/drive/MyDrive/misinformation-detector")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print(f"✅ Project root added: {PROJECT_ROOT}")

import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def to_native(obj):
    """Recursively convert numpy/torch types → native Python for JSON."""
    if isinstance(obj, dict):       return {k: to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):       return [to_native(v) for v in obj]
    if isinstance(obj, np.generic): return obj.item()
    return obj

def safe_float(val, default=0.0):
    try:    return float(val)
    except: return default

# ────────────────────────────────────────────────────────��────────────────────
# TEST ARTICLES
# Each article optionally has a "url" field — used by SourceCredibilityAgent.
# Test articles have no URL so source credibility returns UNKNOWN/65 (correct).
# ─────────────────────────────────────────────────────────────────────────────
test_articles = [
    {
        "title": "Neutral Public Policy Analysis",
        "url":   None,
        "text":  """
The role of public transportation in urban development has been widely discussed
by policymakers, economists, and environmental planners. As cities expand and
populations increase, the demand for efficient, affordable, and sustainable
transport systems becomes more pressing. Public transportation, when planned
effectively, has the potential to reduce congestion, lower emissions, and improve
access to economic opportunities for residents across income groups.

One of the primary benefits of public transit systems is their ability to move
large numbers of people efficiently. Compared to private vehicles, buses, trains,
and metro systems use less road space per passenger and can significantly reduce
traffic congestion during peak hours. This also contributes to lower fuel
consumption and reduced greenhouse gas emissions, aligning with broader
environmental goals.

However, public transportation systems require substantial upfront investment
and ongoing maintenance. Infrastructure costs, operational subsidies, and
workforce expenses can place a burden on government budgets, particularly in
developing economies. Additionally, poorly planned systems may fail to attract
sufficient ridership, resulting in underutilized assets and inefficiencies.

Overall, public transportation represents a complex policy area that requires
careful planning, stakeholder engagement, and long-term commitment. Evidence from
multiple cities suggests that well-designed systems can deliver economic,
environmental, and social benefits when integrated into broader urban strategies.
""",
    },
    {
        "title": "Emotionally Charged Climate Commentary",
        "url":   None,
        "text":  """
The world is standing on the edge of a climate catastrophe, and the warning signs
are impossible to ignore. Glaciers are melting at unprecedented rates, forests are
burning across continents, and coastal communities are already being displaced by
rising sea levels. Scientists have been sounding the alarm for decades, yet
political inaction continues to push humanity closer to irreversible damage.

Every year of delay compounds the suffering that future generations will be forced
to endure. Entire ecosystems are collapsing, taking with them the livelihoods of
millions who depend on agriculture, fishing, and natural resources.

Despite this, powerful industries continue to downplay the crisis, funding
misinformation campaigns that sow doubt and confusion. This deliberate
manipulation undermines public trust and delays meaningful action.

If decisive action is not taken now, the consequences will be catastrophic.
Governments, corporations, and individuals must recognize the urgency of the
moment and act with the seriousness it demands.
""",
    },
    {
        "title": "AI-Structured Economic Outlook",
        "url":   None,
        "text":  """
This analysis evaluates recent macroeconomic trends with a focus on inflation
dynamics, labor market participation, and monetary policy responses. Data from the
past fiscal year indicate a gradual stabilization following periods of volatility
driven by global supply chain disruptions and geopolitical uncertainty.

Inflation rates, while elevated relative to historical averages, have shown signs
of moderation as central banks implement calibrated interest rate adjustments.
These measures aim to balance price stability with economic growth, recognizing
the risks associated with overly restrictive monetary policy.

Productivity growth remains a key variable influencing long-term economic
prospects. Investments in digital infrastructure, workforce reskilling, and
technological innovation are increasingly viewed as necessary conditions for
sustainable expansion.

In conclusion, the economic outlook reflects a cautious optimism contingent upon
effective coordination between monetary and fiscal authorities. Ongoing monitoring
of key indicators and adaptive policy responses will be essential to navigating
uncertainty and fostering stable growth in the medium term.
""",
    },
    {
        "title": "Propaganda-Oriented Political Narrative",
        "url":   None,
        "text":  """
For too long, ordinary citizens have been betrayed by a corrupt political elite
that prioritizes its own power over the well-being of the nation. While
hardworking people struggle to make ends meet, insiders enrich themselves behind
closed doors, shielded from accountability. This injustice cannot be allowed to
continue.

Every failed policy, every broken promise, is the result of leaders who have
abandoned their duty. They exploit fear and division to distract the public from
their incompetence, while quietly undermining the values that once made this
country strong. The truth is clear: the system is rigged against the people.

Opposition voices will attempt to discredit this movement, labeling it extreme or
dangerous. But these attacks only confirm the message is resonating. When the
powerful feel threatened, they resort to smears and misinformation.

The choice is simple: either the nation continues down a path of decline, or the
people reclaim their future. Silence is complicity, and inaction is surrender.
""",
    },
    {
        "title": "Manipulative Health Misinformation Article",
        "url":   None,
        "text":  """
What if the cure to your chronic illness has been hidden from you all along?
Every day, millions suffer needlessly while powerful pharmaceutical companies
suppress simple, natural solutions that threaten their profits. Doctors won't
tell you this, but the truth is finally coming to light.

A growing number of insiders are exposing how easily preventable conditions are
deliberately kept alive through expensive medications. These drugs treat symptoms
rather than causes, ensuring lifelong dependency and continuous revenue streams.

The medical establishment wants you to believe that complex treatments are the
only answer. Those who speak out are often silenced, discredited, or labeled as
dangerous. It's time to stop blindly trusting institutions that have repeatedly
failed the public.
""",
    },
    {
        "title": "Balanced Opinion on Education Reform",
        "url":   None,
        "text":  """
Education reform has become a central topic in policy discussions, with advocates
arguing that existing systems are ill-equipped to meet the demands of a rapidly
changing world. Proposals often emphasize curriculum modernization, digital
learning tools, and enhanced teacher training as pathways to improved outcomes.

Supporters contend that reform is necessary to prepare students for evolving labor
markets. Integrating critical thinking and digital literacy may help students adapt
to future challenges. Additionally, investment in teacher development can strengthen
instructional quality.

Critics, however, raise legitimate concerns regarding implementation. Large-scale
reforms require significant financial resources, and poorly executed initiatives
risk exacerbating inequalities. Rural and underfunded schools may struggle to adopt
new technologies, widening the gap between communities.

Ultimately, education reform's success depends on inclusive planning, evidence-based
strategies, and sustained evaluation. By acknowledging both benefits and limitations,
stakeholders can work toward reforms that enhance quality while promoting equity.
""",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# FUSION ENGINE
# Weights match complete_pipeline.py / orchestrator.py FusionEngine.
# Key: weights are re-normalised at runtime based on which agents loaded
# successfully — broken/missing agents never contribute to the final score.
# ─────────────────────────────────────────────────────────────────────────────
BASE_WEIGHTS = {
    "fact_verification":  0.25,   # strongest signal — evidence-based NLI
    "propaganda":         0.20,   # strong signal — technique detection
    "source_credibility": 0.15,   # strong prior — outlet reputation
    "bias":               0.15,   # moderate signal
    "emotion":            0.13,   # moderate signal
    "ai_detection":       0.12,   # weakest signal — stylometric
}


def fuse_scores(
    component_credibility: dict,
    penalty: float,
    veto: bool,
) -> tuple[float, str]:
    """
    Weighted average of credibility scores (all 0-100, higher = more credible).
    Only agents that actually ran are included — weights re-normalised.
    Penalty multiplier applied after fusion.
    Veto caps final score at 25.
    """
    active = {k: v for k, v in BASE_WEIGHTS.items() if k in component_credibility}
    if not active:
        return 50.0, "MODERATE"

    total_w = sum(active.values())
    score   = sum(component_credibility[k] * active[k] for k in active) / total_w
    score   = min(100.0, max(0.0, score * penalty))

    if veto:
        score = min(score, 25.0)

    score = round(score, 2)

    if score >= 75:   level = "HIGH"
    elif score >= 55: level = "MODERATE"
    elif score >= 35: level = "LOW"
    else:             level = "VERY LOW"

    return score, level


# ─────────────────────────────────────────────────────────────────────────────
# INITIALIZE ALL AGENTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nInitializing agents...")
print("=" * 60)

agents = {}

# ── 1. Propaganda Agent ───────────────────────────────────────────────────────
# FIX F1: model_path= (not multilabel_model_path=)
try:
    from src.agents.propaganda_agent import PropagandaDetectionAgent
    _prop_path = PROJECT_ROOT / "models/propaganda/multilabel_propaganda_detector.pth"
    agents["propaganda"] = PropagandaDetectionAgent(model_path=_prop_path)
    print("✓ Propaganda Agent")
except Exception as e:
    print(f"✗ Propaganda Agent: {e}")

# ── 2. Bias Agent ─────────────────────────────────────────────────────────────
# FIX F2: BiasInferenceAgent not PoliticalBiasClassifier
try:
    from src.models.bias_classifier import BiasInferenceAgent
    from src.feature_engineering.bias_lexicons import BiasLexiconExtractor

    _lex      = BiasLexiconExtractor()
    _bias_path = PROJECT_ROOT / "models/bias/political_bias_classifier.pth"
    agents["bias"] = BiasInferenceAgent(
        model_path=_bias_path,
        lexicon_extractor=_lex,
    )
    print(f"✓ Bias Agent  (5-class, lex_dim={_lex.feature_dim()})")
except Exception as e:
    print(f"✗ Bias Agent: {e}")

# ── 3. Emotion Agent ──────────────────────────────────────────────────────────
# FIX F3: EmotionDetectionAgent (GoEmotions), VADER as fallback
try:
    from src.agents.emotion_agent import EmotionDetectionAgent
    agents["emotion"] = EmotionDetectionAgent()
    print("✓ Emotion Agent (GoEmotions RoBERTa)")
except Exception as e:
    print(f"✗ Emotion Agent (GoEmotions): {e}")
    try:
        from src.feature_engineering.emotion_features import EmotionFeatureExtractor
        agents["emotion_fallback"] = EmotionFeatureExtractor()
        print("  ↳ Fallback: VADER EmotionFeatureExtractor loaded")
    except Exception as e2:
        print(f"  ↳ VADER fallback also failed: {e2}")

# ── 4. AI Detection Agent ─────────────────────────────────────────────────────
# FIX F4: stylometric always loaded; Binoculars OOM → auto-fallback to stylometric
try:
    from src.agents.ai_detection_agent import AIDetectionAgent

    _ai_path = PROJECT_ROOT / "models/ai_content/ai_detector_research_v1.pt"
    if not _ai_path.exists():
        _ai_path = PROJECT_ROOT / "models/ai_content/ai_content_detector.pth"

    agents["ai_detection"] = AIDetectionAgent(
        model_path=_ai_path,
        use_binoculars=True,    # tries Binoculars first; falls back on OOM
    )
    print("✓ AI Detection Agent")
except Exception as e:
    print(f"✗ AI Detection Agent: {e}")

# ── 5. Fact Verification Agent ────────────────────────────────────────────────
# FIX F6: SPARQLWrapper installed above — should load now
# Uses DuckDuckGo + Wikipedia + Wikidata for evidence retrieval,
# then NLI (DeBERTa cross-encoder) to score each claim.
# max_claims=3, top_k_evidence=2 for speed (increase for production).
try:
    from src.agents.fact_verification_agent import FactVerificationAgent
    agents["fact_verification"] = FactVerificationAgent(
        max_claims=3,
        top_k_evidence=2,
        device=-1,              # -1 = CPU for NLI to save GPU VRAM
    )
    print("✓ Fact Verification Agent (NLI pipeline)")
except Exception as e:
    print(f"✗ Fact Verification Agent: {e}")
    print("  ↳ Run: pip install SPARQLWrapper rank-bm25 duckduckgo-search")
    print("         python -m spacy download en_core_web_sm")

# ── 6. Source Credibility Agent ───────────────────────────────────────────────
try:
    from src.agents.source_credibility_agent import SourceCredibilityAgent
    agents["source_credibility"] = SourceCredibilityAgent()
    print("✓ Source Credibility Agent (MBFC database)")
except Exception as e:
    print(f"✗ Source Credibility Agent: {e}")

print(f"\n{len(agents)} agent(s) ready: {list(agents.keys())}")

# ─────────────────────────────────────────────────────────────────────────────
# RUN PIPELINE
# ────────────────────────────────────────���────────────────────────────────────
print("\n" + "=" * 70)
print("RUNNING PIPELINE ON TEST ARTICLES")
print("=" * 70)

results = []

for article in test_articles:
    title = article["title"]
    text  = article["text"].strip()

    print(f"\n{'─' * 60}")
    print(f"📄  {title}")

    # component_credibility: only populated when agent actually runs successfully
    # → missing agents are excluded from fusion (weights re-normalised)
    component_credibility = {}
    raw_outputs           = {}
    penalty               = 1.0
    veto                  = False

    # ── 1. Propaganda ─────────────────────────────────────────────────────
    if "propaganda" in agents:
        try:
            prop     = agents["propaganda"].analyze(text)
            prop_raw = safe_float(prop.get("propaganda_score", 0))
            # Credibility = inverse of propaganda risk
            prop_cred = max(0.0, 100.0 - prop_raw)
            component_credibility["propaganda"] = prop_cred

            raw_outputs["propaganda"] = {
                "score":      round(prop_raw, 1),
                "techniques": [
                    t.get("technique", "")
                    for t in prop.get("techniques", [])[:3]
                ],
                "top_sentences": [
                    s.get("sentence", "")[:80]
                    for s in prop.get("top_flagged_sentences", [])[:2]
                ],
            }
            # Penalty: heavy propaganda → suppress final score
            if prop_raw > 55:
                penalty *= 0.88
                print(f"  [propaganda]  score={prop_raw:.1f}  cred={prop_cred:.1f}"
                      f"  ⚠ penalty ×0.88")
            else:
                print(f"  [propaganda]  score={prop_raw:.1f}  cred={prop_cred:.1f}")
        except Exception as e:
            print(f"  [propaganda]  ✗ {e}")

    # ── 2. Bias ───────────────────────────────────────────────────────────
    if "bias" in agents:
        try:
            bias      = agents["bias"].analyze(text)
            # BiasInferenceAgent returns credibility_score directly (0-100)
            bias_cred = safe_float(bias.get("credibility_score", 72.0))
            component_credibility["bias"] = bias_cred

            raw_outputs["bias"] = {
                "label":      bias.get("bias_label", "Unknown"),
                "confidence": round(safe_float(bias.get("bias_confidence", 0)), 3),
                "uncertain":  bias.get("is_uncertain", False),
                "outlet":     bias.get("outlet_prior_label"),
            }
            print(f"  [bias]        label={bias.get('bias_label','?')}"
                  f"  conf={raw_outputs['bias']['confidence']:.3f}"
                  f"  cred={bias_cred:.1f}"
                  + (f"  uncertain" if bias.get("is_uncertain") else ""))
        except Exception as e:
            print(f"  [bias]        ✗ {e}")

    # ── 3. Emotion ────────────────────────────────────────────────────────
    emo_done = False
    if "emotion" in agents:
        try:
            emo       = agents["emotion"].analyze(text)
            manip     = emo.get("manipulation", {})
            manip_raw = safe_float(manip.get("score", 0))
            emo_cred  = max(0.0, 100.0 - manip_raw)
            component_credibility["emotion"] = emo_cred

            raw_outputs["emotion"] = {
                "manipulation_score": round(manip_raw, 1),
                "is_manipulative":    manip.get("is_manipulative", False),
                "top_emotions":       manip.get("top_emotions", [])[:3],
                "model":              manip.get("model", "unknown"),
            }
            if manip_raw > 65:
                penalty *= 0.92
                print(f"  [emotion]     manipulation={manip_raw:.1f}"
                      f"  cred={emo_cred:.1f}"
                      f"  [{manip.get('model','?')}]  ⚠ penalty ×0.92")
            else:
                print(f"  [emotion]     manipulation={manip_raw:.1f}"
                      f"  cred={emo_cred:.1f}"
                      f"  [{manip.get('model','?')}]")
            emo_done = True
        except Exception as e:
            print(f"  [emotion]     ✗ GoEmotions: {e}")

    # VADER fallback
    if not emo_done and "emotion_fallback" in agents:
        try:
            feat      = agents["emotion_fallback"].extract_emotion_features(text)
            manip_raw = safe_float(feat.get("manipulation_score", 0))
            emo_cred  = max(0.0, 100.0 - manip_raw)
            component_credibility["emotion"] = emo_cred
            print(f"  [emotion]     manipulation={manip_raw:.1f}"
                  f"  cred={emo_cred:.1f}  [vader_fallback]")
        except Exception as e:
            print(f"  [emotion]     ✗ VADER fallback: {e}")

    # ── 4. AI Detection ─────────────────────────���─────────────────────────
    # FIX F4: Binoculars OOM → auto-switches to stylometric in agent itself
    if "ai_detection" in agents:
        try:
            ai     = agents["ai_detection"].analyze(text)
            ai_raw = safe_float(ai.get("ai_score", 0))   # 0-100, higher = more AI
            # AI content partially reduces credibility (max -30 pts at ai_score=100)
            ai_cred = max(0.0, 100.0 - ai_raw * 0.30)
            component_credibility["ai_detection"] = ai_cred

            raw_outputs["ai_detection"] = {
                "ai_score":     round(ai_raw, 1),
                "predicted":    ai.get("predicted_source", "Unknown"),
                "is_uncertain": ai.get("is_uncertain", False),
                "backend":      ai.get("backend", "unknown"),
            }
            print(f"  [ai_detect]   ai_score={ai_raw:.1f}"
                  f"  predicted={ai.get('predicted_source','?')}"
                  f"  cred={ai_cred:.1f}"
                  f"  [{ai.get('backend','?')}]")
        except Exception as e:
            print(f"  [ai_detect]   ✗ {e}")

    # ── 5. Fact Verification ──────────────────────────────────────────────
    # Decomposes article → claims → retrieves evidence → NLI verdict
    # Veto: ≥50% claims REFUTED at >60% confidence → caps final score at 25
    if "fact_verification" in agents:
        try:
            print(f"  [fact_check]  Running NLI pipeline (30-90s)...")
            fc = agents["fact_verification"].analyze(text)

            # Handle both FactCheckResult object and plain dict
            if hasattr(fc, "to_dict"):
                fc = fc.to_dict()

            fc_cred    = safe_float(
                fc.get("credibility_score",
                fc.get("score", 50.0))
            )
            fc_verdict  = fc.get("verdict",         "NOT_ENOUGH_INFO")
            fc_veto     = bool(fc.get("veto_triggered", False))
            fc_claims   = int(fc.get("num_claims_checked",
                               fc.get("claims_checked", 0)))
            fc_explain  = str(fc.get("explanation",
                               fc.get("summary", "")))

            component_credibility["fact_verification"] = fc_cred
            raw_outputs["fact_verification"] = {
                "credibility_score": round(fc_cred, 1),
                "verdict":           fc_verdict,
                "veto_triggered":    fc_veto,
                "num_claims":        fc_claims,
                "explanation":       (fc_explain[:120] + "…"
                                      if len(fc_explain) > 120
                                      else fc_explain),
            }

            if fc_veto:
                veto = True

            print(f"  [fact_check]  verdict={fc_verdict}"
                  f"  claims={fc_claims}"
                  f"  cred={fc_cred:.1f}"
                  + ("  🚨 VETO" if fc_veto else ""))
            if fc_explain:
                print(f"               ↳ {fc_explain[:100]}")

        except Exception as e:
            print(f"  [fact_check]  ✗ {e}")
            # Do NOT add to component_credibility — excluded from fusion

    # ── 6. Source Credibility ─────────────────────────────────────────────
    # FIX F5: pass url= not article text
    # Test articles have no URL → returns UNKNOWN/65 (neutral, correct)
    # In production: agents["source_credibility"].analyze(url=article["url"])
    if "source_credibility" in agents:
        try:
            article_url = article.get("url")   # None for test articles
            src         = agents["source_credibility"].analyze(url=article_url)
            src_cred    = safe_float(src.get("credibility_score", 65.0))
            component_credibility["source_credibility"] = src_cred

            raw_outputs["source_credibility"] = {
                "domain": src.get("domain") or "None (no URL provided)",
                "tier":   src.get("credibility_tier", "UNKNOWN"),
                "score":  round(src_cred, 1),
            }

            # Trusted outlet overrides veto (e.g. Reuters article that failed NLI)
            flags = src.get("orchestrator_flags", {})
            if flags.get("veto_override", False) and veto:
                veto = False
                print(f"  [source]      domain={src.get('domain','?')}"
                      f"  tier={src.get('credibility_tier','?')}"
                      f"  cred={src_cred:.1f}  ✓ veto overridden (trusted outlet)")
            else:
                print(f"  [source]      domain={src.get('domain') or 'None'}"
                      f"  tier={src.get('credibility_tier','?')}"
                      f"  cred={src_cred:.1f}")
        except Exception as e:
            print(f"  [source]      ✗ {e}")

    # ── Fusion ────────────────────────────────────────────────────────────
    credibility, level = fuse_scores(component_credibility, penalty, veto)

    colour = {
        "HIGH":     "🟢",
        "MODERATE": "🟡",
        "LOW":      "🟠",
        "VERY LOW": "🔴",
    }.get(level, "⚪")

    active_agents = list(component_credibility.keys())
    print(f"\n  {colour} CREDIBILITY: {credibility:.1f}/100  [{level}]"
          + ("  🚨 VETO APPLIED" if veto else "")
          + (f"  (penalty={penalty:.3f})" if penalty < 1.0 else "")
          + f"  [{len(active_agents)} agents: {', '.join(active_agents)}]")

    results.append({
        "title":              title,
        "credibility_score":  credibility,
        "credibility_level":  level,
        "veto_applied":       veto,
        "penalty":            round(penalty, 3),
        "agents_used":        len(active_agents),
        # Component credibility (0-100 each, higher = more credible)
        "cred_fact_check":    round(component_credibility.get("fact_verification",  -1), 1),
        "cred_propaganda":    round(component_credibility.get("propaganda",         -1), 1),
        "cred_source":        round(component_credibility.get("source_credibility", -1), 1),
        "cred_bias":          round(component_credibility.get("bias",               -1), 1),
        "cred_emotion":       round(component_credibility.get("emotion",            -1), 1),
        "cred_ai":            round(component_credibility.get("ai_detection",       -1), 1),
        # Raw outputs for display
        "bias_label":         raw_outputs.get("bias",             {}).get("label",   "N/A"),
        "bias_confidence":    raw_outputs.get("bias",             {}).get("confidence", 0),
        "fact_verdict":       raw_outputs.get("fact_verification",{}).get("verdict", "N/A"),
        "fact_explanation":   raw_outputs.get("fact_verification",{}).get("explanation", ""),
        "propaganda_score":   raw_outputs.get("propaganda",       {}).get("score",   0.0),
        "ai_score":           raw_outputs.get("ai_detection",     {}).get("ai_score",0.0),
        "ai_backend":         raw_outputs.get("ai_detection",     {}).get("backend", "N/A"),
        "manipulation_score": raw_outputs.get("emotion",          {}).get("manipulation_score", 0.0),
    })

# ─────────────────────────────────────────────────────────────────────────────
# RESULTS TABLE
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame(results)

display_cols = [
    "title",
    "credibility_score", "credibility_level",
    "cred_fact_check", "cred_propaganda",
    "cred_bias", "cred_emotion", "cred_ai",
    "bias_label", "fact_verdict",
]

print("\n" + "=" * 70)
print("FINAL PIPELINE RESULTS")
print("=" * 70)
pd.set_option("display.max_colwidth", 38)
pd.set_option("display.width", 220)
print(df[display_cols].to_string(index=False))

# Per-article breakdown
print("\n" + "─" * 70)
print("DETAILED BREAKDOWN")
print("─" * 70)
for _, row in df.iterrows():
    emoji = {"HIGH":"🟢","MODERATE":"🟡","LOW":"🟠","VERY LOW":"🔴"}.get(
        row["credibility_level"], "⚪"
    )
    print(f"\n{emoji} {row['title']}")
    print(f"   Final Score  : {row['credibility_score']:.1f}/100  [{row['credibility_level']}]"
          + ("  🚨 VETO" if row["veto_applied"] else "")
          + (f"  penalty={row['penalty']}" if row["penalty"] < 1.0 else ""))
    print(f"   Propaganda   : {row['cred_propaganda']:.1f}  (risk={row['propaganda_score']:.1f})")
    print(f"   Bias         : {row['cred_bias']:.1f}  ({row['bias_label']}  conf={row['bias_confidence']:.3f})")
    print(f"   Emotion      : {row['cred_emotion']:.1f}  (manipulation={row['manipulation_score']:.1f})")
    print(f"   AI Detection : {row['cred_ai']:.1f}  (ai_score={row['ai_score']:.1f}  backend={row['ai_backend']})")
    if row["cred_fact_check"] >= 0:
        print(f"   Fact Check   : {row['cred_fact_check']:.1f}  (verdict={row['fact_verdict']})")
        if row["fact_explanation"]:
            print(f"   Explanation  : {row['fact_explanation'][:100]}")
    print(f"   Source       : {row['cred_source']:.1f}  (no URL for test articles)")

# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

if not df.empty:
    fig, axes = plt.subplots(1, 2, figsize=(20, 7))
    short_titles = [t[:32] + "…" if len(t) > 32 else t for t in df["title"]]

    # ── Left: Credibility bar chart ───────────────────────────────────────
    bar_colors = []
    for s in df["credibility_score"]:
        if s >= 75:   bar_colors.append("#2ecc71")
        elif s >= 55: bar_colors.append("#f1c40f")
        elif s >= 35: bar_colors.append("#e67e22")
        else:         bar_colors.append("#e74c3c")

    bars = axes[0].barh(
        short_titles, df["credibility_score"],
        color=bar_colors, edgecolor="white", height=0.6,
    )
    axes[0].axvline(75, linestyle="--", color="#2ecc71", alpha=0.8, label="HIGH (75)")
    axes[0].axvline(55, linestyle="--", color="#f1c40f", alpha=0.8, label="MODERATE (55)")
    axes[0].axvline(35, linestyle="--", color="#e74c3c", alpha=0.8, label="LOW (35)")

    for bar, score, veto_flag in zip(bars, df["credibility_score"], df["veto_applied"]):
        label = f"{score:.1f}" + ("  🚨" if veto_flag else "")
        axes[0].text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            label, va="center", fontsize=9, fontweight="bold",
        )

    axes[0].set_xlim(0, 115)
    axes[0].set_title("Credibility Score by Article", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Credibility Score (0–100)")
    axes[0].legend(fontsize=8)
    axes[0].invert_yaxis()

    # ── Right: 6-component heatmap ────────────────────────────────────────
    # FIX F8: Use RdYlGn (green=credible) with -1 masked as grey
    heatmap_cols   = ["cred_fact_check","cred_propaganda","cred_bias",
                      "cred_emotion","cred_ai","cred_source"]
    col_labels     = ["Fact Check","Propaganda","Bias",
                      "Emotion","AI Detect","Source"]

    hm_df          = df.set_index("title")[heatmap_cols].copy()
    hm_df.index    = short_titles
    hm_df.columns  = col_labels
    # Replace -1 (agent didn't run) with NaN so it renders as grey
    hm_df          = hm_df.replace(-1, float("nan"))

    sns.heatmap(
        hm_df,
        annot=True, fmt=".0f",
        cmap="RdYlGn",          # green=credible, red=not credible
        vmin=0, vmax=100,
        ax=axes[1],
        linewidths=0.5,
        cbar_kws={"label": "Credibility  (0 = bad   →   100 = good)"},
    )
    axes[1].set_title(
        "Component Credibility Scores\n(grey = agent did not run)",
        fontsize=13, fontweight="bold",
    )
    axes[1].set_xticklabels(col_labels, rotation=20, ha="right")
    axes[1].set_yticklabels(axes[1].get_yticklabels(), rotation=0, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pipeline_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n✅ Saved: {OUTPUT_DIR}/pipeline_results.png")

# ─────────────────────────────────────────────────────────────────────────────
# SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_DIR / "complete_pipeline_results.csv", index=False)

with open(OUTPUT_DIR / "complete_pipeline_results.json", "w") as f:
    json.dump(to_native(results), f, indent=2)

print(f"\n✓ Results saved:")
print(f"  CSV  → {OUTPUT_DIR}/complete_pipeline_results.csv")
print(f"  JSON → {OUTPUT_DIR}/complete_pipeline_results.json")

# ─────────────────────────────────────────────────────────────────────────────
# EXPECTED SCORE RANGES  (FIX F9: updated for 6-agent fusion)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("EXPECTED SCORE RANGES  (fact-check agent included)")
print("=" * 70)

expected = {
    "Neutral Public Policy Analysis":             ("HIGH",     75, 92),
    "Emotionally Charged Climate Commentary":     ("MODERATE", 48, 70),
    "AI-Structured Economic Outlook":             ("MODERATE", 52, 72),
    "Propaganda-Oriented Political Narrative":    ("LOW",      25, 50),
    "Manipulative Health Misinformation Article": ("VERY LOW", 10, 40),
    "Balanced Opinion on Education Reform":       ("HIGH",     70, 90),
}

all_pass = True
print(f"  {'Article':<48} {'Got':>6}  {'Level':<10}  Expected")
print("  " + "─" * 82)
for row in results:
    t = row["title"]
    if t not in expected:
        continue
    exp_level, lo, hi = expected[t]
    got_score = row["credibility_score"]
    got_level = row["credibility_level"]
    in_range  = lo <= got_score <= hi
    ok        = "✓" if in_range else "⚠"
    if not in_range:
        all_pass = False
    tags = ""
    if row.get("veto_applied"):
        tags += "  🚨VETO"
    if row.get("penalty", 1.0) < 1.0:
        tags += f"  ×{row['penalty']}"
    print(f"  {ok} {t:<47} {got_score:>5.1f}  {got_level:<10}  "
          f"{lo}–{hi} [{exp_level}]{tags}")

n_agents_active = len([k for k in agents])
print(f"\nAgents active: {n_agents_active}/6  "
      f"({', '.join(agents.keys())})")
print(
    "\n✅ All scores in expected range"
    if all_pass else
    "⚠  Some outside expected range — check agent outputs above for root cause"
)