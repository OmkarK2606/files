"""
MisinfoGuard – Fact Verification Agent
=======================================
Location : src/agents/fact_verification_agent.py

Replaces  : src/models/bert_classifier.py  (BERT fake news classifier)
Slot in   : orchestrator.py  "fake_news"  key  (30 % fusion weight)

3-Stage Pipeline:
  Stage 1 → Claim Decomposition   (spaCy dependency parsing + NER)
  Stage 2 → Evidence Retrieval    (DuckDuckGo + Wikipedia + Wikidata + DBpedia)
  Stage 3 → NLI Verdict Engine    (cross-encoder/nli-deberta-v3-base  ← best open-source NLI model)

URL scraping:
  Supports HTTP article URLs via newspaper3k + trafilatura (both tried, best result kept).
"""

from __future__ import annotations

import re
import time
import logging
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

import requests
import spacy
from SPARQLWrapper import SPARQLWrapper, JSON
from transformers import pipeline as hf_pipeline
from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────

class Verdict(str, Enum):
    SUPPORTS        = "SUPPORTS"
    REFUTES         = "REFUTES"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"
    CONFLICTING     = "CONFLICTING"


@dataclass
class Claim:
    text: str
    subject: str = ""
    claim_id: str = ""

    def __post_init__(self):
        if not self.claim_id:
            self.claim_id = hashlib.md5(self.text.encode()).hexdigest()[:8]


@dataclass
class Evidence:
    text: str
    source_url: str
    source_type: str   # "web" | "wikidata" | "dbpedia" | "wikipedia"
    relevance_score: float = 0.0


@dataclass
class ClaimVerdict:
    claim: Claim
    verdict: Verdict
    confidence: float
    supporting_evidence: list[Evidence] = field(default_factory=list)
    refuting_evidence:   list[Evidence] = field(default_factory=list)
    explanation: str = ""


@dataclass
class FactCheckResult:
    """
    Drop-in replacement for BERTFakeNewsClassifier output.

    credibility_score : 0–100  (higher = more credible)
    fusion_weight     : 0.30   (replaces fake_news slot in FusionEngine)

    The .fake_news_score property keeps backwards-compat with any
    orchestrator / fusion code that still reads that key.
    """
    credibility_score:  float
    fusion_weight:      float             = 0.30
    verdict_summary:    Verdict           = Verdict.NOT_ENOUGH_INFO
    claim_verdicts:     list[ClaimVerdict]= field(default_factory=list)
    veto_triggered:     bool              = False
    explanation:        str               = ""
    num_claims_checked: int               = 0

    # ── backwards-compat shim ─────────────────────────────────────────────
    @property
    def fake_news_score(self) -> float:
        return self.credibility_score

    def to_dict(self) -> dict:
        return {
            "credibility_score":  self.credibility_score,
            "verdict":            self.verdict_summary.value,
            "veto_triggered":     self.veto_triggered,
            "num_claims_checked": self.num_claims_checked,
            "explanation":        self.explanation,
            "claim_verdicts": [
                {
                    "claim":              cv.claim.text,
                    "verdict":            cv.verdict.value,
                    "confidence":         round(cv.confidence, 4),
                    "explanation":        cv.explanation,
                    "supporting_sources": [e.source_url for e in cv.supporting_evidence],
                    "refuting_sources":   [e.source_url for e in cv.refuting_evidence],
                }
                for cv in self.claim_verdicts
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# URL → Article Text Extractor
# ─────────────────────────────────────────────────────────────────────────────

class ArticleScraper:
    """
    Tries newspaper3k first (best for major outlets),
    falls back to trafilatura (better for paywalled / non-standard pages).
    """

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    @staticmethod
    def scrape(url: str) -> tuple[str, str, str]:
        """
        Returns (title, text, source_url).
        Raises ValueError if extraction fails or text is too short.
        """
        title, text = "", ""

        # ── Method 1: newspaper3k ─────────────────────────────────────────
        try:
            from newspaper import Article
            art = Article(url)
            art.download()
            art.parse()
            title = art.title or ""
            text  = art.text  or ""
        except Exception as e:
            logger.warning(f"newspaper3k failed: {e}")

        # ── Method 2: trafilatura (fallback or supplement) ────────────────
        if len(text.split()) < 80:
            try:
                import trafilatura
                downloaded = trafilatura.fetch_url(url)
                if downloaded:
                    extracted = trafilatura.extract(
                        downloaded,
                        include_comments=False,
                        include_tables=False,
                        no_fallback=False,
                    )
                    if extracted and len(extracted.split()) > len(text.split()):
                        text = extracted
            except Exception as e:
                logger.warning(f"trafilatura failed: {e}")

        # ── Method 3: raw requests + BeautifulSoup (last resort) ─────────
        if len(text.split()) < 80:
            try:
                from bs4 import BeautifulSoup
                resp = requests.get(url, headers=ArticleScraper.HEADERS, timeout=10)
                soup = BeautifulSoup(resp.text, "lxml")
                for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                    tag.decompose()
                paragraphs = soup.find_all("p")
                text = " ".join(p.get_text(separator=" ") for p in paragraphs)
                if not title:
                    h1 = soup.find("h1")
                    title = h1.get_text() if h1 else ""
            except Exception as e:
                logger.warning(f"BeautifulSoup fallback failed: {e}")

        text = text.strip()
        if len(text.split()) < 50:
            raise ValueError(
                f"Could not extract enough text from URL (got {len(text.split())} words). "
                "The page may be paywalled, JavaScript-rendered, or bot-protected."
            )

        logger.info(f"Scraped {len(text.split())} words from {url}")
        return title.strip(), text, url


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 – Claim Decomposition
# ─────────────────────────────────────────────────────────────────────────────

class ClaimDecomposer:
    """
    Extracts atomic, checkable factual claims using:
      - spaCy dependency parsing + NER (subject extraction)
      - Regex claim-worthiness heuristics

    Research basis: Thorne & Vlachos (2018) FEVER task.
    """

    _PAT = re.compile(
        r'\b(is|are|was|were|has|have|had|said|claimed|announced|reported|stated|'
        r'confirmed|denied|killed|arrested|elected|appointed|resigned|fired|'
        r'increased|decreased|rose|fell|dropped|surged|plummeted|launched|signed|'
        r'passed|rejected|approved|banned|sentenced|convicted|acquitted)\b|'
        r'\b(\d{1,4}(?:[,\.]\d+)*)\b|'
        r'\b(percent|%|million|billion|trillion|according to|study shows|'
        r'research finds|data shows|survey found|report says|officials say)\b',
        re.IGNORECASE
    )

    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy en_core_web_sm not found – using regex sentence splitter.")
            self.nlp = None

    def decompose(self, text: str, max_claims: int = 10) -> list[Claim]:
        sents  = self._sentences(text)
        claims = []
        for s in sents:
            if self._checkable(s):
                claims.append(Claim(text=s.strip(), subject=self._subject(s)))
            if len(claims) >= max_claims:
                break
        logger.info(f"[Decomposer] {len(claims)} claims extracted from {len(sents)} sentences")
        return claims

    def _sentences(self, text: str) -> list[str]:
        if self.nlp:
            return [s.text.strip() for s in self.nlp(text[:60000]).sents
                    if len(s.text.strip()) > 20]
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 20]

    def _checkable(self, s: str) -> bool:
        return len(s.split()) >= 6 and not s.endswith("?") and bool(self._PAT.search(s))

    def _subject(self, s: str) -> str:
        if not self.nlp:
            return ""
        doc = self.nlp(s)
        for ent in doc.ents:
            if ent.label_ in {"PERSON", "ORG", "GPE", "EVENT", "PRODUCT", "LAW", "NORP"}:
                return ent.text
        for tok in doc:
            if tok.dep_ in ("nsubj", "nsubjpass") and tok.pos_ in ("NOUN", "PROPN"):
                return tok.text
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 – Evidence Retrieval  (RAG + Knowledge Graph)
# ─────────────────────────────────────────────────────────────────────────────

class EvidenceRetriever:
    """
    4 evidence sources per claim:
      A. DuckDuckGo web search   – live, no API key
      B. Wikipedia REST API      – structured summaries
      C. Wikidata SPARQL         – KG triples
      D. DBpedia SPARQL          – RDF abstracts

    Research basis: Lewis et al. (2020) RAG; Vrandečić & Krötzsch (2014) Wikidata.
    """

    WIKIDATA = "https://query.wikidata.org/sparql"
    DBPEDIA  = "https://dbpedia.org/sparql"
    WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"

    def __init__(self, web_n: int = 5, kg_n: int = 3):
        self.web_n = web_n
        self.kg_n  = kg_n

    def retrieve(self, claim: Claim) -> list[Evidence]:
        ev: list[Evidence] = []
        ev.extend(self._web(claim.text))
        if claim.subject:
            ev.extend(self._wikipedia(claim.subject))
            ev.extend(self._wikidata(claim.subject))
            ev.extend(self._dbpedia(claim.subject))
        logger.info(f"[Retriever] {len(ev)} passages for '{claim.text[:60]}...'")
        return ev

    # ── A: DuckDuckGo ─────────────────────────────────────────────────────
    def _web(self, query: str) -> list[Evidence]:
        out = []
        try:
            with DDGS() as d:
                for r in d.text(query, max_results=self.web_n):
                    if r.get("body"):
                        out.append(Evidence(r["body"], r.get("href", ""), "web"))
        except Exception as e:
            logger.warning(f"DuckDuckGo: {e}")
        return out

    # ── B: Wikipedia ──────────────────────────────────────────────────────
    def _wikipedia(self, subject: str) -> list[Evidence]:
        out = []
        try:
            url  = self.WIKI_API.format(subject.replace(" ", "_"))
            resp = requests.get(url, timeout=6,
                                headers={"User-Agent": "MisinfoGuard/1.0 (research)"})
            if resp.status_code == 200:
                data = resp.json()
                txt  = data.get("extract", "")
                page = data.get("content_urls", {}).get("desktop", {}).get("page", url)
                if txt:
                    out.append(Evidence(txt, page, "wikipedia"))
        except Exception as e:
            logger.warning(f"Wikipedia: {e}")
        return out

    # ── C: Wikidata SPARQL ────────────────────────────────────────────────
    def _wikidata(self, subject: str) -> list[Evidence]:
        out = []
        sp  = SPARQLWrapper(self.WIKIDATA)
        sp.addCustomHttpHeader("User-Agent", "MisinfoGuard/1.0")
        sp.setTimeout(8)
        sp.setReturnFormat(JSON)
        sp.setQuery(f"""
        SELECT ?propLabel ?valueLabel WHERE {{
          ?item rdfs:label "{subject}"@en ; ?prop ?value .
          ?wdProp wikibase:directClaim ?prop ;
                  rdfs:label ?propLabel FILTER(lang(?propLabel)="en") .
          ?value rdfs:label ?valueLabel FILTER(lang(?valueLabel)="en") .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT {self.kg_n * 5}
        """)
        try:
            rows = sp.query().convert()["results"]["bindings"]
            triples = [
                f"{subject}: {r['propLabel']['value']} = {r['valueLabel']['value']}"
                for r in rows if r.get("propLabel") and r.get("valueLabel")
            ]
            if triples:
                out.append(Evidence(
                    " | ".join(triples[:self.kg_n * 3]),
                    f"https://www.wikidata.org/wiki/Special:Search/{subject.replace(' ', '_')}",
                    "wikidata"
                ))
        except Exception as e:
            logger.warning(f"Wikidata: {e}")
        return out

    # ── D: DBpedia SPARQL ─────────────────────────────────────────────────
    def _dbpedia(self, subject: str) -> list[Evidence]:
        out = []
        res = subject.replace(" ", "_")
        sp  = SPARQLWrapper(self.DBPEDIA)
        sp.addCustomHttpHeader("User-Agent", "MisinfoGuard/1.0")
        sp.setTimeout(8)
        sp.setReturnFormat(JSON)
        sp.setQuery(f"""
        SELECT ?abstract WHERE {{
          <http://dbpedia.org/resource/{res}> dbo:abstract ?abstract .
          FILTER (lang(?abstract)='en')
        }} LIMIT 1
        """)
        try:
            rows = sp.query().convert()["results"]["bindings"]
            for r in rows:
                txt = r.get("abstract", {}).get("value", "")
                if txt:
                    out.append(Evidence(txt[:1500],
                                        f"https://dbpedia.org/resource/{res}", "dbpedia"))
        except Exception as e:
            logger.warning(f"DBpedia: {e}")
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 – NLI Verdict Engine
# ─────────────────────────────────────────────────────────────────────────────

class NLIVerdictEngine:
    """
    Best open-source NLI cross-encoder:
        cross-encoder/nli-deberta-v3-base
    Trained on SNLI + MultiNLI + FEVER-NLI.
    ~750 MB, downloads automatically on first use.

    BM25 pre-ranking (rank_bm25) filters evidence before expensive NLI.

    Research basis: He et al. (2021) DeBERTa-v3; Thorne et al. (2018) FEVER.
    """

    def __init__(self,
                 model: str = "cross-encoder/nli-deberta-v3-base",
                 top_k: int = 5,
                 device: int = 0):
        logger.info(f"[NLI] Loading {model}  device={device}")
        self.clf   = hf_pipeline(
            "zero-shot-classification",
            model=model,
            device=device          # 0 = first GPU, -1 = CPU
        )
        self.top_k = top_k

    def score_claim(self, claim: Claim, evidence: list[Evidence]) -> ClaimVerdict:
        if not evidence:
            return ClaimVerdict(claim, Verdict.NOT_ENOUGH_INFO, 0.0,
                                explanation="No evidence retrieved for this claim.")

        ranked  = self._bm25_rank(claim.text, evidence)[:self.top_k]
        sup_sc, ref_sc, sup_ev, ref_ev = [], [], [], []

        for ev in ranked:
            sc = self._nli(claim.text, ev.text)
            ev.relevance_score = sc["entailment"]
            if sc["entailment"] > sc["contradiction"]:
                sup_sc.append(sc["entailment"]); sup_ev.append(ev)
            elif sc["contradiction"] > sc["entailment"]:
                ref_sc.append(sc["contradiction"]); ref_ev.append(ev)

        avg_sup = sum(sup_sc) / len(sup_sc) if sup_sc else 0.0
        avg_ref = sum(ref_sc) / len(ref_sc) if ref_sc else 0.0

        if avg_sup > 0.3 and avg_ref > 0.3:
            verdict, conf = Verdict.CONFLICTING,     abs(avg_sup - avg_ref)
        elif avg_sup >= avg_ref and avg_sup > 0.3:
            verdict, conf = Verdict.SUPPORTS,        avg_sup
        elif avg_ref > avg_sup and avg_ref > 0.3:
            verdict, conf = Verdict.REFUTES,         avg_ref
        else:
            verdict, conf = Verdict.NOT_ENOUGH_INFO, max(avg_sup, avg_ref)

        exp_map = {
            Verdict.SUPPORTS:        f"{len(sup_ev)} source(s) support this claim (conf={avg_sup:.2f}).",
            Verdict.REFUTES:         f"{len(ref_ev)} source(s) contradict this claim (conf={avg_ref:.2f}).",
            Verdict.CONFLICTING:     f"Conflicting: {len(sup_ev)} support ({avg_sup:.2f}), {len(ref_ev)} refute ({avg_ref:.2f}).",
            Verdict.NOT_ENOUGH_INFO: "Insufficient evidence found to verify this claim.",
        }
        return ClaimVerdict(claim, verdict, conf, sup_ev, ref_ev, exp_map[verdict])

    def _nli(self, claim: str, evidence: str) -> dict[str, float]:
        try:
            r = self.clf(
                sequences=evidence[:512],
                candidate_labels=["entailment", "contradiction", "neutral"],
                hypothesis_template="The following claim is true: {}",
                multi_label=False,
                hypothesis=claim[:256],
            )
            return dict(zip(r["labels"], r["scores"]))
        except Exception as e:
            logger.warning(f"NLI inference error: {e}")
            return {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}

    @staticmethod
    def _bm25_rank(query: str, evidence: list[Evidence]) -> list[Evidence]:
        try:
            from rank_bm25 import BM25Okapi
            corpus = [e.text.lower().split() for e in evidence]
            scores = BM25Okapi(corpus).get_scores(query.lower().split())
            return [e for e, _ in sorted(zip(evidence, scores),
                                          key=lambda x: x[1], reverse=True)]
        except ImportError:
            return evidence


# ─────────────────────────────────────────────────────────────────────────────
# Main Agent – orchestrates all 3 stages
# ─────────────────────────────────────────────────────────────────────────────

class FactVerificationAgent:
    """
    Public interface.  Two entry points:

        agent.analyze(text)        → FactCheckResult
        agent.analyze_url(url)     → FactCheckResult   (scrapes then analyzes)

    Veto logic:
        ≥ 50 % of claims REFUTED at avg confidence > 0.6
        → veto_triggered = True
        → FusionEngine caps final score at 25 / 100
    """

    def __init__(self,
                 max_claims:    int = 10,
                 top_k_evidence:int = 5,
                 device:        int = 0):
        self.decomposer = ClaimDecomposer()
        self.retriever  = EvidenceRetriever()
        self.nli        = NLIVerdictEngine(top_k=top_k_evidence, device=device)
        self.max_claims = max_claims
        self.scraper    = ArticleScraper()

    # ── URL entry point ───────────────────────────────────────────────────
    def analyze_url(self, url: str) -> tuple[str, str, FactCheckResult]:
        """
        Scrapes the article at `url`, then runs full fact-check.
        Returns (title, article_text, FactCheckResult).
        """
        title, text, _ = ArticleScraper.scrape(url)
        result = self.analyze(text)
        return title, text, result

    # ── Text entry point ──────────────────────────────────────────────────
    def analyze(self, article_text: str) -> FactCheckResult:
        t0     = time.time()
        claims = self.decomposer.decompose(article_text, self.max_claims)

        if not claims:
            return FactCheckResult(
                credibility_score=50.0,
                explanation="No verifiable factual claims detected – score held neutral.",
            )

        verdicts: list[ClaimVerdict] = []
        for claim in claims:
            ev = self.retriever.retrieve(claim)
            verdicts.append(self.nli.score_claim(claim, ev))

        score, summary, veto, explanation = self._aggregate(verdicts)
        logger.info(
            f"[FactVerificationAgent] {time.time()-t0:.1f}s | "
            f"score={score} | verdict={summary.value} | veto={veto}"
        )
        return FactCheckResult(
            credibility_score   = score,
            verdict_summary     = summary,
            claim_verdicts      = verdicts,
            veto_triggered      = veto,
            explanation         = explanation,
            num_claims_checked  = len(verdicts),
        )

    # ── Aggregation ───────────────────────────────────────────────────────
    @staticmethod
    def _aggregate(verdicts: list[ClaimVerdict]
                   ) -> tuple[float, Verdict, bool, str]:
        counts = Counter(cv.verdict for cv in verdicts)
        n      = len(verdicts)
        avg_c  = sum(cv.confidence for cv in verdicts) / n

        n_sup = counts[Verdict.SUPPORTS]
        n_ref = counts[Verdict.REFUTES]
        n_con = counts[Verdict.CONFLICTING]
        r_sup = n_sup / n
        r_ref = n_ref / n

        veto = (r_ref >= 0.5 and avg_c > 0.6)

        if veto:
            sc  = max(0.0, 20.0 - (r_ref - 0.5) * 40)
            sm  = Verdict.REFUTES
            exp = (f"⛔ VETO TRIGGERED: {n_ref}/{n} claims refuted at high confidence. "
                   f"Credibility hard-capped at {sc:.0f}/100.")
        elif r_sup >= 0.75:
            sc  = 85 + r_sup * 15
            sm  = Verdict.SUPPORTS
            exp = f"✅ {n_sup}/{n} claims verified by multiple sources. High credibility."
        elif r_sup >= 0.5:
            sc  = 65 + r_sup * 20
            sm  = Verdict.SUPPORTS
            exp = f"✅ Majority of claims ({n_sup}/{n}) supported. Moderate-high credibility."
        elif n_con > 0 or (n_sup > 0 and n_ref > 0):
            sc  = 40 + (r_sup - r_ref) * 24
            sm  = Verdict.CONFLICTING
            exp = (f"⚠️ Mixed evidence: {n_sup} supported, {n_ref} refuted, "
                   f"{n_con} conflicting among {n} claims.")
        elif r_ref >= 0.25:
            sc  = max(20.0, 40.0 - r_ref * 60)
            sm  = Verdict.REFUTES
            exp = f"❌ {n_ref}/{n} claims contradicted by retrieved evidence."
        else:
            sc  = 50.0
            sm  = Verdict.NOT_ENOUGH_INFO
            nei = counts[Verdict.NOT_ENOUGH_INFO]
            exp = f"ℹ️ Insufficient evidence for {nei}/{n} claims. Score held neutral."

        return round(min(100.0, max(0.0, sc)), 2), sm, veto, exp
