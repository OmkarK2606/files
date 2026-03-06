# src/agents/source_credibility_agent.py
"""
Source Credibility Agent — Improvement #1
==========================================
WHY: Outlet reputation is the single strongest prior in misinformation research.
     A Reuters article and an InfoWars article with identical text should start
     at radically different credibility priors. Without this, content-only agents
     must carry the entire burden.

SIGNALS (in descending reliability order):
  1. MBFC (Media Bias/Fact Check) database  — ~4,000 outlets rated 1–5
  2. Trusted TLD (.gov, .edu, .ac.uk, etc.) — institutional credibility
  3. Known disinfo URL pattern detection     — typosquatting, fake-news domains
  4. HTTPS presence                          — basic legitimacy signal
  5. Domain DNS resolution                   — very new/fake domains often fail
  6. Subdomain depth                         — suspicious deep subdomains
  7. Numeric spam patterns in domain name   — e.g. "realnews247today.com"

OUTPUT:
  credibility_score  float 0–100
  credibility_tier   VERY_HIGH | HIGH | MIXED | LOW | VERY_LOW | UNKNOWN
  orchestrator_flags {veto_override, veto_easier, is_known}
     veto_override = True → trusted outlet, veto suppressed even if claim fails
     veto_easier   = True → known disinfo, veto triggers at lower threshold

TEXT-ONLY MODE:
  When no URL is available, returns neutral score of 65 (UNKNOWN tier).
  This preserves the system's ability to run without URL context.
"""

import re
import socket
from urllib.parse import urlparse
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Outlet database — tier 1 (VERY_LOW) … 5 (VERY_HIGH)
# Source: Media Bias/Fact Check public ratings (mbfc.com) + NewsGuard equivalents
# ─────────────────────────────────────────────────────────────────────────────
OUTLET_DATABASE = {
    # VERY HIGH — tier 5
    "reuters.com":5,"apnews.com":5,"bbc.com":5,"bbc.co.uk":5,"npr.org":5,
    "pbs.org":5,"theguardian.com":5,"nytimes.com":5,"washingtonpost.com":5,
    "wsj.com":5,"economist.com":5,"nature.com":5,"science.org":5,
    "nejm.org":5,"thelancet.com":5,"bmj.com":5,"who.int":5,"cdc.gov":5,
    "nih.gov":5,"fda.gov":5,"congress.gov":5,"un.org":5,"unicef.org":5,
    "britannica.com":5,"snopes.com":5,"factcheck.org":5,"politifact.com":5,
    "fullfact.org":5,"afp.com":5,"bloomberg.com":5,"ft.com":5,
    "pewresearch.org":5,"statista.com":5,
    # HIGH — tier 4
    "time.com":4,"theatlantic.com":4,"newscientist.com":4,
    "scientificamerican.com":4,"nationalgeographic.com":4,"smithsonianmag.com":4,
    "foreignaffairs.com":4,"foreignpolicy.com":4,"brookings.edu":4,"rand.org":4,
    "cnn.com":4,"abcnews.go.com":4,"cbsnews.com":4,"nbcnews.com":4,
    "usatoday.com":4,"latimes.com":4,"chicagotribune.com":4,"politico.com":4,
    "thehill.com":4,"axios.com":4,"propublica.org":4,"theweek.com":4,
    "telegraph.co.uk":4,"independent.co.uk":4,"thetimes.co.uk":4,
    "scitechdaily.com":4,"newsweek.com":3,
    # MIXED — tier 3
    "msnbc.com":3,"foxnews.com":3,"vox.com":3,"slate.com":3,"salon.com":3,
    "huffpost.com":3,"vice.com":3,"buzzfeednews.com":3,"theintercept.com":3,
    "jacobin.com":3,"reason.com":3,"nationalreview.com":3,"nypost.com":3,
    "dailymail.co.uk":3,"mirror.co.uk":3,"thesun.co.uk":3,"mediaite.com":3,
    "rawstory.com":3,"motherjones.com":3,"thedailybeast.com":3,
    "truthout.org":3,"commondreams.org":3,
    # LOW — tier 2
    "rt.com":2,"sputniknews.com":2,"xinhuanet.com":2,"cgtn.com":2,
    "thepostmillennial.com":2,"epochtimes.com":2,"dailycaller.com":2,
    "dailywire.com":2,"breitbart.com":2,"oann.com":2,"newsmax.com":2,
    "townhall.com":2,"redstate.com":2,"pjmedia.com":2,"theblaze.com":2,
    "alternet.org":2,"crooksandliars.com":2,"thegatewaypundit.com":2,
    "zerohedge.com":2,"globalresearch.ca":2,"activistpost.com":2,
    "presstv.ir":2,"telesurtv.net":2,
    # VERY LOW — tier 1 (known disinfo / hoax)
    "infowars.com":1,"naturalnews.com":1,"beforeitsnews.com":1,
    "yournewswire.com":1,"newspunch.com":1,"worldnewsdailyreport.com":1,
    "empirenews.net":1,"nationalreport.net":1,"abcnews.com.co":1,
    "wtoe5news.com":1,"neonnettle.com":1,"veteranstoday.com":1,
    "whatdoesitmean.com":1,"realfarmacy.com":1,
}

_TRUSTED_TLDS       = {".gov", ".edu", ".ac.uk", ".gc.ca", ".gov.uk", ".gov.au",
                        ".ac.nz", ".ac.za", ".edu.au"}
_DISINFO_PATTERN    = re.compile(
    r'\.(com\.co|news\.co|org\.co)$|'
    r'(abcnews|cnnews|foxnews|nbcnews)\.(com\.co|net\.co)',
    re.IGNORECASE,
)
_NUMERIC_SPAM       = re.compile(r'\d{3,}')

_TIER_TABLE = {
    5: (92, "VERY_HIGH"),
    4: (78, "HIGH"),
    3: (58, "MIXED"),
    2: (32, "LOW"),
    1: (12, "VERY_LOW"),
}
_NO_URL_SCORE = 65


# ─────────────────────────────────────────────────────────────────────────────
class SourceCredibilityAgent:
    """
    Evaluates source credibility from URL or domain.

    >>> agent = SourceCredibilityAgent()
    >>> r = agent.analyze(url="https://reuters.com/news/xyz")
    >>> r["credibility_score"]   # 92
    >>> r["credibility_tier"]    # "VERY_HIGH"
    >>> r["orchestrator_flags"]["veto_override"]  # True
    """

    def __init__(self, custom_db: Optional[dict] = None):
        self.db = dict(OUTLET_DATABASE)
        if custom_db:
            self.db.update(custom_db)

    # ── Public API ────────────────────────────────────────────────────────

    def analyze(self,
                url: Optional[str] = None,
                domain: Optional[str] = None) -> dict:
        if url is None and domain is None:
            return self._no_url_result()

        raw_domain = self._extract_domain(url or domain)
        if not raw_domain:
            return self._no_url_result()

        db_tier = self._db_lookup(raw_domain)
        signals = self._compute_signals(raw_domain, url)

        if db_tier is not None:
            base, tier_label = _TIER_TABLE[db_tier]
            score = min(100, max(0, base + self._signal_adj(signals)))
        else:
            score, tier_label = self._infer_unknown(signals, raw_domain)

        return {
            "credibility_score": round(float(score), 1),
            "credibility_tier":  tier_label,
            "domain":            raw_domain,
            "db_tier":           db_tier,
            "signals":           signals,
            "orchestrator_flags": {
                "veto_override": tier_label == "VERY_HIGH",
                "veto_easier":   tier_label == "VERY_LOW",
                "is_known":      db_tier is not None,
            },
        }

    # ── Helpers ───────────────────────────────────────────────────────────

    def _extract_domain(self, raw: str) -> Optional[str]:
        raw = raw.strip().lower()
        if not raw.startswith("http"):
            raw = "https://" + raw
        try:
            host = urlparse(raw).netloc or urlparse(raw).path
            host = re.sub(r"^www\.", "", host).split(":")[0]
            return host if "." in host else None
        except Exception:
            return None

    def _db_lookup(self, domain: str) -> Optional[int]:
        if domain in self.db:
            return self.db[domain]
        parts = domain.split(".")
        for i in range(1, len(parts) - 1):
            parent = ".".join(parts[i:])
            if parent in self.db:
                return self.db[parent]
        return None

    def _compute_signals(self, domain: str, url: Optional[str]) -> dict:
        s = {}
        # TLD trust
        if any(domain.endswith(t) for t in _TRUSTED_TLDS):
            s["trusted_tld"] = 1.0
        elif domain.split(".")[-1] in {"com","org","net","co","io"}:
            s["trusted_tld"] = 0.5
        else:
            s["trusted_tld"] = 0.2

        s["disinfo_pattern"]  = 1.0 if _DISINFO_PATTERN.search(domain) else 0.0
        s["uses_https"]       = (1.0 if url and url.lower().startswith("https")
                                  else 0.5 if not url else 0.0)
        s["domain_resolves"]  = self._dns_check(domain)
        depth                 = len(domain.split(".")) - 2
        s["subdomain_depth"]  = max(0.0, 1.0 - depth * 0.2)
        s["no_numeric_spam"]  = 0.0 if _NUMERIC_SPAM.search(domain) else 1.0
        return s

    def _dns_check(self, domain: str) -> float:
        try:
            socket.setdefaulttimeout(1.0)
            socket.gethostbyname(domain)
            return 1.0
        except (socket.gaierror, socket.timeout):
            return 0.0
        except Exception:
            return 0.5

    def _signal_adj(self, s: dict) -> float:
        adj = 0.0
        if s.get("trusted_tld", 0) == 1.0:     adj += 3
        if s.get("disinfo_pattern", 0) == 1.0: adj -= 10
        if s.get("uses_https", 0) == 0.0:      adj -= 3
        if s.get("domain_resolves", 0) == 0.0: adj -= 5
        if s.get("subdomain_depth", 1) < 0.6:  adj -= 2
        if s.get("no_numeric_spam", 1) == 0.0: adj -= 5
        return max(-10, min(10, adj))

    def _infer_unknown(self, s: dict, domain: str) -> tuple:
        score = 55.0
        if any(domain.endswith(t) for t in _TRUSTED_TLDS): score = 80.0
        if s.get("disinfo_pattern", 0) == 1.0: score -= 30
        if s.get("no_numeric_spam", 1) == 0.0: score -= 15
        if s.get("uses_https", 0) == 0.0:      score -= 10
        if s.get("domain_resolves", 0) == 0.0: score -= 10
        if s.get("subdomain_depth", 1) < 0.4:  score -= 8
        score = max(0, min(100, score))
        if score >= 85:    tier = "VERY_HIGH"
        elif score >= 70:  tier = "HIGH"
        elif score >= 45:  tier = "MIXED"
        elif score >= 20:  tier = "LOW"
        else:              tier = "VERY_LOW"
        return score, tier

    def _no_url_result(self) -> dict:
        return {
            "credibility_score": _NO_URL_SCORE,
            "credibility_tier":  "UNKNOWN",
            "domain":            None,
            "db_tier":           None,
            "signals":           {},
            "orchestrator_flags": {
                "veto_override": False,
                "veto_easier":   False,
                "is_known":      False,
            },
        }
