# src/feature_engineering/news_specific_features.py
"""
14 news-domain specific features.
Indices 15-28 of the 32-dim combined feature vector.
"""

import re
import numpy as np

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False


class NewsSpecificFeatures:
    """
    14 news-domain features.
    Captures journalist writing patterns that AI struggles to replicate:
      - Source attribution (quotes, "said", "according to")
      - Named entities (people, places, organisations)
      - Numerical density (statistics, dates, percentages)
      - Structural patterns (dateline, inverted pyramid)
    """

    ATTRIBUTION_VERBS = [
        "said", "told", "according", "reported", "stated",
        "confirmed", "announced", "noted", "added", "explained",
        "argued", "claimed",
    ]
    OFFICIAL_PHRASES = [
        "the white house", "the department", "the ministry",
        "officials said", "authorities", "the government",
        "the administration", "the committee", "the agency",
    ]
    SOURCE_VERBS = [
        "said", "told", "according to", "reported", "stated",
        "confirmed", "announced", "noted", "added", "explained",
    ]

    def extract(self, text: str) -> np.ndarray:
        text = text.strip()
        if not text:
            return np.zeros(14, dtype=np.float32)

        text_low   = text.lower()
        sentences  = [
            s.strip() for s in re.split(r"[.!?]+", text)
            if s.strip()
        ]
        words      = re.findall(r"\b\w+\b", text)
        n_words    = len(words) or 1
        n_sents    = len(sentences) or 1
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        # f15 — Quote density
        quote_count = sum(
            text_low.count(v) for v in self.ATTRIBUTION_VERBS
        )
        f15 = quote_count / n_sents

        # f16 — Named entity ratio (spaCy)
        if SPACY_AVAILABLE:
            try:
                doc = nlp(text[:2000])
                f16 = len(doc.ents) / n_words
            except Exception:
                f16 = 0.0
        else:
            # Fallback: capitalised non-first words
            caps = re.findall(r"(?<!\. )\b[A-Z][a-z]+\b", text)
            f16  = len(caps) / n_words

        # f17 — Number / statistic density
        numbers = re.findall(r"\b\d+\.?\d*%?\b", text)
        f17 = len(numbers) / n_words

        # f18 — Dateline present
        # e.g. "WASHINGTON (Reuters) —" or "LONDON, Feb 27 -"
        dateline = bool(re.match(
            r"^[A-Z]{2,}[\s,]+.*?[-—(]", text[:100]
        ))
        f18 = float(dateline)

        # f19 — Attribution ratio
        f19 = sum(
            text_low.count(v) for v in self.SOURCE_VERBS
        ) / n_sents

        # f20 — Lead sentence length (first sentence word count)
        f20 = float(len(sentences[0].split())) if sentences else 0.0

        # f21 — Paragraph length variance
        para_lens = [len(p.split()) for p in paragraphs]
        f21 = float(np.std(para_lens)) if len(para_lens) > 1 else 0.0

        # f22 — Inverted pyramid score
        # Info density: first half vs second half
        mid = len(text) // 2
        first_nums  = len(re.findall(r"\b\d+\b", text[:mid]))
        second_nums = len(re.findall(r"\b\d+\b", text[mid:]))
        f22 = first_nums / (second_nums + 1)

        # f23 — Source verb density
        f23 = sum(
            text_low.count(v) for v in self.SOURCE_VERBS
        ) / n_words

        # f24 — Location mention ratio (spaCy GPE/LOC entities)
        if SPACY_AVAILABLE:
            try:
                doc  = nlp(text[:2000])
                locs = [e for e in doc.ents if e.label_ in ("GPE", "LOC")]
                f24  = len(locs) / n_words
            except Exception:
                f24 = 0.0
        else:
            f24 = 0.0

        # f25 — Time reference density
        time_refs = re.findall(
            r"\b(monday|tuesday|wednesday|thursday|friday|"
            r"saturday|sunday|january|february|march|april|"
            r"may|june|july|august|september|october|november|"
            r"december|yesterday|today|last week|this week|\d{4})\b",
            text_low,
        )
        f25 = len(time_refs) / n_words

        # f26 — Official language ratio
        f26 = sum(
            text_low.count(p) for p in self.OFFICIAL_PHRASES
        ) / n_sents

        # f27 — Question density
        f27 = text.count("?") / n_sents

        # f28 — Exclamation density
        f28 = text.count("!") / n_sents

        return np.array(
            [f15, f16, f17, f18, f19, f20,
             f21, f22, f23, f24, f25, f26, f27, f28],
            dtype=np.float32,
        )

    def feature_names(self) -> list:
        return [
            "quote_density",
            "named_entity_ratio",
            "number_density",
            "dateline_present",
            "attribution_ratio",
            "lead_sent_len",
            "para_len_var",
            "inverted_pyramid",
            "source_verb_density",
            "location_ratio",
            "time_ref_density",
            "official_lang_ratio",
            "question_density",
            "exclamation_density",
        ]

    def feature_dim(self) -> int:
        return 14