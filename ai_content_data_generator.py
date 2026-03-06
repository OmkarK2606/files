# src/preprocessing/ai_content_data_generator.py

import random
import numpy as np
import pandas as pd


class AIContentDataGenerator:
    """
    Phase-3 HARDENED AI Content Generator

    Classes:
    - Human
    - GPT
    - Claude
    - Perplexity
    - Mixed

    Note:
    Adversarial samples are injected into the HUMAN class
    to improve robustness (not a separate label).
    """

    LABEL_MAP = {
        "human": 0,
        "gpt": 1,
        "claude": 2,
        "perplexity": 3,
        "mixed": 4,
    }

    # --------------------------------------------------
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

        self.human_corpus = self._load_human_corpus()

        # Style markers
        self.gpt_markers = [
            "In conclusion,", "It is important to note that",
            "Overall,", "This suggests that", "As a result,"
        ]

        self.claude_markers = [
            "At its core,", "From an ethical standpoint,",
            "It’s worth reflecting on", "A nuanced perspective suggests"
        ]

        self.perplexity_markers = [
            "According to data,", "Statistical evidence shows",
            "Historical records indicate", "Reported figures suggest"
        ]

        self.fillers = ["you know", "honestly", "to be fair", "I think"]

    # ==================================================
    # Public API
    # ==================================================
    def generate(self, n_samples: int = 3000) -> pd.DataFrame:
        """
        Generate balanced dataset with adversarial human samples
        """
        base_per_class = n_samples // 5
        adv_human = base_per_class // 2   # adversarial humans

        rows = []

        # Human (clean + adversarial)
        rows += self._generate_human(base_per_class - adv_human)
        rows += self._generate_adversarial(adv_human)

        # AI classes
        rows += self._generate_ai(base_per_class, "gpt", self.gpt_markers)
        rows += self._generate_ai(base_per_class, "claude", self.claude_markers)
        rows += self._generate_ai(base_per_class, "perplexity", self.perplexity_markers)
        rows += self._generate_mixed(base_per_class)

        df = pd.DataFrame(rows)
        return df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # ==================================================
    # Generation Methods
    # ==================================================
    def _generate_human(self, n: int):
        rows = []
        for _ in range(n):
            text = random.choice(self.human_corpus)
            text = self._human_noise(text)
            rows.append(self._row(text, "human"))
        return rows

    def _generate_ai(self, n: int, label: str, markers):
        rows = []
        for _ in range(n):
            base = random.choice(self.human_corpus)
            marker = random.choice(markers)
            text = f"{marker} {base}"
            text = self._normalize(text)
            rows.append(self._row(text, label))
        return rows

    def _generate_mixed(self, n: int):
        rows = []
        for _ in range(n):
            human = random.choice(self.human_corpus)
            ai = random.choice(self.gpt_markers + self.claude_markers)
            text = f"{human} {ai} {human[:120]}"
            text = self._normalize(text)
            rows.append(self._row(text, "mixed"))
        return rows

    def _generate_adversarial(self, n: int):
        """
        Adversarial human-like text:
        paraphrased + noisy + less structured
        """
        rows = []
        for _ in range(n):
            base = random.choice(self.human_corpus)
            text = self._paraphrase_like_human(base)
            text = self._human_noise(text)
            rows.append(self._row(text, "human"))
        return rows

    # ==================================================
    # Text Utilities
    # ==================================================
    def _human_noise(self, text: str) -> str:
        if random.random() < 0.4:
            words = text.split()
            random.shuffle(words)
            text = " ".join(words)

        if random.random() < 0.3:
            text += " " + random.choice(self.fillers)

        return text

    def _paraphrase_like_human(self, text: str) -> str:
        words = text.split()
        if len(words) < 15:
            return text
        random.shuffle(words)
        return " ".join(words[: len(words) // 2])

    def _normalize(self, text: str, min_len=80, max_len=400) -> str:
        words = text.split()
        while len(words) < min_len:
            words += words
        return " ".join(words[:max_len])

    # ==================================================
    # Helpers
    # ==================================================
    def _row(self, text: str, source: str) -> dict:
        return {
            "text": text,
            "label": self.LABEL_MAP[source],
            "source": source,
            "length": len(text.split()),
        }

    def _load_human_corpus(self):
        return [
            "The committee met on Tuesday to discuss proposed reforms in education.",
            "Economic indicators show uneven growth amid global uncertainty.",
            "Public opinion remains divided on the effectiveness of the policy.",
            "The court ruling has implications for future regulatory decisions.",
            "Researchers published findings that challenge earlier assumptions.",
        ]