# src/feature_engineering/perplexity_features.py
"""
3 GPT-2 perplexity features.
Indices 29-31 of the 32-dim combined feature vector.

Changes from original:
  - Added feature_dim() method
  - Added feature_names() method
  - Added device parameter
  - Kept extract() logic identical
"""

import math
import numpy as np
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel


class PerplexityFeatures:
    """
    Computes token-level GPT-2 perplexity statistics.

    Key insight: AI-generated text has LOW perplexity under GPT-2
    because the model assigns high probability to its own outputs.
    Human text has HIGH perplexity because it is more unpredictable.

    Typical ranges:
      AI text:    perplexity  20 – 60
      Human text: perplexity 100 – 300
    """

    def __init__(self, device: str = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.model     = GPT2LMHeadModel.from_pretrained(
            "gpt2"
        ).to(self.device)
        self.model.eval()

    def extract(self, text: str) -> np.ndarray:
        """
        Returns 3-dim float32 vector:
          [0] raw perplexity
          [1] log perplexity
          [2] capped perplexity (max 1000)
        """
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            loss = self.model(
                **enc, labels=enc["input_ids"]
            ).loss

        ppl = torch.exp(loss).item()

        return np.array(
            [ppl, math.log(ppl + 1e-6), min(ppl, 1000.0)],
            dtype=np.float32,
        )

    def feature_dim(self) -> int:
        return 3

    def feature_names(self) -> list:
        return [
            "gpt2_perplexity",
            "log_perplexity",
            "perplexity_capped",
        ]