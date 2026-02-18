from __future__ import annotations

import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LOGGER = logging.getLogger(__name__)


class TeacherScorer:
    """Cross-encoder teacher with lexical fallback for offline runs."""

    def __init__(
        self,
        model_name: str,
        max_length: int = 256,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.allow_fallback = allow_fallback
        self.mode = "cross_encoder"

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.eval()
        except Exception as exc:  # noqa: BLE001
            if not allow_fallback:
                raise
            LOGGER.warning(
                "Failed to load cross-encoder teacher '%s' (%s). Falling back to lexical teacher.",
                model_name,
                exc,
            )
            self.mode = "lexical"
            self.tokenizer = None
            self.model = None

    @staticmethod
    def _lexical_overlap_score(query: str, doc: str) -> float:
        q_tokens = set(query.lower().split())
        d_tokens = set(doc.lower().split())
        if not q_tokens:
            return 0.0
        return float(len(q_tokens.intersection(d_tokens)) / len(q_tokens))

    @torch.no_grad()
    def score_pairs(
        self,
        queries: list[str],
        docs: list[str],
        device: torch.device,
        batch_size: int = 16,
    ) -> torch.Tensor:
        if self.mode == "lexical":
            vals = [self._lexical_overlap_score(q, d) for q, d in zip(queries, docs)]
            return torch.tensor(vals, dtype=torch.float32, device=device)

        scores: list[torch.Tensor] = []
        assert self.model is not None
        assert self.tokenizer is not None
        self.model.to(device)

        for start in range(0, len(queries), batch_size):
            q_chunk = queries[start : start + batch_size]
            d_chunk = docs[start : start + batch_size]
            batch = self.tokenizer(
                q_chunk,
                d_chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = self.model(**batch).logits
            if logits.shape[-1] == 1:
                chunk_scores = logits[:, 0]
            else:
                chunk_scores = logits[:, -1]
            scores.append(chunk_scores)

        return torch.cat(scores, dim=0)
