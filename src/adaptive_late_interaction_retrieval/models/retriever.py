from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

LOGGER = logging.getLogger(__name__)


@dataclass
class CheckpointMetadata:
    experiment_name: str
    model_type: str
    encoder_name: str
    max_length: int
    projection_dim: int | None
    fallback_encoder: bool


class NeuralRetriever(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        model_type: str,
        max_length: int = 128,
        projection_dim: int | None = None,
    ) -> None:
        super().__init__()
        if model_type not in {"bi_encoder", "late_interaction"}:
            raise ValueError(f"Unsupported model_type: {model_type}")

        self.encoder_name = encoder_name
        self.model_type = model_type
        self.max_length = max_length
        self.fallback_encoder = False

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(encoder_name, use_fast=True)
            self.encoder = AutoModel.from_pretrained(encoder_name)
            hidden_size = int(self.encoder.config.hidden_size)
            self.fallback_embedding = None
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Failed to load encoder '%s' (%s). Falling back to hash embedding encoder.",
                encoder_name,
                exc,
            )
            self.tokenizer = None
            self.encoder = None
            self.fallback_encoder = True
            hidden_size = 128
            self.fallback_embedding = nn.Embedding(50000, hidden_size)

        self.projection = None
        self.projection_dim = projection_dim
        if projection_dim and projection_dim != hidden_size:
            self.projection = nn.Linear(hidden_size, projection_dim)
            self.output_dim = projection_dim
        else:
            self.output_dim = hidden_size

    def _tokenize(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        if self.fallback_encoder:
            token_ids: list[list[int]] = []
            masks: list[list[int]] = []
            for text in texts:
                words = text.lower().split()
                ids = [1]  # pseudo [CLS]
                ids.extend([(hash(w) % 49998) + 2 for w in words[: self.max_length - 1]])
                mask = [1] * len(ids)
                if len(ids) < self.max_length:
                    pad = self.max_length - len(ids)
                    ids.extend([0] * pad)
                    mask.extend([0] * pad)
                token_ids.append(ids[: self.max_length])
                masks.append(mask[: self.max_length])

            return {
                "input_ids": torch.tensor(token_ids, dtype=torch.long, device=device),
                "attention_mask": torch.tensor(masks, dtype=torch.long, device=device),
            }

        assert self.tokenizer is not None
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in encoded.items()}

    def _encode(self, texts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = self._tokenize(texts, device=device)
        if self.fallback_encoder:
            assert self.fallback_embedding is not None
            hidden = self.fallback_embedding(batch["input_ids"])
        else:
            assert self.encoder is not None
            outputs = self.encoder(**batch)
            hidden = outputs.last_hidden_state
        if self.projection is not None:
            hidden = self.projection(hidden)

        attn_mask = batch["attention_mask"].bool()
        token_mask = attn_mask.clone()
        if token_mask.shape[1] > 0:
            token_mask[:, 0] = False  # exclude [CLS] for late interaction

        pooled = hidden[:, 0]
        pooled = F.normalize(pooled, dim=-1)
        token_embeddings = F.normalize(hidden, dim=-1)
        return pooled, token_embeddings, token_mask

    @staticmethod
    def _maxsim_score(
        query_tokens: torch.Tensor,
        query_mask: torch.Tensor,
        doc_tokens: torch.Tensor,
        doc_mask: torch.Tensor,
    ) -> torch.Tensor:
        sim = torch.einsum("blh,bkh->blk", query_tokens, doc_tokens)
        sim = sim.masked_fill(~doc_mask[:, None, :], -1e4)
        per_token = sim.max(dim=-1).values
        per_token = per_token.masked_fill(~query_mask, 0.0)
        denom = query_mask.sum(dim=-1).clamp(min=1)
        return per_token.sum(dim=-1) / denom

    @staticmethod
    def _dot_score(query_pooled: torch.Tensor, doc_pooled: torch.Tensor) -> torch.Tensor:
        return (query_pooled * doc_pooled).sum(dim=-1)

    def score_pairs(self, queries: list[str], docs: list[str], device: torch.device) -> torch.Tensor:
        if len(queries) != len(docs):
            raise ValueError("queries/docs batch sizes must match")
        q_pooled, q_tokens, q_mask = self._encode(queries, device=device)
        d_pooled, d_tokens, d_mask = self._encode(docs, device=device)

        if self.model_type == "bi_encoder":
            return self._dot_score(q_pooled, d_pooled)
        return self._maxsim_score(q_tokens, q_mask, d_tokens, d_mask)

    def score_triples(
        self,
        queries: list[str],
        positives: list[str],
        negatives: list[str],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_scores = self.score_pairs(queries, positives, device=device)
        neg_scores = self.score_pairs(queries, negatives, device=device)
        return pos_scores, neg_scores

    @torch.no_grad()
    def encode_pooled_corpus(
        self,
        texts: list[str],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        self.eval()
        pooled_chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            pooled, _, _ = self._encode(chunk, device=device)
            pooled_chunks.append(pooled.detach().cpu())
        return torch.cat(pooled_chunks, dim=0) if pooled_chunks else torch.empty((0, self.output_dim))

    @torch.no_grad()
    def encode_token_corpus(
        self,
        texts: list[str],
        batch_size: int,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        self.eval()
        token_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            _, tokens, masks = self._encode(chunk, device=device)
            token_chunks.extend(list(tokens.detach().cpu()))
            mask_chunks.extend(list(masks.detach().cpu()))
        return token_chunks, mask_chunks

    @torch.no_grad()
    def score_query_against_candidates(
        self,
        query: str,
        candidate_docs: list[str],
        device: torch.device,
        candidate_top_k: int,
    ) -> tuple[list[int], list[float]]:
        if not candidate_docs:
            return [], []
        self.eval()

        q_pooled, q_tokens, q_mask = self._encode([query], device=device)
        d_pooled = self.encode_pooled_corpus(candidate_docs, batch_size=64, device=device)

        pooled_scores = torch.matmul(d_pooled, q_pooled[0].detach().cpu())
        top_k = min(candidate_top_k, pooled_scores.shape[0])
        top_scores, top_indices = torch.topk(pooled_scores, k=top_k)

        if self.model_type == "bi_encoder":
            return top_indices.tolist(), top_scores.tolist()

        rerank_docs = [candidate_docs[i] for i in top_indices.tolist()]
        _, d_tokens, d_masks = self._encode(rerank_docs, device=device)
        q_tokens_repeat = q_tokens.repeat(d_tokens.shape[0], 1, 1)
        q_mask_repeat = q_mask.repeat(d_masks.shape[0], 1)
        late_scores = self._maxsim_score(q_tokens_repeat, q_mask_repeat, d_tokens, d_masks)
        rerank = sorted(
            zip(top_indices.tolist(), late_scores.detach().cpu().tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return [i for i, _ in rerank], [s for _, s in rerank]

    def checkpoint_metadata(self, experiment_name: str) -> CheckpointMetadata:
        return CheckpointMetadata(
            experiment_name=experiment_name,
            model_type=self.model_type,
            encoder_name=self.encoder_name,
            max_length=self.max_length,
            projection_dim=self.projection_dim,
            fallback_encoder=self.fallback_encoder,
        )


def save_checkpoint(model: NeuralRetriever, experiment_name: str, path: Path) -> None:
    metadata = model.checkpoint_metadata(experiment_name)
    payload = {
        "metadata": metadata.__dict__,
        "state_dict": model.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    LOGGER.info("Saved checkpoint: %s", path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[NeuralRetriever, dict]:
    payload = torch.load(path, map_location=device)
    metadata = payload["metadata"]
    model = NeuralRetriever(
        encoder_name=metadata["encoder_name"],
        model_type=metadata["model_type"],
        max_length=int(metadata["max_length"]),
        projection_dim=metadata.get("projection_dim"),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, metadata
