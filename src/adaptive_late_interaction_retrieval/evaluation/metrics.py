from __future__ import annotations

import math


def mrr_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    gains = []
    for doc_id in ranked_doc_ids[:k]:
        gains.append(1.0 if doc_id in relevant_doc_ids else 0.0)

    dcg = 0.0
    for idx, gain in enumerate(gains):
        dcg += (2**gain - 1.0) / math.log2(idx + 2.0)

    ideal_gains = sorted(gains, reverse=True)
    idcg = 0.0
    for idx, gain in enumerate(ideal_gains):
        idcg += (2**gain - 1.0) / math.log2(idx + 2.0)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def recall_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    hits = len(set(ranked_doc_ids[:k]).intersection(relevant_doc_ids))
    return hits / max(len(relevant_doc_ids), 1)


def aggregate_metrics(
    runs: dict[str, list[str]],
    qrels: dict[str, set[str]],
) -> dict[str, float]:
    if not runs:
        return {
            "mrr@10": 0.0,
            "ndcg@10": 0.0,
            "recall@100": 0.0,
            "recall@1000": 0.0,
        }

    mrr_scores: list[float] = []
    ndcg_scores: list[float] = []
    recall100_scores: list[float] = []
    recall1000_scores: list[float] = []

    for qid, ranked_docs in runs.items():
        rel = qrels.get(qid, set())
        mrr_scores.append(mrr_at_k(ranked_docs, rel, k=10))
        ndcg_scores.append(ndcg_at_k(ranked_docs, rel, k=10))
        recall100_scores.append(recall_at_k(ranked_docs, rel, k=100))
        recall1000_scores.append(recall_at_k(ranked_docs, rel, k=1000))

    n = len(runs)
    return {
        "mrr@10": sum(mrr_scores) / n,
        "ndcg@10": sum(ndcg_scores) / n,
        "recall@100": sum(recall100_scores) / n,
        "recall@1000": sum(recall1000_scores) / n,
    }
