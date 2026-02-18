from __future__ import annotations

import json
import logging
import pickle
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from adaptive_late_interaction_retrieval.evaluation.metrics import aggregate_metrics
from adaptive_late_interaction_retrieval.evaluation.report import format_report
from adaptive_late_interaction_retrieval.models.retriever import load_checkpoint
from adaptive_late_interaction_retrieval.utils.config import ensure_dir

LOGGER = logging.getLogger(__name__)

DEFINITIONS = {
    "bm25_baseline": "BM25 (Pyserini/Lucene) zero-learning baseline.",
    "bi_encoder_baseline": "Standard bi-encoder dense retriever (single-vector pooling) trained on the same triples and negatives.",
    "ablation_remove_distillation": "Remove distillation loss (contrastive loss only).",
    "ablation_static_bm25_negatives": "Replace adaptive hard-negative curriculum with static BM25 negatives.",
    "ablation_cls_pooling": "Swap late interaction (MaxSim) for single-vector CLS pooling at equal embedding dimension.",
    "late_interaction_main": "PyTorch late-interaction dual-encoder (ColBERT-style MaxSim) with adaptive mined negatives and cross-encoder distillation.",
}


def _select_device(config: dict) -> torch.device:
    requested = config["project"].get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _load_corpus(path: Path) -> tuple[list[str], list[str]]:
    doc_ids: list[str] = []
    doc_texts: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) == 2:
                doc_ids.append(parts[0])
                doc_texts.append(parts[1])
    return doc_ids, doc_texts


def _load_queries(path: Path) -> tuple[list[str], list[str]]:
    qids: list[str] = []
    queries: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) == 2:
                qids.append(parts[0])
                queries.append(parts[1])
    return qids, queries


def _load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                qid, pid = parts[0], parts[1]
                qrels.setdefault(qid, set()).add(pid)
    return qrels


def _latency_summary(latencies_s: list[float]) -> dict[str, float]:
    if not latencies_s:
        return {"queries_per_second": 0.0, "p95_latency_ms": 0.0, "mean_latency_ms": 0.0}

    total = sum(latencies_s)
    qps = len(latencies_s) / total if total > 0 else 0.0
    return {
        "queries_per_second": float(qps),
        "p95_latency_ms": float(np.percentile(np.array(latencies_s) * 1000.0, 95)),
        "mean_latency_ms": float(np.mean(np.array(latencies_s) * 1000.0)),
    }


def _evaluate_bm25(
    qids: list[str],
    queries: list[str],
    doc_ids: list[str],
    doc_texts: list[str],
    top_k: int,
    indexes_dir: Path,
) -> tuple[dict[str, list[str]], dict[str, float], dict[str, float]]:
    tokenized_corpus = [doc.lower().split() for doc in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    runs: dict[str, list[str]] = {}
    latencies: list[float] = []

    for qid, query in zip(qids, queries):
        t0 = time.perf_counter()
        scores = bm25.get_scores(query.lower().split())
        ranked = np.argsort(scores)[::-1][:top_k]
        runs[qid] = [doc_ids[idx] for idx in ranked]
        latencies.append(time.perf_counter() - t0)

    index_path = indexes_dir / "bm25_index.pkl"
    with index_path.open("wb") as f:
        pickle.dump(tokenized_corpus, f)

    index_size_bytes = index_path.stat().st_size
    token_mem = sum(sum(len(tok) for tok in doc) for doc in tokenized_corpus)

    index_stats = {
        "size_bytes": int(index_size_bytes),
        "size_gb": float(index_size_bytes / (1024**3)),
        "memory_footprint_bytes": int(token_mem),
    }

    return runs, _latency_summary(latencies), index_stats


def _evaluate_neural(
    checkpoint_path: Path,
    experiment_name: str,
    qids: list[str],
    queries: list[str],
    doc_ids: list[str],
    doc_texts: list[str],
    device: torch.device,
    top_k: int,
    rerank_candidates: int,
    batch_size: int,
    indexes_dir: Path,
) -> tuple[dict[str, list[str]], dict[str, float], dict[str, float], dict]:
    model, metadata = load_checkpoint(checkpoint_path, device=device)
    model.eval()

    corpus_pooled = model.encode_pooled_corpus(doc_texts, batch_size=batch_size, device=device)
    pooled_np = corpus_pooled.numpy()
    index_path = indexes_dir / f"{experiment_name}_pooled.npy"
    np.save(index_path, pooled_np)

    memory_bytes = int(pooled_np.nbytes)
    size_bytes = int(index_path.stat().st_size)

    runs: dict[str, list[str]] = {}
    latencies: list[float] = []

    candidate_count = max(top_k, rerank_candidates)

    for qid, query in zip(qids, queries):
        t0 = time.perf_counter()
        q_vec = model.encode_pooled_corpus([query], batch_size=1, device=device)[0]
        scores = torch.mv(corpus_pooled, q_vec)
        k = min(candidate_count, scores.shape[0])
        _, candidate_idx = torch.topk(scores, k=k)
        candidate_idx_list = candidate_idx.tolist()

        if metadata["model_type"] == "late_interaction":
            candidate_docs = [doc_texts[i] for i in candidate_idx_list]
            candidate_scores = model.score_pairs(
                queries=[query] * len(candidate_docs),
                docs=candidate_docs,
                device=device,
            )
            ranked_pairs = sorted(
                zip(candidate_idx_list, candidate_scores.detach().cpu().tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
            ranked_doc_ids = [doc_ids[idx] for idx, _ in ranked_pairs[:top_k]]
        else:
            ranked_doc_ids = [doc_ids[idx] for idx in candidate_idx_list[:top_k]]

        runs[qid] = ranked_doc_ids
        latencies.append(time.perf_counter() - t0)

    index_stats = {
        "size_bytes": size_bytes,
        "size_gb": float(size_bytes / (1024**3)),
        "memory_footprint_bytes": memory_bytes,
    }

    return runs, _latency_summary(latencies), index_stats, metadata


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:  # noqa: BLE001
        return "unknown"


def run_evaluation(config: dict) -> dict:
    device = _select_device(config)
    processed_dir = Path(config["data"]["processed_dir"])
    eval_cfg = config["evaluation"]

    doc_ids, doc_texts = _load_corpus(processed_dir / "corpus.tsv")
    qids, queries = _load_queries(processed_dir / "queries_dev.tsv")
    qrels = _load_qrels(processed_dir / "qrels_dev.tsv")

    top_k = int(eval_cfg.get("top_k", 1000))
    batch_size = int(eval_cfg.get("batch_size", 32))
    rerank_candidates = int(eval_cfg.get("rerank_candidates", 200))

    artifacts_dir = ensure_dir(config["project"].get("artifacts_dir", "artifacts"))
    indexes_dir = ensure_dir(artifacts_dir / "indexes")

    results: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": DEFINITIONS,
        "experiments": {},
        "reproducibility": {
            "seed": int(config["project"].get("seed", 0)),
            "deterministic": bool(config["project"].get("deterministic", True)),
            "device": str(device),
            "git_commit": _current_git_commit(),
        },
    }

    bm25_runs, bm25_latency, bm25_index = _evaluate_bm25(
        qids=qids,
        queries=queries,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        top_k=top_k,
        indexes_dir=indexes_dir,
    )
    results["experiments"]["bm25_baseline"] = {
        "metrics": aggregate_metrics(bm25_runs, qrels),
        "latency": bm25_latency,
        "index": bm25_index,
        "checkpoint": None,
        "status": "ok",
    }

    checkpoints_dir = Path(config["training"]["global"].get("checkpoint_dir", "artifacts/checkpoints"))
    eval_experiments = eval_cfg.get(
        "neural_experiments",
        ["bi_encoder_baseline", "late_interaction_main", "ablation_remove_distillation"],
    )

    for experiment_name in eval_experiments:
        ckpt_path = checkpoints_dir / f"{experiment_name}.pt"
        if not ckpt_path.exists():
            LOGGER.warning("Checkpoint missing for %s: %s", experiment_name, ckpt_path)
            results["experiments"][experiment_name] = {
                "status": "missing_checkpoint",
                "checkpoint": str(ckpt_path),
            }
            continue

        runs, latency, index_stats, metadata = _evaluate_neural(
            checkpoint_path=ckpt_path,
            experiment_name=experiment_name,
            qids=qids,
            queries=queries,
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            device=device,
            top_k=top_k,
            rerank_candidates=rerank_candidates,
            batch_size=batch_size,
            indexes_dir=indexes_dir,
        )

        results["experiments"][experiment_name] = {
            "metrics": aggregate_metrics(runs, qrels),
            "latency": latency,
            "index": index_stats,
            "checkpoint": str(ckpt_path),
            "metadata": metadata,
            "status": "ok",
        }

    results_path = Path(eval_cfg.get("output_results_path", artifacts_dir / "results.json"))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    LOGGER.info("Wrote evaluation results: %s", results_path)

    report_path = Path(eval_cfg.get("output_report_path", artifacts_dir / "report.md"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_report(results), encoding="utf-8")
    LOGGER.info("Wrote markdown report: %s", report_path)

    return results


def regenerate_report(config: dict) -> Path:
    eval_cfg = config["evaluation"]
    results_path = Path(eval_cfg.get("output_results_path", "artifacts/results.json"))
    report_path = Path(eval_cfg.get("output_report_path", "artifacts/report.md"))

    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    report_path.write_text(format_report(results), encoding="utf-8")
    return report_path
