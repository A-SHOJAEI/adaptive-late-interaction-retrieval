# Adaptive Late-Interaction Retrieval

A PyTorch framework for training and evaluating late-interaction (ColBERT-style) passage retrieval models on MS MARCO, with adaptive hard-negative mining and cross-encoder distillation.

## Overview

This project implements a retrieval pipeline that combines:

- **Late-interaction scoring** (ColBERT-style MaxSim): token-level query-document interaction that captures fine-grained semantic matching beyond single-vector representations.
- **Adaptive hard-negative mining**: periodically refreshes training negatives using the current model's dense index, creating a curriculum of increasingly difficult negatives.
- **Cross-encoder distillation**: transfers ranking knowledge from a cross-encoder teacher (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to the retriever via KL divergence on pairwise logits.

The framework evaluates these components against BM25 and bi-encoder baselines using standard IR metrics (MRR@10, NDCG@10, Recall@100/1000) along with latency and index-size measurements.

## Architecture

```
src/adaptive_late_interaction_retrieval/
  data/preprocess.py       # MS MARCO download, extraction, preprocessing
  models/retriever.py      # NeuralRetriever: bi-encoder and late-interaction modes
  models/teacher.py        # Cross-encoder teacher scorer for distillation
  training/pipeline.py     # Training loop with contrastive + distillation loss
  evaluation/pipeline.py   # BM25 + neural evaluation with metrics and latency
  evaluation/metrics.py    # MRR@10, NDCG@10, Recall@K implementations
  evaluation/report.py     # Markdown report generation
  utils/                   # Config loading, I/O, logging, reproducibility
```

### Retriever (`NeuralRetriever`)

- **bi_encoder mode**: CLS-pooled embeddings with dot-product scoring.
- **late_interaction mode**: two-stage retrieval -- pooled embedding candidate retrieval followed by MaxSim token-level reranking.

Both modes are initialized from `sentence-transformers/all-MiniLM-L6-v2` and fine-tuned on MS MARCO triples.

### Training

- **Loss**: Pairwise contrastive (`softplus(neg - pos)`) + optional KL distillation from cross-encoder teacher.
- **Negative strategies**: `triples` (original MS MARCO triples), `static_bm25` (BM25-mined negatives), or `adaptive` (model-mined negatives refreshed each epoch).
- **Mixed precision**: FP16 training on CUDA with gradient scaling.

### Experiments

| Experiment | Model Type | Negatives | Distillation | Description |
|---|---|---|---|---|
| `bm25_baseline` | BM25 | -- | -- | Zero-learning sparse baseline |
| `bi_encoder_baseline` | bi_encoder | triples | No | Single-vector dense retriever |
| `late_interaction_main` | late_interaction | adaptive | Yes | Full system with MaxSim + distillation |
| `ablation_remove_distillation` | late_interaction | adaptive | No | Contrastive loss only |
| `ablation_static_bm25_negatives` | late_interaction | static_bm25 | Yes | Static BM25 negatives |
| `ablation_cls_pooling` | bi_encoder | adaptive | Yes | CLS pooling with distillation |

## Dataset

**MS MARCO Passage Ranking v1** -- the standard passage retrieval benchmark with 8.8M passages, ~500K training queries (triples), and ~6,980 dev queries.

The default configuration uses a 1,000-query dev subset for evaluation and 100K training triples for faster iteration. The full dataset can be used by setting `data.mode: msmarco` and removing the `max_triples` limit in `configs/default.yaml`.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (download, train, evaluate, report)
make all

# Or run steps individually
make data       # Download and preprocess MS MARCO
make train      # Train all experiments
make eval       # Evaluate and compute metrics
make report     # Generate markdown report
```

The pipeline writes results to `artifacts/results.json` and a markdown report to `artifacts/report.md`.

## Configuration

All settings are in `configs/default.yaml`. Key options:

- `data.mode`: `msmarco` (full dev set) or `msmarco_dev_subset` (configurable subset)
- `data.dev_subset.num_queries`: number of dev queries for subset mode
- `data.max_triples`: maximum training triples to load (0 = all)
- `training.global.epochs`: training epochs per experiment
- `training.global.batch_size`: training batch size
- `training.global.mixed_precision`: FP16 training (CUDA only)
- `evaluation.top_k`: top-K retrieval depth
- `evaluation.rerank_candidates`: candidate pool size for late-interaction reranking

## Requirements

- Python 3.9+
- PyTorch 2.0+ with CUDA support recommended
- ~4 GB disk space for raw MS MARCO data
- GPU with 8+ GB VRAM for training (tested on RTX 4090)

## License

This project uses the MS MARCO dataset, which is released under the [MS MARCO Dataset License](https://microsoft.github.io/msmarco/) for research purposes.
