from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
try:
    from torch.amp import GradScaler, autocast  # PyTorch >= 2.4
except ImportError:
    from torch.cuda.amp import GradScaler, autocast  # PyTorch < 2.4
from tqdm.auto import tqdm

from adaptive_late_interaction_retrieval.models.retriever import NeuralRetriever, save_checkpoint
from adaptive_late_interaction_retrieval.models.teacher import TeacherScorer
from adaptive_late_interaction_retrieval.utils.config import ensure_dir
from adaptive_late_interaction_retrieval.utils.reproducibility import seed_everything

LOGGER = logging.getLogger(__name__)


@dataclass
class TripletExample:
    query: str
    positive: str
    negative: str


def _select_device(config: dict) -> torch.device:
    requested = config["project"].get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _load_triples(path: Path) -> list[TripletExample]:
    triples: list[TripletExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            q, p, n = parts[:3]
            if q and p and n:
                triples.append(TripletExample(query=q, positive=p, negative=n))
    if not triples:
        raise ValueError(f"No valid training triples found in {path}")
    return triples


def _load_corpus_texts(path: Path) -> list[str]:
    corpus: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) == 2:
                corpus.append(parts[1])
    if not corpus:
        raise ValueError(f"No corpus rows found in {path}")
    return corpus


def _chunked(items: list[TripletExample], size: int) -> list[list[TripletExample]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _build_static_bm25_negatives(examples: list[TripletExample], corpus_texts: list[str]) -> list[TripletExample]:
    tokenized = [doc.lower().split() for doc in corpus_texts]
    bm25 = BM25Okapi(tokenized)

    updated: list[TripletExample] = []
    for ex in tqdm(examples, desc="Static BM25 negatives", leave=False):
        scores = bm25.get_scores(ex.query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        picked = ex.negative
        for idx in ranked:
            candidate = corpus_texts[idx]
            if candidate != ex.positive:
                picked = candidate
                break
        updated.append(replace(ex, negative=picked))
    return updated


@torch.no_grad()
def _mine_adaptive_negatives(
    examples: list[TripletExample],
    model: NeuralRetriever,
    corpus_texts: list[str],
    pool_size: int,
    batch_size: int,
    device: torch.device,
) -> list[TripletExample]:
    if pool_size < len(corpus_texts):
        rng = random.Random(0)
        candidates = rng.sample(corpus_texts, k=pool_size)
    else:
        candidates = corpus_texts

    model.eval()
    candidate_emb = model.encode_pooled_corpus(candidates, batch_size=batch_size, device=device)

    queries = [x.query for x in examples]
    query_emb = model.encode_pooled_corpus(queries, batch_size=batch_size, device=device)

    similarity = torch.matmul(query_emb, candidate_emb.T)

    refreshed: list[TripletExample] = []
    for row_idx, ex in enumerate(examples):
        ranked = torch.argsort(similarity[row_idx], descending=True)
        picked = ex.negative
        for idx in ranked.tolist():
            candidate = candidates[idx]
            if candidate != ex.positive:
                picked = candidate
                break
        refreshed.append(replace(ex, negative=picked))
    return refreshed


def _train_one_experiment(
    config: dict,
    experiment: dict,
    base_examples: list[TripletExample],
    corpus_texts: list[str],
    device: torch.device,
) -> dict:
    train_cfg = config["training"]["global"]
    name = experiment["name"]

    model = NeuralRetriever(
        encoder_name=experiment["encoder_name"],
        model_type=experiment["model_type"],
        max_length=int(train_cfg.get("max_length", 128)),
        projection_dim=experiment.get("projection_dim"),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 2e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    mixed_precision = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=mixed_precision)
    amp_device_type = device.type if device.type in ("cuda", "cpu") else "cuda"

    teacher = None
    if bool(experiment.get("use_distillation", False)):
        teacher = TeacherScorer(
            model_name=experiment["teacher_model_name"],
            max_length=int(train_cfg.get("teacher_max_length", 256)),
            allow_fallback=bool(experiment.get("allow_teacher_fallback", True)),
        )

    examples = [replace(ex) for ex in base_examples]
    strategy = experiment.get("negative_strategy", "triples")
    if strategy == "static_bm25":
        examples = _build_static_bm25_negatives(examples, corpus_texts)

    epochs = int(train_cfg.get("epochs", 1))
    batch_size = int(train_cfg.get("batch_size", 8))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    temperature = float(experiment.get("distillation_temperature", 1.0))
    distill_weight = float(experiment.get("distillation_weight", 0.5))
    refresh_every_epochs = int(train_cfg.get("hard_negative_refresh_epochs", 1))
    pool_size = int(train_cfg.get("hard_negative_pool_size", 2048))

    train_losses: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        if strategy == "adaptive" and ((epoch - 1) % max(refresh_every_epochs, 1) == 0):
            LOGGER.info("[%s] refreshing adaptive hard negatives", name)
            examples = _mine_adaptive_negatives(
                examples=examples,
                model=model,
                corpus_texts=corpus_texts,
                pool_size=pool_size,
                batch_size=batch_size,
                device=device,
            )

        random.shuffle(examples)
        model.train()
        epoch_loss = 0.0
        epoch_contrastive = 0.0
        epoch_distill = 0.0
        steps = 0

        for batch in tqdm(_chunked(examples, batch_size), desc=f"Train {name} epoch {epoch}", leave=False):
            q = [x.query for x in batch]
            p = [x.positive for x in batch]
            n = [x.negative for x in batch]

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=amp_device_type, enabled=mixed_precision):
                pos_scores, neg_scores = model.score_triples(q, p, n, device=device)
                contrastive_loss = F.softplus(neg_scores - pos_scores).mean()
                loss = contrastive_loss

                distill_loss = torch.tensor(0.0, device=device)
                if teacher is not None:
                    t_pos = teacher.score_pairs(q, p, device=device)
                    t_neg = teacher.score_pairs(q, n, device=device)
                    t_logits = torch.stack([t_pos, t_neg], dim=-1)
                    s_logits = torch.stack([pos_scores, neg_scores], dim=-1)
                    distill_loss = F.kl_div(
                        F.log_softmax(s_logits / temperature, dim=-1),
                        F.softmax(t_logits / temperature, dim=-1),
                        reduction="batchmean",
                    ) * (temperature**2)
                    loss = loss + distill_weight * distill_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.detach().cpu().item())
            epoch_contrastive += float(contrastive_loss.detach().cpu().item())
            epoch_distill += float(distill_loss.detach().cpu().item())
            steps += 1

        stats = {
            "epoch": epoch,
            "total_loss": epoch_loss / max(steps, 1),
            "contrastive_loss": epoch_contrastive / max(steps, 1),
            "distillation_loss": epoch_distill / max(steps, 1),
        }
        train_losses.append(stats)
        LOGGER.info("[%s] epoch %d stats: %s", name, epoch, stats)

    ckpt_dir = ensure_dir(train_cfg.get("checkpoint_dir", "artifacts/checkpoints"))
    ckpt_path = ckpt_dir / f"{name}.pt"
    save_checkpoint(model=model, experiment_name=name, path=ckpt_path)

    return {
        "checkpoint": str(ckpt_path),
        "history": train_losses,
        "experiment": name,
        "model_type": experiment["model_type"],
        "encoder_name": experiment["encoder_name"],
        "negative_strategy": strategy,
        "use_distillation": bool(experiment.get("use_distillation", False)),
    }


def run_training(config: dict) -> dict:
    seed_everything(
        seed=int(config["project"]["seed"]),
        deterministic=bool(config["project"].get("deterministic", True)),
    )

    device = _select_device(config)
    processed_dir = Path(config["data"]["processed_dir"])
    triples_path = processed_dir / "train_triples.tsv"
    corpus_path = processed_dir / "corpus.tsv"

    base_examples = _load_triples(triples_path)
    corpus_texts = _load_corpus_texts(corpus_path)

    summary: dict[str, dict] = {}
    for experiment in config["training"].get("experiments", []):
        if not experiment.get("enabled", True):
            continue
        if experiment["name"] == "bm25_baseline":
            continue
        LOGGER.info("Training experiment: %s", experiment["name"])
        summary[experiment["name"]] = _train_one_experiment(
            config=config,
            experiment=experiment,
            base_examples=base_examples,
            corpus_texts=corpus_texts,
            device=device,
        )

    output_path = Path(config["project"].get("artifacts_dir", "artifacts")) / "training_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    LOGGER.info("Training summary written to %s", output_path)
    return summary
