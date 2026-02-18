"""Download and preprocess MS MARCO passage ranking data.

Supports two modes:
- 'msmarco': downloads real MS MARCO v1 passage ranking data, extracts,
  and creates TSV files for training and evaluation.
- 'msmarco_dev_subset': same as msmarco but limits dev queries to a
  configurable subset for faster iteration.

For evaluation, the corpus is subsetted to passages that appear in qrels
plus a configurable number of random distractors, making it practical to
evaluate on a single GPU without requiring hours of encoding time.
"""
from __future__ import annotations

import logging
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

from adaptive_late_interaction_retrieval.utils.config import ensure_dir

LOGGER = logging.getLogger(__name__)

# MS MARCO Passage Ranking v1 URLs
MSMARCO_URLS = {
    "collection": "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz",
    "queries": "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz",
    "qrels_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv",
    "triples_train": "https://msmarco.z22.web.core.windows.net/msmarcoranking/triples.train.small.tar.gz",
}


def _download_file(url: str, dest: Path, timeout: int = 300) -> Path:
    """Download a file if not already cached."""
    if dest.exists():
        LOGGER.info("Already cached: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, dest)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, str(tmp_path))
        shutil.move(str(tmp_path), str(dest))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    LOGGER.info("Downloaded: %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def _extract_tar_gz(archive: Path, dest_dir: Path) -> None:
    """Extract a .tar.gz archive."""
    LOGGER.info("Extracting %s -> %s", archive, dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=dest_dir)


def _parse_collection(raw_dir: Path) -> dict[str, str]:
    """Parse collection.tsv into {pid: text} dict."""
    collection_path = raw_dir / "collection.tsv"
    if not collection_path.exists():
        for candidate in raw_dir.rglob("collection.tsv"):
            collection_path = candidate
            break
    if not collection_path.exists():
        raise FileNotFoundError(f"collection.tsv not found in {raw_dir}")

    LOGGER.info("Parsing collection from %s", collection_path)
    corpus: dict[str, str] = {}
    with collection_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) == 2:
                pid, text = parts
                corpus[pid.strip()] = text.strip()
    LOGGER.info("Loaded %d passages from collection", len(corpus))
    return corpus


def _parse_queries(raw_dir: Path, split: str = "dev") -> dict[str, str]:
    """Parse queries.{split}.tsv into {qid: text} dict."""
    queries_path = raw_dir / f"queries.{split}.tsv"
    if not queries_path.exists():
        for candidate in raw_dir.rglob(f"queries.{split}.tsv"):
            queries_path = candidate
            break
    if not queries_path.exists():
        raise FileNotFoundError(f"queries.{split}.tsv not found in {raw_dir}")

    LOGGER.info("Parsing queries from %s", queries_path)
    queries: dict[str, str] = {}
    with queries_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) == 2:
                qid, text = parts
                queries[qid.strip()] = text.strip()
    LOGGER.info("Loaded %d %s queries", len(queries), split)
    return queries


def _parse_qrels(raw_dir: Path) -> dict[str, set[str]]:
    """Parse qrels.dev.tsv -> {qid: set of relevant pids}."""
    qrels_path = raw_dir / "qrels.dev.tsv"
    if not qrels_path.exists():
        for candidate in raw_dir.rglob("qrels.dev.tsv"):
            qrels_path = candidate
            break
    if not qrels_path.exists():
        raise FileNotFoundError(f"qrels.dev.tsv not found in {raw_dir}")

    LOGGER.info("Parsing qrels from %s", qrels_path)
    qrels: dict[str, set[str]] = {}
    with qrels_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                qid, _, pid, rel = parts[:4]
                if int(rel) > 0:
                    qrels.setdefault(qid.strip(), set()).add(pid.strip())
            elif len(parts) >= 2:
                qid, pid = parts[0].strip(), parts[1].strip()
                qrels.setdefault(qid, set()).add(pid)
    LOGGER.info("Loaded qrels for %d queries", len(qrels))
    return qrels


def _parse_triples(raw_dir: Path, max_triples: int = 0) -> list[tuple[str, str, str]]:
    """Parse triples.train.small.tsv -> list of (query, positive, negative)."""
    triples_path = raw_dir / "triples.train.small.tsv"
    if not triples_path.exists():
        for candidate in raw_dir.rglob("triples.train.small.tsv"):
            triples_path = candidate
            break
    if not triples_path.exists():
        raise FileNotFoundError(f"triples.train.small.tsv not found in {raw_dir}")

    LOGGER.info("Parsing training triples from %s", triples_path)
    triples: list[tuple[str, str, str]] = []
    with triples_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                q, p, n = parts[0].strip(), parts[1].strip(), parts[2].strip()
                if q and p and n:
                    triples.append((q, p, n))
                    if max_triples > 0 and len(triples) >= max_triples:
                        break
    LOGGER.info("Loaded %d training triples", len(triples))
    return triples


def _build_eval_corpus(
    full_corpus: dict[str, str],
    qrels: dict[str, set[str]],
    num_distractors: int,
    seed: int,
) -> dict[str, str]:
    """Build an evaluation corpus: all qrel-relevant passages + random distractors.

    This makes evaluation tractable on a single GPU by avoiding encoding
    all 8.8M passages. The distractors provide non-relevant passages for
    the retrieval models to discriminate against, creating a realistic
    (but smaller-scale) retrieval task.
    """
    # Collect all passage IDs that are relevant to any dev query
    relevant_pids: set[str] = set()
    for pids in qrels.values():
        relevant_pids.update(pids)

    # Start with all relevant passages
    eval_corpus: dict[str, str] = {}
    for pid in relevant_pids:
        if pid in full_corpus:
            eval_corpus[pid] = full_corpus[pid]

    missing = len(relevant_pids) - len(eval_corpus)
    if missing > 0:
        LOGGER.warning("%d relevant passage IDs not found in collection", missing)

    # Add random distractors
    non_relevant_pids = [pid for pid in full_corpus if pid not in relevant_pids]
    rng = random.Random(seed)
    rng.shuffle(non_relevant_pids)
    for pid in non_relevant_pids[:num_distractors]:
        eval_corpus[pid] = full_corpus[pid]

    LOGGER.info(
        "Eval corpus: %d relevant + %d distractors = %d total passages",
        len(eval_corpus) - min(num_distractors, len(non_relevant_pids)),
        min(num_distractors, len(non_relevant_pids)),
        len(eval_corpus),
    )
    return eval_corpus


def _write_corpus_tsv(corpus: dict[str, str], out_path: Path) -> None:
    """Write corpus as pid\\ttext TSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for pid, text in corpus.items():
            f.write(f"{pid}\t{text}\n")
    LOGGER.info("Wrote corpus TSV: %s (%d passages)", out_path, len(corpus))


def _write_queries_tsv(queries: dict[str, str], out_path: Path) -> None:
    """Write queries as qid\\ttext TSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for qid, text in queries.items():
            f.write(f"{qid}\t{text}\n")
    LOGGER.info("Wrote queries TSV: %s (%d queries)", out_path, len(queries))


def _write_qrels_tsv(qrels: dict[str, set[str]], out_path: Path) -> None:
    """Write qrels as qid\\tpid TSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for qid, pids in qrels.items():
            for pid in pids:
                f.write(f"{qid}\t{pid}\n")
    LOGGER.info("Wrote qrels TSV: %s (%d queries)", out_path, len(qrels))


def _write_triples_tsv(triples: list[tuple[str, str, str]], out_path: Path) -> None:
    """Write training triples as query\\tpositive\\tnegative TSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for q, p, n in triples:
            f.write(f"{q}\t{p}\t{n}\n")
    LOGGER.info("Wrote triples TSV: %s (%d triples)", out_path, len(triples))


def run_data_pipeline(config: dict) -> None:
    """Main data pipeline entry point.

    Downloads MS MARCO passage ranking data and prepares processed TSV files.
    """
    data_cfg = config["data"]
    mode = data_cfg.get("mode", "msmarco")
    raw_dir = ensure_dir(Path(data_cfg.get("raw_dir", "data/raw")))
    processed_dir = ensure_dir(Path(data_cfg.get("processed_dir", "data/processed")))
    timeout = int(data_cfg.get("timeout_seconds", 300))
    seed = int(config["project"].get("seed", 42))

    LOGGER.info("Data pipeline mode: %s", mode)

    if mode not in ("msmarco", "msmarco_dev_subset"):
        raise ValueError(
            f"Unsupported data mode: {mode}. "
            "Use 'msmarco' for full data or 'msmarco_dev_subset' for a dev subset."
        )

    # Download raw files
    urls = data_cfg.get("urls", list(MSMARCO_URLS.values()))
    for url in urls:
        fname = url.rsplit("/", 1)[-1]
        dest = raw_dir / fname
        _download_file(url, dest, timeout=timeout)

    # Extract tar.gz archives
    for archive in raw_dir.glob("*.tar.gz"):
        _extract_tar_gz(archive, raw_dir)

    # Parse raw files
    full_corpus = _parse_collection(raw_dir)
    dev_queries = _parse_queries(raw_dir, split="dev")
    qrels = _parse_qrels(raw_dir)
    max_triples = int(data_cfg.get("max_triples", 0))
    triples = _parse_triples(raw_dir, max_triples=max_triples)

    # Subset dev queries if requested
    if mode == "msmarco_dev_subset":
        subset_cfg = data_cfg.get("dev_subset", {})
        num_dev_queries = int(subset_cfg.get("num_queries", 1000))
        rng = random.Random(seed)

        # Only keep queries that have qrels
        eligible_qids = [qid for qid in dev_queries if qid in qrels]
        rng.shuffle(eligible_qids)
        selected_qids = set(eligible_qids[:num_dev_queries])

        dev_queries = {qid: dev_queries[qid] for qid in selected_qids if qid in dev_queries}
        qrels = {qid: pids for qid, pids in qrels.items() if qid in selected_qids}
        LOGGER.info("Subsetted dev queries to %d (from %d eligible)", len(dev_queries), len(eligible_qids))

    # Build evaluation corpus: relevant passages + distractors
    num_distractors = int(data_cfg.get("num_eval_distractors", 50000))
    eval_corpus = _build_eval_corpus(full_corpus, qrels, num_distractors, seed)

    # Write processed files
    _write_corpus_tsv(eval_corpus, processed_dir / "corpus.tsv")
    _write_queries_tsv(dev_queries, processed_dir / "queries_dev.tsv")
    _write_qrels_tsv(qrels, processed_dir / "qrels_dev.tsv")
    _write_triples_tsv(triples, processed_dir / "train_triples.tsv")

    LOGGER.info(
        "Data pipeline complete. Eval corpus: %d passages, %d dev queries, %d triples. Output: %s",
        len(eval_corpus),
        len(dev_queries),
        len(triples),
        processed_dir,
    )
