from __future__ import annotations

from datetime import datetime, timezone


def format_report(results: dict) -> str:
    lines: list[str] = []
    lines.append("# Adaptive Late-Interaction Retrieval Report")
    lines.append("")
    lines.append(f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}")
    lines.append("")

    lines.append("## Experiment Definitions")
    definitions = results.get("definitions", {})
    for name, text in definitions.items():
        lines.append(f"- **{name}**: {text}")
    lines.append("")

    lines.append("## Metrics")
    lines.append("| Experiment | MRR@10 | NDCG@10 | Recall@100 | Recall@1000 | QPS | p95 Latency (ms) | Index Size (GB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    for name, payload in results.get("experiments", {}).items():
        metrics = payload.get("metrics", {})
        speed = payload.get("latency", {})
        index = payload.get("index", {})
        lines.append(
            "| "
            + f"{name}"
            + " | "
            + f"{metrics.get('mrr@10', 0.0):.4f}"
            + " | "
            + f"{metrics.get('ndcg@10', 0.0):.4f}"
            + " | "
            + f"{metrics.get('recall@100', 0.0):.4f}"
            + " | "
            + f"{metrics.get('recall@1000', 0.0):.4f}"
            + " | "
            + f"{speed.get('queries_per_second', 0.0):.2f}"
            + " | "
            + f"{speed.get('p95_latency_ms', 0.0):.2f}"
            + " | "
            + f"{index.get('size_gb', 0.0):.4f}"
            + " |"
        )

    lines.append("")
    lines.append("## Reproducibility")
    repro = results.get("reproducibility", {})
    for key, value in repro.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")

    return "\n".join(lines)
