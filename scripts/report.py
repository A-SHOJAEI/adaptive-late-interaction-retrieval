#!/usr/bin/env python3
from __future__ import annotations

import argparse

from adaptive_late_interaction_retrieval.evaluation.pipeline import regenerate_report
from adaptive_late_interaction_retrieval.utils.config import load_config
from adaptive_late_interaction_retrieval.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate markdown report from results.json")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    report_path = regenerate_report(config)
    print(report_path)


if __name__ == "__main__":
    main()
