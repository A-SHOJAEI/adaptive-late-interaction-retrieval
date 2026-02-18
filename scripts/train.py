#!/usr/bin/env python3
from __future__ import annotations

import argparse

from adaptive_late_interaction_retrieval.training.pipeline import run_training
from adaptive_late_interaction_retrieval.utils.config import load_config
from adaptive_late_interaction_retrieval.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Train retriever experiments")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
