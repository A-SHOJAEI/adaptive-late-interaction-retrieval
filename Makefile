CONFIG ?= configs/default.yaml
PYTHONPATH := $(CURDIR)/src

.PHONY: setup data train eval report all clean

setup:
	pip install --upgrade pip setuptools wheel
	pip install -r requirements.txt

data:
	PYTHONPATH=$(PYTHONPATH) python scripts/download_data.py --config $(CONFIG)

train:
	PYTHONPATH=$(PYTHONPATH) python scripts/train.py --config $(CONFIG)

eval:
	PYTHONPATH=$(PYTHONPATH) python scripts/evaluate.py --config $(CONFIG)

report:
	PYTHONPATH=$(PYTHONPATH) python scripts/report.py --config $(CONFIG)

all: data train eval report

clean:
	rm -rf artifacts/checkpoints artifacts/indexes artifacts/results.json artifacts/report.md artifacts/training_summary.json
	rm -rf data/processed/*
