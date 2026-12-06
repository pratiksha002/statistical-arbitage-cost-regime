PY ?= python

.PHONY: setup test all dashboard study data gates run-synthetic run clean

setup:
	$(PY) -m venv .venv
	.venv/bin/pip install -r requirements.txt

test:
	$(PY) -m pytest -q

# Full pipeline: stages are added as they are built (see docs/BUILD_ORDER.md)
all:
	@echo "Pipeline not implemented yet. See docs/BUILD_ORDER.md"

dashboard:
	streamlit run dashboard/app.py

study:
	python experiments/synthetic_study.py

gates:
	python experiments/gate_comparison.py

data:
	python scripts/download_universe.py

run-synthetic:
	python scripts/run_walkforward.py --synthetic

run:
	python scripts/run_walkforward.py

clean:
	rm -rf results/* figures/* data/processed/*
	touch results/.gitkeep figures/.gitkeep data/processed/.gitkeep
