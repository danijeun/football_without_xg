# Football Without xG: one command per task. Run `make help` for the list.

VENV   ?= .venv
PYTHON ?= $(VENV)/bin/python
# The machine oversubscribes threads without this; results do not depend on it.
export OMP_NUM_THREADS ?= 4

REPORT_FLAGS = -H reports/templates/preamble.tex --pdf-engine=xelatex \
	-V geometry:margin=0.9in -V fontsize=11pt \
	-V colorlinks=true -V linkcolor=black -V urlcolor=black

.PHONY: help setup data reproduce prior_work m4 report_m4 test lint format report clean

help:  ## List commands
	@grep -E '^[a-z_]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-11s %s\n", $$1, $$2}'

setup:  ## Create .venv, install pinned requirements and the project package
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e ".[dev]"
	-$(VENV)/bin/nbstripout --install --attributes .gitattributes

data:  ## Download the exact Kaggle versions into data/raw and verify checksums
	$(PYTHON) scripts/download_data.py

reproduce:  ## Rerun every baseline and write results/metrics.csv
	$(PYTHON) experiments/milestone2/baselines.py

prior_work:  ## Rerun the audit of the four reviewed Kaggle notebooks
	$(PYTHON) experiments/prior_work/rerun_prior.py
	$(PYTHON) experiments/prior_work/rerun_daniel9348597.py
	$(PYTHON) experiments/prior_work/rerun_similarity.py

m4:  ## Milestone 4: rerun the two new Kaggle notebooks, every experiment and the figures
	$(PYTHON) experiments/prior_work/rerun_kaggle_2026.py
	$(PYTHON) experiments/milestone4/experiments.py
	cd experiments/milestone4 && PYTHONPATH=../.. ../../$(PYTHON) ablation_position.py
	$(PYTHON) experiments/milestone4/figures.py

report_m4:  ## Rebuild the Milestone 4 draft .docx from the results (the final PDF was edited by hand)
	$(PYTHON) reports/milestone4/build_report.py

test:  ## Run the test suite (data tests skip when data/raw is empty)
	$(PYTHON) -m pytest

lint:  ## Check style with ruff
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:  ## Apply ruff fixes and formatting
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

report:  ## Build the Milestone 2 PDF with pandoc and XeLaTeX
	pandoc reports/milestone2/Milestone2_Report.md $(REPORT_FLAGS) -o reports/milestone2/Milestone2_Report.pdf

clean:  ## Remove caches and build leftovers (keeps data and results)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache *.egg-info build dist
