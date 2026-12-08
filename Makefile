PYTHON ?= python
VENV_PY := $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,$(PYTHON)))

.PHONY: help setup lint format typecheck test data reproduce reproduce-fast tables figures clean

help:
	@echo "Available targets:"
	@echo "  setup           Install editable package and dev dependencies"
	@echo "  lint            Run ruff and black --check"
	@echo "  format          Format Python code with ruff and black"
	@echo "  typecheck       Run mypy on ecgbio/"
	@echo "  test            Run pytest suite"
	@echo "  data            Download and prepare datasets"
	@echo "  reproduce-fast  Run fast CI/CPU end-to-end reproduction"
	@echo "  reproduce       Run full paper experiments, tables, and figures"
	@echo "  tables          Generate CSV and LaTeX tables"
	@echo "  figures         Generate 300 dpi PNG and PDF/SVG figures"
	@echo "  clean           Remove temporary caches"

setup:
	$(VENV_PY) -m pip install -e ".[dev]"

lint:
	$(VENV_PY) -m ruff check ecgbio tests scripts
	$(VENV_PY) -m black --check ecgbio tests scripts

format:
	$(VENV_PY) -m ruff check --fix ecgbio tests scripts
	$(VENV_PY) -m black ecgbio tests scripts

typecheck:
	$(VENV_PY) -m mypy ecgbio

test:
	$(VENV_PY) -m pytest

data:
	$(VENV_PY) scripts/download_data.py

reproduce-fast:
	$(VENV_PY) scripts/run_all_experiments.py --fast

reproduce:
	$(VENV_PY) scripts/run_all_experiments.py
	$(VENV_PY) scripts/make_tables.py
	$(VENV_PY) scripts/make_figures.py

tables:
	$(VENV_PY) scripts/make_tables.py

figures:
	$(VENV_PY) scripts/make_figures.py

clean:
	$(VENV_PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
