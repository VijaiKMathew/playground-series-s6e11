SHELL := /bin/bash
PYTHON := python3

.PHONY: help setup verify test report clean all

help:
	@echo "================================================================================"
	@echo " Playground Series s6e11: Tabular Pipeline Automation"
	@echo "================================================================================"
	@echo "  make setup     - Install dependencies via uv / pip"
	@echo "  make verify    - Run 1-command verification suite (bash run.sh)"
	@echo "  make test      - Test core pipeline syntax"
	@echo "  make report    - Open interactive HTML solution preview"
	@echo "  make clean     - Remove temporary caches and pycache"
	@echo "  make all       - Run complete verification pipeline"
	@echo "================================================================================"

setup:
	uv pip install -r requirements.txt || pip install -r requirements.txt

verify:
	bash run.sh

test:
	$(PYTHON) -c "import ast; ast.parse(open('src/train_sota_pipeline.py').read()); print('✓ train_sota_pipeline.py AST verified.')"

report:
	open index.html || xdg-open index.html || echo "Preview located at index.html"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

all: verify test
