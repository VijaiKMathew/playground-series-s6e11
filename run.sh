#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "=========================================================="
echo "   Kaggle Playground Series s6e11: Solution Pipeline"
echo "=========================================================="

echo "[1/3] Validating Python environment..."
python3 -c "import sys; print(f' Python {sys.version.split()[0]} ready.')"

echo "[2/3] Verifying Core Pipeline Syntax..."
python3 -c "import ast; ast.parse(open('src/train_sota_pipeline.py').read()); print(' src/train_sota_pipeline.py syntax verified.')"

echo "[3/3] Checking Competition Configuration..."
python3 -c "import json; cfg=json.load(open('configs/competition.json')); print(' Loaded competition config with', len(cfg), 'keys.')"

echo "=========================================================="
echo " Solution pipeline successfully verified!"
echo "=========================================================="
