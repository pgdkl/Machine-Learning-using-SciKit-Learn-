#!/usr/bin/env bash
# Regenerate every report under reports/ from the raw dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
for script in eda benchmark tune feature_importance ablation learning_curve predict_examples; do
    echo "==> analysis/${script}.py"
    "$PYTHON" "analysis/${script}.py"
done
