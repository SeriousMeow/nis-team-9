#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python src/scripts/generate_experiments.py > /dev/null
python -m src.main run --format json --report artifacts/reports/full.json

echo "Finished. Results in ./artifacts/experiments/"
