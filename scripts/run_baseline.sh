#!/usr/bin/env bash
# Single-worker baseline run. Establishes the per-worker ceiling.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m src.main benchmark \
  --config config.yaml \
  --override 'swarm.workers=[1]' \
  --tag baseline
