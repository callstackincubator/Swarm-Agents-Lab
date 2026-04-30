#!/usr/bin/env bash
# Full sweep across swarm sizes for every model in models.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m src.main sweep \
  --models models.yaml \
  --max-workers 32 \
  --tag sweep
