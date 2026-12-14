#!/usr/bin/env bash
# Minimum-cost oracle from stored test logits (Section IV, Fig. 2(b)). Run from the repo root.
set -euo pipefail
python -m scripts.oracle_refinement --seeds 0 1 2 --output results/oracle/oracle_refinement.json
python result_summary/oracle_refinement.py
