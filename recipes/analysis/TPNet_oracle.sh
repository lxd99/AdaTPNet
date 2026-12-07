#!/usr/bin/env bash
# Oracle analysis of how many candidates need the embedding refinement (Section IV, Fig. 2(c); plot with result_summary/oracle_refinement.py), from the stored test logits.
python -m scripts.oracle_refinement --seeds 0 1 2 --output results/oracle/oracle_refinement.json
