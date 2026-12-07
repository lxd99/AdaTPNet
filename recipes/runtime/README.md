# Runtime measurement

This directory contains the commands behind the runtimes in Table I and Section VI-A of the manuscript. This file records the protocol, including details that the manuscript does not state.

## Measured quantity

The runtime is the test-split inference time, i.e., the time to score every test query against its TGB negatives and compute the MRR. The time to bring the maintained states (memories, neighbor buffers) to the start of the test split is excluded. Each reported value is the mean over three seeds on one NVIDIA RTX 3090 (24 GB).

## TPNet and AdaTPNet

`TPNet_vs_AdaTPNet.sh` times TPNet and AdaTPNet back to back with the same backbone checkpoint on the same GPU:

```bash
OUT=results/runtime_clean MAX_LOAD=60 bash recipes/runtime/TPNet_vs_AdaTPNet.sh
```

## Baselines

`baselines.sh` times the eight baselines of Table I with randomly initialized parameters, because their inference cost does not depend on the parameter values.

| Baselines | Script |
| --- | --- |
| DyRep, TGAT, TGN, GraphMixer, DyGFormer | `baselines/DyGLib/measure_runtime_DyGLib.py --load_best_configs` |
| TNCN | `baselines/TNCN/measure_runtime_TNCN.py --load_best_config` |
| CTAN | `baselines/CTAN/measure_runtime_CTAN.py` |
| HyperEvent | `baselines/HyperEvent/measure_runtime_HyperEvent.py` |

Results are written to `results/runtime_baselines/<method>_<dataset>_seed<k>.json` and logs to `runs/runtime_baselines/`. `python scripts/summarize_runtime.py` prints the values of Table I. Existing result files are skipped, so `baselines.sh` can be interrupted and restarted.

### Load control

- Each GPU runs one job at a time, and each job waits until the 1-minute load average of the machine drops below `MAX_LOAD` (default 60).
- Dataset loading is serialized across jobs with the file lock `RUNTIME_LOAD_LOCK` (`shared_utils/runtime_lock.py`). TGAT and GraphMixer spend most of their inference time on CPU neighbor sampling, with GPU utilization close to zero, and loading a large dataset such as tgbl-comment or tgbl-flight in another process slowed TGAT down by a factor of about 7.

### Evaluation batch size of the DyGLib baselines

The evaluation batch size is the number of test queries (positive links) scored in one forward pass. Each query is scored together with all its TGB negatives, so a batch of `b` queries contains `b(1+N)` candidate links, where `N = 999` on tgbl-wiki and `N = 20` on tgbl-coin, tgbl-comment, and tgbl-flight.

- tgbl-coin, tgbl-comment, tgbl-flight: batch size 200 for all DyGLib baselines.
- tgbl-wiki: each DyGLib baseline uses the batch size with the shortest test time in {1, 5, 10, 20}. The values are hard-coded in `WIKI_BS` in `baselines.sh`.

The tgbl-wiki values come from `baselines_wiki_batch_sweep.sh`, run on an otherwise idle machine on 2026-11-16. Each setting timed the same leading test queries of seed 0: 200 queries, or 100 for GraphMixer. The sweep stops at 20 because TGAT already runs out of GPU memory at 20. Minutes for the timed queries:

| Model | 1 | 5 | 10 | 20 | Used |
| --- | --- | --- | --- | --- | --- |
| TGAT | 0.815 | 0.804 | **0.798** | out of memory | 10 |
| GraphMixer (100 queries) | 0.182 | **0.151** | 0.305 | 2.379 | 5 |
| DyGFormer | 0.983 | **0.975** | 0.993 | 1.017 | 5 |
| DyRep | 0.088 | 0.051 | 0.045 | **0.044** | 20 |
| TGN | 0.085 | 0.051 | 0.048 | **0.046** | 20 |

TGAT and DyGFormer are insensitive to the batch size, whereas GraphMixer becomes about 16 times slower at 20 than at 5. A sweep must be run on an idle machine: concurrent jobs slow the CPU-bound models unevenly, and an earlier sweep under load was discarded. The logs of the adopted sweep are in `runs/runtime_baselines/wiki_batch_sweep/`.

TNCN, CTAN, and HyperEvent use the configurations of their official implementations. CTAN uses one iteration, the smallest value in its official TGB grid.

### Reruns

| Script | Reason | Superseded results |
| --- | --- | --- |
| `baselines_retry_20261124.sh` | The nine jobs of the GPU 4 queue failed on 2026-11-17 because the GPU became unavailable. They were rerun sequentially on GPU 6. | none |
| `baselines_rerun_20261125.sh` | The retry of DyRep on tgbl-flight, seed 1, shared its GPU with another user (137.9 min against 104.2 and 112.5 min for the other seeds). | `results/runtime_baselines/superseded_20261125/` |
| `baselines_rerun_dygformer_wiki_20261125.sh` | DyGFormer on tgbl-wiki was slowed by concurrent jobs (about 3 s per batch against 1.46 s on an idle machine). | `results/runtime_baselines/superseded_20261125/` |
| `baselines_rerun_dyrep_flight_20261127.sh` | DyRep on tgbl-flight, seeds 0 and 2, rerun on an idle GPU so that all three seeds are measured under the same conditions. | `results/runtime_baselines/superseded_20261127/` |

## Temporal graph heuristics

`baselines_heuristics.sh` times the top dataset-specific temporal graph heuristics from the TGB leaderboard (Cornell et al., ICLR 2025 Workshops, vendored from `king/graph-heuristics` under `baselines/Heuristics/`):

- `tgbl-wiki`: `LocalGlobalRecencyComboTracker` (`LocalGlobal`)
- `tgbl-coin`: `LocalRecencyLocalPopularityTracker` (`LocalRecencyLocalPopularity`)
- `tgbl-comment`: `GlobalRecencyTracker` (`GlobalRecency`)
- `tgbl-flight`: `LocalRecencyLocalPopularityTracker` (`LocalRecencyLocalPopularity`)

Protocol matches the neural baselines: `train` and `val` splits are replayed without timing, and only the `test`-split scoring against the TGB negative sampler and `Evaluator` (plus online test updates) is timed on CPU, averaged over three independent runs (`results/runtime_heuristics/`).
