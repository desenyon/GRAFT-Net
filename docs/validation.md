# GRAFT-Net 0.2.0 validation

The starting commit was `1d7f92a` with 94 passing tests. Local validation used macOS arm64, Python 3.11.17, PyTorch 2.10.0 and the pinned direct dependencies in `requirements.txt`.

| Check | Observed outcome |
| --- | --- |
| Offline pytest suite | 122 passed, 91.62% source coverage |
| Ruff lint and format | Passed, 109 files checked for formatting |
| mypy | Passed, 58 source files |
| Dependency consistency | `uv pip check` passed |
| Package builds | Wheel and source distribution built. The recall training CLI from the extracted distribution completed one epoch using the installed wheel. |
| Apple Silicon | Efficient preset trained one MPS smoke epoch, saved and resumed to step 6 |
| Reproducibility | Bitwise CPU resume checked with full and sampled supervision. Earlier format-v2 config reconstruction tested. |
| Real data | Fetched both pinned ETT files and verified SHA-256. Ran 18 neural fits and four deterministic references on each dataset. |
| Forecasting | Both ridge variants and the neural CLI wrote 96 future hours. Reconstructed ETTh1 seed 42 GRAFT + ridge test MSE was 0.37350022. |
| Structural controls | With the README settings, recall and edge match reached 100% synthetic validation accuracy. Removing topology on edge match yielded 52.7%. |

The [study](../RESEARCH.md) identifies its exact training revision. Its [machine-readable evidence](results/ett-study.json) is covered by an offline test that checks the seed matrix, aggregates, channel errors, lead-wise errors and dataset hashes. Tests also count expert evaluations, compare sparse and dense outputs and gradients, and verify adjacency sensitivity and relabeling invariance.

CUDA AMP, distributed execution, exact MPS continuation, and end-to-end acceleration were not established. The previous validation record below concerns the earlier experiment runner.

## Earlier experiment runner validation

This records functional checks for the experiment/gradient upgrade, not model-quality results.

## Baseline

The starting revision was `fac77abcb4a166bdb05f25538c54b874cd86859c`.

- 47 existing tests passed; coverage was 83.95%.
- The then-installed Ruff reported 105 lint findings and 35 files needing formatting.
- The then-installed mypy reported 13 errors in configuration/registry code.
- Added regressions reproduced incorrect task dispatch, ignored configuration, absent topology task gradients, self-targeted router supervision, ineffective ablation losses, and padding leakage before fixes.

## Final local checks

Reference environment: macOS arm64, Python 3.11.14, PyTorch 2.10.0, Hydra 1.3.2, OmegaConf 2.3.0, pytest 8.4.1, Ruff 0.15.1, mypy 1.19.1. Tests used one CPU thread and generated data.

| Check | Observed result |
| --- | --- |
| Full pytest suite with coverage | 94 passed; 91.75% source coverage |
| `ruff check src tests scripts` | Passed |
| `ruff format --check src tests scripts` | Passed, 96 files |
| `mypy src/graft_net --ignore-missing-imports` | Passed, 53 source files |
| `python -m pip check` | No broken requirements |
| `python -m build --no-isolation` | Wheel and source distribution built |
| Import from built wheel and forecasting smoke epoch | Passed |
| Extracted source distribution's train CLI | Passed; configs/scripts present and checkpoint written |
| Recorded-history figure CLI | Passed in subprocess regression |
| Explicit demo figures | All four labeled demo files generated |
| Optional MLflow 3.10.1 with local SQLite | Finished run; stored seed/config parameters and epoch metrics verified through the client |
| `git diff --check` | Passed |

The integration suite exercises all 12 combinations of task and registered backbone, actual training/evaluation/resume CLI commands, all five ablations and the full benchmark matrix. Assertions check the instantiated classes and saved configuration, not just that a loss is positive.

Gradient tests verify nonzero task-path scorer gradients at topology k=1 and k=2, detached label-dependent routing targets and auxiliary gradients in every block. Further tests cover exact epoch-boundary CPU resume, deterministic data order independent of architecture initialization, sample-weighted uneven batches, disabled auxiliary losses, mask invariance, legacy registry FFN widths, absent Git executables, and half-precision masked topology diagnostics.

## Limits

- No expensive training, real-data accuracy comparison, throughput comparison, multi-seed research study, CUDA AMP or MPS validation was performed.
- The Dockerfile was corrected to include the README required by package metadata, but Docker image build/execution was not run: the local Docker daemon was unavailable.
- CI is configured to use pinned direct dependencies and CPU PyTorch, and to run source checks, coverage, integration smoke tests and package builds. Its result for the pushed revision is reported in the draft PR, rather than assumed here.
