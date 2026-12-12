# Changelog

All notable changes to GRAFT-Net are documented here.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## 0.3.0 — 2026-12-12

- Fit and replay regular CSV series, combine delayed model errors per channel and export marginal forecast bands.
- Add five-horizon ETT backtests, paired block bootstrap intervals and a linear-only control.
- Train, evaluate and predict FordA sensor records and variable-sized IMDB-BINARY graphs.
- Compare six GRAFT variants across three seeds and audit validation decisions against all experts.
- Add two-worker replay tests, activation checkpointing, gradient accumulation, early stopping and chunked inference.
- Stabilize MPS recomputation and layer normalization. Exercise container training and evaluation without network access.

## 0.2.0 — 2026-12-12

- Add sparse expert dispatch, sampled utility supervision, measured top-k balance,
  gated scaled dot-product attention and bilinear edge scores.
- Support verified ETTh1 and ETTh2 data, channel tokens, ridge forecasts,
  learned residuals and CSV inference in original units.
- Publish a three-seed comparison with lead-wise and per-channel errors.
- Add associative recall and edge-dependent classification controls.
- Save validation-selected checkpoints and MPS random state.

- Route train/evaluate/ablation/benchmark commands through actual configured tasks
  and registered backbones; persist resolved configuration and run evidence.
- Add task gradients to hard top-k topology through a straight-through estimator,
  detached first-order routing utility supervision across every GRAFT block,
  padding-aware auxiliaries, and explicit disabled-mechanism losses.
- Correct topology entropy regularization and per-token utility KL normalization.
- Add sample-weighted evaluation, task metrics, AdamW warmup, optional tracking,
  and metadata-rich optimizer/RNG checkpoints with tested exact CPU resume.
- Add real CLI, gradient, ablation, baseline, reproducibility and padding regressions.
- Replace unsupported README/reproducibility claims with implementation contracts;
  distinguish recorded figures from explicitly labeled artificial demonstrations.
- Make lint, formatting, type checking and package-build checks executable.

## [0.1.0] — 2026-03-11

### Added

#### Architecture
- `PredictiveAttention` module: multi-head attention with queries computed from a predicted future latent state (H1).
- `LatentTopologyModule`: soft adjacency edge scoring, top-k sparsification, and degree-normalized message passing (H3).
- `GradientRoutedExperts`: Mixture-of-Experts with gradient-utility-supervised routing (H2).
- `GraftBlock`: full GRAFT layer composing all three mechanisms with residual connections and layer norms.
- `GraftNetBackbone`: N-layer stacked GraftBlock with positional embeddings.
- Task heads: `SequenceClassificationHead`, `ForecastingHead`, `GraphClassificationHead`.

#### Baseline Models
- `StandardTransformer`: vanilla `nn.TransformerEncoder` baseline.
- `MoETransformer`: MoE baseline with similarity routing (no gradient supervision).
- `GraphTransformer`: explicit adjacency + message passing baseline.
- `build_model()` registry for all models.

#### Task Models
- `SequenceClassificationModel` (H1 + H2 + H3 full pipeline).
- `TimeSeriesForecastingModel` with input projection.
- `GraphPredictionModel` (node-feature-as-sequence).

#### Losses
- `future_prediction_loss`: MSE between predicted and ground-truth future states.
- `gradient_prediction_loss`: MSE between predicted and actual gradient norms.
- `topology_entropy_loss`: penalises over-concentrated adjacency distributions.
- `load_balance_loss`: squared deviation from uniform expert load.
- `compute_total_loss()`: weighted combination of all losses.

#### Training & Evaluation
- `Trainer` with AMP, gradient clipping, MLflow tracking, and checkpointing.
- `Trainer.for_smoke_test()` factory for fast integration testing.
- `Evaluator` class for inference-only evaluation.

#### Configuration (Hydra)
- Root `configs/config.yaml` with model / compute / task defaults.
- `configs/model/graft_net.yaml`: full model hyperparameters.
- `configs/compute/local.yaml` and `scale.yaml`.
- `configs/task/sequence_classification.yaml`, `time_series_forecasting.yaml`, `graph_prediction.yaml`.
- `configs/ablation/no_predictive_attention.yaml`, `no_latent_topology.yaml`, `no_gradient_routing.yaml`, `no_topology_no_routing.yaml`.
- `configs/baseline/transformer.yaml`, `moe_transformer.yaml`, `graph_transformer.yaml`.

#### Visualization
- `plot_training_curves` — loss/metric line plots.
- `plot_topology_graph` — networkx adjacency visualisation.
- `plot_routing_heatmap` — expert routing score imshow.
- `plot_gradient_utility` — predicted vs actual gradient utility scatter.

#### Scripts
- `scripts/train.py` — Hydra-powered CLI training entry point.
- `scripts/evaluate.py` — evaluation entry point with checkpoint loading.
- `scripts/run_ablation.py` — automated 5-variant ablation matrix.
- `scripts/run_benchmarks.py` — 4-model × 3-task benchmark table.
- `scripts/generate_figures.py` — all paper figures.

#### CI / CD
- GitHub Actions workflow: lint (ruff + mypy), test suite (pytest --cov), smoke tests.
- `Dockerfile` for reproducible containerised execution.

#### Tests
- 16 unit test modules (one per source module).
- 3 integration tests: ablation config matrix, end-to-end smoke, viz output.
- Coverage threshold: 75%.

#### Documentation
- `docs/plans/2026-03-11-graft-net-v0.1.0-master-plan.md` — comprehensive 18-skill master plan.
- `docs/reproducibility.md` — exact reproduction commands.
- `README.md` — quickstart, architecture overview, hypothesis table.

---

[0.1.0]: https://github.com/desenyon/GRAFT-Net/releases/tag/v0.1.0
