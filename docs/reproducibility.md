# Reproducibility and experiment evidence

The default test suite runs offline. The [forecasting study](../RESEARCH.md) records the separate real-data protocol and links to the per-seed evidence. The [historical report](historical-report.md) predates the experiment repairs.

## Environment

Use Python 3.11+ in an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m pip freeze > outputs-environment.txt
```

`requirements.txt` pins direct dependencies, not every transitive dependency or platform-specific wheel. Editable installation should keep compatible pins, but always record the final environment. CPU validation is the reference; this project does not promise identical results across PyTorch versions, devices or operating systems.

## Offline verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg pytest \
  --cov=graft_net --cov-report=term-missing --cov-fail-under=75
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/graft_net --ignore-missing-imports
python -m build
```

The suite uses generated tensors and temporary directories. MLflow is off unless explicitly enabled. The CLI regression tests construct all three task datasets and all four registered backbones, run actual optimization, and compare reconstructed evaluation results.

## Reproduce a smoke run and evaluation

```bash
python scripts/train.py compute=smoke seed=42 output_dir=outputs/repro
python scripts/evaluate.py checkpoint=outputs/repro/checkpoint_step3.pt \
  output_dir=outputs/repro-evaluation
python scripts/train.py compute=smoke resume_from=outputs/repro/checkpoint_step3.pt \
  training.num_epochs=1 output_dir=outputs/repro-resume
```

The smoke profile has three training batches per epoch. Other batch/sample settings produce different checkpoint step numbers; use the path printed at the end of the run.

`config.yaml`, `model_config.json`, `history.json`, and `metrics.json` identify what actually ran. For ordinary runs, metadata includes the Git revision and dirty status, actual backbone class, task, seed, parameter count, Python/PyTorch version, and device. The checkpoint stores the resolved experiment configuration and epoch-boundary state. A direct custom `Trainer` without experiment metadata still requires explicit model and loader reconstruction.

## Seeds, splits and continuation

- The root seed defaults to 42 and feeds the model seed; `model.seed` can be explicitly overridden.
- Python and PyTorch RNG are initialized before construction. Synthetic data uses its own PyTorch generator.
- A single generated population shares the same class offsets, then disjoint train and validation subsets are selected using `seed + 1`.
- A separate `seed + 2` generator shuffles training data. Architecture-specific initialization cannot alter its sample order.
- Validation is not shuffled and uses a separate generator.
- Format-v2 checkpoints save optimizer, scheduler, scaler, epoch, step, history and relevant RNG states. The regression suite checks exact CPU parameter equality after uninterrupted versus resumed epochs.
- Guarantees do not extend to mid-epoch restart, changing the number of workers, custom stochastic data-worker state, device changes, or library upgrades.

## Comparisons

```bash
python scripts/run_ablation.py compute=smoke ablation.num_epochs=1 \
  output_dir=outputs/repro-ablations
python scripts/run_benchmarks.py compute=smoke benchmark.num_epochs=1 \
  output_dir=outputs/repro-benchmarks
```

Sweep results include configuration and per-run evidence. Increase budgets and repeat with explicit seeds only after smoke checks. For the chronological held-out comparison, run `scripts/run_forecast_study.py` after `scripts/fetch_ett.py`. The study reports seed dispersion without budget matching or confidence intervals. The `no_gradient_routing` control changes the expert architecture to a dense FFN; `lambda_grad=0` is the narrower supervision-only control.

Plot recorded history with:

```bash
python scripts/generate_figures.py --history outputs/repro/history.json \
  --output-dir outputs/repro/figures
```

`--demo` generates clearly labeled artificial examples and must not be cited as experiment evidence.

## Distributed training and memory controls

The [two-worker example](../README.md#train-on-two-workers) uses torchrun with a fixed loopback address. On this Mac, standalone rendezvous could stall during IPv6 address lookup. Choose an unused port. Linux users should replace `lo0` with `lo` for single-host CPU launches. Multi-host runs require a reachable rendezvous address and network interface.

- The batch size is local. The effective maximum examples per update are `workers × batch_size × accumulation_steps`. Incomplete groups flush at each epoch boundary. The optimizer clips averaged gradients once per update and the warmup counts successful updates. Batch-dependent losses such as expert balance are computed per microbatch.
- Workers use different deterministic sampling streams per epoch. DistributedSampler can repeat samples to equalize shard lengths. Workers synchronize gradients on each microbatch and use the same reduced validation loss for early stopping. Rank zero saves unwrapped model weights. Data-parallel training replicates parameters and optimizer state on every worker.
- For an additional epoch use the same launcher with `compute=scale resume_from=outputs/scale96/checkpoint_step32.pt training.num_epochs=1 output_dir=outputs/continued`. The saved training settings apply. Fixed-world-size CPU replay is tested with two Gloo workers. CUDA AMP and NCCL require separate hardware verification.
- Set `training.patience=3` to stop after three consecutive epochs without a lower validation task loss. Set `model.activation_checkpointing=true` to recompute GRAFT blocks during backward. These settings are independent.
- For GRAFT in evaluation mode with gradients disabled, `model.inference_chunk_size=128` limits pairwise work buffers to 128 receiver rows when the input is longer. Query tiling still attends to every key. Supplied adjacency remains dense. Tiled topology returns empty adjacency tensors and preserves mean degree and entropy. Leave the setting null to retain complete adjacency diagnostics. Training always uses the full calculation.

### Profile an isolated CPU process

```bash
python scripts/profile_inference.py
python scripts/profile_inference.py --chunk 128
```

Each command builds the same seeded, two-layer, width-64 classifier with one 2,048-token example, warms it up once and times five predictions. Compare [full](results/profile-full.json) and [chunked](results/profile-128.json) measurements. On this Mac, peak process RSS went from 363.6 to 220.4 MiB and logits matched exactly. Median times were 152 and 80 ms with substantial variability. Process RSS includes Python and PyTorch. Device memory and throughput on other systems may differ.

### Offline container smoke

```bash
docker build -t graft-net:local .
docker run --rm --network none graft-net:local
```

Building downloads packages. The image runs the recall smoke profile as a non-root user, writing under `/workspace/outputs`. The CI job also reloads the best checkpoint inside the same network-disabled container.
