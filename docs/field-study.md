# GRAFT-Net field study

The question for forecasting was whether recent errors should change the weight assigned to each model. For classification we asked whether the same GRAFT architecture helps with real signals and variable-sized graphs. We report all planned horizons, both periods and all model seeds, including failures.

## Forecasting with delayed observations

[Raw errors, interval scores, channel weights and source revision](results/adaptive.json) · [Evaluation code](../scripts/run_adaptive_study.py) · [Earlier fixed-model study](../RESEARCH.md)

![Forecast skill differences and observed marginal coverage](results/adaptive.png)

The adaptive mixture had lower standardized mean squared error than validation-selected ridge in 8 of 10 first-period comparisons and 7 of 10 later-period comparisons. Five paired intervals lay entirely below zero. Fifteen crossed zero. These comparisons share data and are exploratory.

| Data | Hours | First ridge | First adaptive | Later ridge | Later adaptive | Coverage, first / later |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 24 | 0.31739 | 0.30609 | 0.39588 | 0.38719 | 90.2% / 89.2% |
| ETTh1 | 96 | 0.36944 | 0.36568 | 0.48899 | 0.47940 | 89.9% / 88.7% |
| ETTh1 | 192 | 0.40316 | 0.40272 | 0.53651 | 0.53098 | 89.1% / 88.9% |
| ETTh1 | 336 | 0.43086 | 0.42286 | 0.59129 | 0.59215 | 88.6% / 88.4% |
| ETTh1 | 720 | 0.45911 | 0.41867 | 0.70867 | 0.71948 | 89.7% / 86.8% |
| ETTh2 | 24 | 0.16412 | 0.16346 | 0.11675 | 0.11387 | 88.8% / 90.5% |
| ETTh2 | 96 | 0.27144 | 0.27071 | 0.15991 | 0.15873 | 86.8% / 90.8% |
| ETTh2 | 192 | 0.33346 | 0.33431 | 0.18768 | 0.18682 | 84.6% / 90.5% |
| ETTh2 | 336 | 0.35752 | 0.36113 | 0.20822 | 0.20966 | 82.2% / 90.7% |
| ETTh2 | 720 | 0.38425 | 0.38054 | 0.24947 | 0.24292 | 80.0% / 93.6% |

**Where the gain comes from.** Across the 20 settings, giving each equal weight, mean MSE was 0.35671 for selected ridge, 0.36949 for one-epoch GRAFT plus ridge, 0.35233 for the linear mixture and 0.35237 for the mixture with GRAFT. The neural expert improved the mixture in eight settings. GRAFT plus ridge alone lost to selected ridge in every setting. The simpler mixture is the practical default. The large gain on ETTh1 at 720 hours reversed on later data.

### Protocol

- Each [ETT](https://github.com/zhouhaoyi/ETDataset) hourly file has seven channels. Fit all scaling and candidate coefficients using rows `[0,8640)`. Use `[8640,11520)` for warm-up and ridge selection. Score targets entirely within `[11520,14400)` and `[14400,17420)` separately. These are zero-based row offsets. The second period was outside the earlier study. Forecasts use 336 hours of context, advancing one hour at a time.
- Fit centered and raw shared ridge models, a shorter 96-hour centered model, channel-specific coefficients shrunk toward the shared solution, a mean by hour of day and persistence. The optional seventh candidate is one epoch of GRAFT residual training at seed 42. Choose the reference ridge centering by validation MSE for each dataset and horizon.
- [Work on feedback delay](https://arxiv.org/abs/2610.12232) motivated explicit accounting for unrevealed outcomes. Every 24 hours, the [router](../src/graft_net/models/adaptive.py) uses up to 672 past origins whose **entire** horizon is observed. It fits nonnegative weights summing to one per channel, shared across leads, with a penalty toward centered ridge. Pilot shrinkage values were 0.01, 0.03 and 0.1 on the last 1,440 validation hours at horizon 96. We used 0.1 throughout. Neither period resets adaptation. Earlier test observations become available as time passes.
- [Research on multi-step uncertainty](https://arxiv.org/abs/2410.13115) informed the evaluation. Our empirical bands use past absolute errors of issued forecasts separately for each channel and lead. For nominal coverage q, use order statistic `ceil((n+1)q)`. This is marginal calibration. Serial dependence and changing conditions preclude a promised coverage level. Observed coverage ranged from 80.0% to 93.6% for nominal 90% bands. The JSON also reports width and interval score.
- The [paired bootstrap](../src/graft_net/eval/backtest.py) draws 2,000 circular moving-block samples of per-origin MSE differences, with seed 1337 and block length `max(168, horizon)`. The bars give 2.5th and 97.5th percentiles. At long horizons only a few blocks fit. These descriptive intervals have no multiple-testing correction. The two datasets are related and the neural runs use a single seed.

## Sensor and graph classification

[Three-seed comparison](results/classification.json) · [Six GRAFT variants](results/ablations.json) · [Data transforms and splits](../src/graft_net/data/classification.py)

The same 32-wide, one-layer configuration trained for 12 epochs with seeds 17, 42 and 73. The best validation loss selects each checkpoint. Scores are held-out accuracy with sample standard deviation across training seeds. Split variability is outside this estimate. Parameter counts and compute differ by architecture.

- [FordA](https://github.com/hfawaz/cd-diagram/tree/1b48b4b2ff262de502757db357d1247d56fdc068/FordA) uses the supplied 1,320-record test set and a stratified split of the training file into 3,242 training and 359 validation records. Each 500-sample record yields 17 Hann-windowed frames of 100 samples with stride 25. The 51 log-magnitude spectrum features per frame are shared with the Transformer control. This is whole-record classification.
- [IMDB-BINARY](https://chrsmrrs.github.io/datasets/docs/datasets/) uses the [pinned GIN archive](https://github.com/weihua916/powerful-gnns/tree/9a2ce8ac3e99278307093a464a95caf0fb04b602). We assign whole groups of identical sorted degree sequences to splits. This keeps isomorphic copies together and can group distinct graphs. The train, validation and test sets contain 800, 100 and 100 graphs with balanced labels. Node features encode log degree, degree fraction, local clustering and log node count. Both models receive edges. The grouped split differs from random cross-validation.
- Both splits use seed 1337 independently of model initialization. Test labels never participate in optimization or checkpoint selection. The component study reuses these held-out records, so architectural comparisons remain exploratory.

| Model | FordA accuracy (%) | IMDB accuracy (%) | FordA router | IMDB router |
| --- | ---: | ---: | ---: | ---: |
| Transformer / Graph Transformer | 96.72 ± 0.22 | 59.00 ± 4.36 | — | — |
| GRAFT, one probe | 96.89 ± 0.59 | 60.00 ± 6.24 | 46.3% / 64.7% | 48.1% / 73.8% |
| Current-state queries | 96.19 ± 0.62 | 61.00 ± 4.36 | 46.4% / 66.3% | 26.5% / 42.2% |
| No graph layer | 96.52 ± 0.27 | 63.00 ± 1.00 | 56.4% / 70.1% | 16.8% / 39.3% |
| Dense FFN | 96.94 ± 0.61 | 62.67 ± 0.58 | — | — |
| No utility loss | 97.02 ± 0.12 | 58.33 ± 6.03 | 28.4% / 46.6% | 29.7% / 37.6% |
| All-expert targets | 96.57 ± 0.23 | 61.33 ± 7.23 | 57.1% / 73.8% | 42.0% / 62.9% |

**Router columns** give the validation fraction where the top router score matches the highest gradient proxy, followed by the fraction where that expert appears in the two selected slots. Uniform random selection gives 12.5% and 25%. The [diagnostic pass](../src/graft_net/eval/diagnostics.py) computes all eight expert outputs with dropout disabled and discards tokens with tied maxima. It uses the task gradient at the model’s own mixture output. This is agreement with a local proxy, with no counterfactual retraining.

Utility supervision raised proxy agreement relative to disabling the utility loss on both tasks. It gave mixed accuracy changes. On FordA the highest observed mean belonged to the model with utility supervision off. On IMDB the highest mean came from removing graph aggregation. Its node features still encode graph structure. Disabling mechanisms changes the work performed and may change the dropout and sampling streams. These comparisons do not establish a reliable winner.

## Reproduce from the checkout

```bash
python scripts/fetch_ett.py
python scripts/run_adaptive_study.py --output outputs/adaptive
python scripts/plot_adaptive.py outputs/adaptive/adaptive.json outputs/adaptive.png

python scripts/fetch_classification.py
python scripts/run_classification_study.py --output outputs/classification
python scripts/run_classification_study.py --ablate --output outputs/ablations-real
python scripts/generate_figures.py --checkpoint outputs/classification/forda/graft_net/42/best.pt \
  --output-dir outputs/analysis
```

The 12 classification fits and 36 component fits include six repeated GRAFT reference runs. The adaptive study adds ten individual neural fits. Each JSON records the exact clean Git revision and input hashes. The offline checks recompute seed summaries and check metric consistency without downloading data.
