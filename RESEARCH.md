> **Follow-up** · [Five forecast horizons and two real classification datasets](docs/field-study.md). The fixed-model study below remains the reference for the original 96-hour comparison.

# Does a routed graph model improve multivariate forecasts?

**The strongest forecast in this study came from ridge regression.** Learning a correction on top of ridge reduced GRAFT-Net's mean test error by 6.3% on ETTh1 and 11.2% on ETTh2 compared with predicting directly. The corrected model still trailed standalone ridge. On these two series, start with the linear model.

[Recorded results by seed, channel and lead time](docs/results/ett-study.json) · [Study configuration](configs/forecast_study.yaml) · [Training revision](https://github.com/desenyon/GRAFT-Net/tree/2e803bccaffd9986568a7adc2f7da433afa7de37)

## Results

Test errors are in training-standardized units, averaged over all seven channels and all 96 forecast hours. Lower is better. Neural rows give the mean over seeds 17, 42 and 73, with sample standard deviations for MSE. Each deterministic reference ran once.

| Method | ETTh1 MSE | ETTh1 MAE | ETTh2 MSE | ETTh2 MAE |
| --- | ---: | ---: | ---: | ---: |
| Repeat last observation | 1.29437 | 0.71318 | 0.43166 | 0.42162 |
| Repeat last day | 0.51223 | 0.43330 | 0.39052 | 0.38020 |
| Ridge | **0.36944** | 0.39152 | 0.30394 | 0.36700 |
| Context-centered ridge | 0.36950 | **0.39109** | **0.27144** | **0.33331** |
| Transformer | 0.39479 ± 0.00239 | 0.41823 | 0.30171 ± 0.00438 | 0.35818 |
| GRAFT | 0.39768 ± 0.00338 | 0.41851 | 0.31626 ± 0.01046 | 0.36548 |
| Transformer + ridge | 0.37433 ± 0.00107 | 0.39580 | 0.30442 ± 0.01695 | 0.35849 |
| GRAFT + ridge | 0.37270 ± 0.00070 | 0.39422 | 0.28085 ± 0.01184 | 0.34286 |
| GRAFT + ridge, no utility loss | 0.37188 ± 0.00102 | 0.39338 | 0.29716 ± 0.00928 | 0.35267 |
| GRAFT + ridge, all experts supervised | 0.37268 ± 0.00017 | 0.39409 | 0.29367 ± 0.02072 | 0.35118 |

![Test MSE by hour ahead for four models. Centered ridge and GRAFT plus ridge trace similar curves on ETTh1. The gap widens at longer leads on ETTh2.](docs/results/lead-errors.png)

The direct Transformer beat direct GRAFT on both datasets. Adding the same centered ridge forecast to each reversed their order. On ETTh1, removing the utility objective slightly improved the residual model's mean MSE. On ETTh2, sampled supervision gave the lowest mean neural MSE, with appreciable variation across seeds. The evidence for a routing benefit is mixed.

## Protocol

- Use the hourly [Electricity Transformer datasets](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small). Verify each CSV against its pinned SHA-256. Keep rows 0–8639 for training, 8640–11519 for validation and 11520–14399 for testing. Fit channel means and population standard deviations on training rows only.
- Forecast 96 hours from the previous 336 hours at stride one. Each target interval stays inside its split. A later forecast can use observations already available at its origin. This gives 8,209 training, 2,785 validation and 2,785 test windows per dataset.
- Pool channels as examples for one shared direct ridge projection. Solve the unaveraged normal equations in float64 with penalty 1,000 and no intercept. The centered variant subtracts the observed window mean from inputs and targets and adds it back to forecasts. Validation MSE selects plain ridge on ETTh1 and centered ridge on ETTh2 for the CLI.
- Encode each channel history as one token. Apply per-window normalization and undo it after prediction. Both neural architectures use one layer, width 32, four heads, dropout 0.05, AdamW with learning rate 0.002, batch size 128 and five epochs. Select the earliest minimum validation MSE independently for each run. Test targets never enter fitting or checkpoint selection.
- For residual variants, freeze the centered ridge weights and initialize the neural output projection to zero. Each model starts at the identical linear prediction. GRAFT routes to two of eight experts and normally measures one extra randomly chosen expert per training token. The no-utility control sets `lambda_grad=0`. The full-utility control evaluates all eight experts. All three mix only two at inference.
- The run used one CPU thread on macOS arm64, Python 3.11.17 and PyTorch 2.10.0. GRAFT registers 69,996 parameters including an inactive dense fallback. The Transformer registers 25,632. Ridge adds a fixed buffer of 32,256 coefficients to each residual model. These comparisons use equal training epochs and different compute and parameter budgets.

### Limits

Early pilots compared context lengths of 96, 336 and 720, ridge centering and regularization on validation data. The 336-hour setting was favorable for ridge. Neural pilots also compared direct and residual forecasts. The final matrix used the same context across all methods. This was exploratory work on two related series with one horizon. Overlapping windows share observations, and seed variation measures optimization variability only. The study cannot establish statistical significance, broad forecasting superiority or hardware speedups. Sampling changes both the utility objective and the stream of random numbers used in training.

## Research behind the changes

- [iTransformer](https://arxiv.org/abs/2310.06625) motivates treating channels as tokens. In GRAFT this makes the seven-channel graph independent of lookback length. Each token still carries its full history through a projection.
- [How Good Can Linear Models Be for Time-Series Forecasting?](https://arxiv.org/abs/2606.27282) motivated a closed-form ridge comparison and validation checks on lookback and regularization.
- [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708) motivated testing a per-head sigmoid gate after scaled dot-product attention. The study bundles this change with others and cannot isolate its contribution.
- [Cross-Entropy Guided Routing](https://arxiv.org/abs/2609.37751) studies task-specific feedback to sparse routers. Here the feedback uses first-order expert utility and a sampled candidate set. The extra expert supplies a comparison without changing the prediction mixture.
- [Zoology](https://arxiv.org/abs/2312.04927) motivated a separate single-query associative recall check. This repository uses embedded key/value pairs and a final query, a simpler setting than multi-query language modeling.

## Reproduce

From an [installed checkout](README.md#quickstart), run the following commands.

```bash
python scripts/fetch_ett.py
python scripts/run_forecast_study.py output_dir=outputs/ett-study
python scripts/plot_forecast_study.py outputs/ett-study/study.json outputs/ett-study/lead-errors.png
```

To regenerate the chart offline, substitute `docs/results/ett-study.json` as the input. For a short pipeline check, add `'study.datasets=[ETTh1]' 'study.seeds=[42]' 'study.variants=[graft_ridge]' training.num_epochs=1` to the study command.

The [historical report](docs/historical-report.md) predates repairs to the experiment runner and loss functions. Its figures and conclusions are excluded from this analysis.
