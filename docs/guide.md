[TransAlpha](../README.md) / Experiments · [Data](data.md) · [CSI 300](csi300.md) · [CSI 500](csi500.md)

# Experiment guide

After [installation](../README.md#quick-start), choose [five-seed forecasts](#five-seed-forecasts), [checkpoint replay](#checkpoint-replay), the [full benchmark](#full-study) or the [individual stages](#tune). Run Bash commands from the repository root. Each example uses its own output directory so completed runs stay intact.

## Five-seed forecasts

The study defaults to seeds 42, 43, 44, 45 and 46. Each fit starts independently and uses the same validation rule. Train and evaluate all 14 models and three ablations without portfolio simulation.

```bash
market=csi500  # or csi300
transalpha download --market "$market"
scripts/study.sh --market "$market" --out "runs/forecast-$market" \
  --forecast-only --seeds 42 43 44 45 46 --epochs 5 --patience 2
```

**Extend an existing study.** If seeds 42–44 already have predictions and metrics in `runs/study-$market`, run the following command instead. It reuses those runs and trains only seeds 45 and 46. Use the same data, settings and model list. A checkpoints ZIP alone requires [replay](#checkpoint-replay) first.

```bash
scripts/study.sh --market "$market" --out "runs/study-$market" \
  --forecast-only --seeds 42 43 44 45 46 --reuse-seeds 42 43 44
```

For five completed seeds, use `scripts/summary.sh --market "$market" --out "runs/study-$market" --forecast-only` to create the report once. Both commands write to `<market>/seeds-42-43-44-45-46-forecasts/` under `metrics/` and `plots/`. The existing three-seed and portfolio reports stay intact.

- `per_seed.csv` has one row per model and seed. The tables give the mean and sample SD across independent fits, plus Rank IC for each seed. These runs share the same test period, so the dispersion describes initialization and training variability.
- `ablations.csv` pairs the full model and each ablation by seed before summarizing differences. The heatmap and dendrogram use mean prediction correlations across the same seeds.
- `--forecast-only` needs the plots extra. It skips both portfolio rules, requires no return horizon and works with `--from-checkpoints`.

## Checkpoint replay

Use the 85 checkpoints for your market and download only the test split. For a quick check, append `--models transalpha` to the study command. To reproduce the older three-seed simulations, follow the [v0.5.0 replay guide](https://github.com/xybarnett/TransAlpha/blob/v0.5.0/docs/guide.md#checkpoint-replay).

```bash
market=csi500  # or csi300
out="runs/replay-$market"
transalpha download --market "$market" --split test
base=https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0
curl -fL -o "$market-checkpoints.zip" "$base/$market-checkpoints.zip"
python -m zipfile -e "$market-checkpoints.zip" "$out"
scripts/study.sh --market "$market" --out "$out" --from-checkpoints \
  --forecast-only --seeds 42 43 44 45 46
```

Keep the results archive separate from this output directory. The script reads `checkpoints/<market>/<model>/seed-<seed>/best.pt`, then creates fresh predictions, forecast metrics and figures. Small numerical differences can occur across devices.

<details>
<summary>Earlier three-seed CSI 500 replay check and software versions</summary>

We replayed the three full TransAlpha checkpoints on CPU with `--models transalpha --device cpu`. Each replay used all 3,857 test intervals. For each seed, the absolute differences from CUDA were below 0.000001 for IC, Rank IC, ICIR, Rank ICIR and the Sharpe ratios of both strategies. This check covers inference and portfolio construction. Training from scratch can vary by device.

| Stage | Environment used for CSI 500 |
| --- | --- |
| Shared | Python 3.13.18, h5py 3.16.0, SciPy 1.18.1 |
| GPU training and inference | PyTorch 2.15.0, NumPy 2.5.4, pandas 3.1.1 |
| CPU runs and replay | PyTorch 2.16.0 (CPU), NumPy 2.5.5, pandas 3.1.2 |
| Optimization and plots | CVXPY 1.10.0, Clarabel 0.11.1, Matplotlib 3.11.2 |

</details>

## Full study

The following command reproduces the v0.5.0 three-seed simulation under its [one-bar assumption](data.md#return-timing). For a five-seed simulation, append 45 and 46 to the seed list and use a fresh output directory.

```bash
market=csi500
transalpha download --market "$market"
transalpha check --market "$market"
scripts/study.sh --market "$market" --out "runs/study-$market" --device auto \
  --seeds 42 43 44 --epochs 5 --patience 2 --min-delta 0.00001 \
  --horizon-bars 1 --cost-mode closed --cost-bps 10
```

The [study](../srcs/study.py) fits 14 models and three ablations per seed using the [published repository settings](../srcs/defaults.json). It restores each validation winner, scores the test panel, applies both portfolios, then aggregates the metrics. The released runs use fixed optimizer settings. The tuning tutorial below is optional.

- Choose three to five distinct seeds with `--seeds`. Select a subset with `--models gru transalpha`. ModernTCN and iTransformer are optional because they expand the feature dimension and require more compute. Use `--chunk-size` to bound memory for them.
- The released studies use CPU for GRU and TimesNet and CUDA for the rest. `--device auto` falls back to CPU. Override with `--device cpu`, `cuda:0` or another visible GPU. Set `--threads` to control CPU parallelism.
- Inspect defaults with `transalpha config`. Pass a partial JSON override with `--config`. `TRANSALPHA_DATA` overrides the configured data directory and explicit command-line options take precedence. Each stage supports `--help`.

## Tune

Choose a model with `transalpha models`. The next blocks use the same Bash variables. They demonstrate a separate experiment on all three [splits](data.md).

```bash
market=csi500
run=(--market "$market" --model transalpha --seed 42 --out "runs/tuned-$market")
fit=(--device auto --epochs 5 --patience 2 --min-delta 0.00001)
fees=(--horizon-bars 1 --cost-bps 10 --cost-mode closed)
scripts/tune.sh "${run[@]}" "${fit[@]}" \
  --rates 0.00003 0.0001 0.001 --weight-decays 0 0.000001
```

[Search](../srcs/tune.py) resets the seed for every trial. It ranks candidates by peak mean validation Rank IC, breaking ties with IC. It writes `tuning.json` without saving trial weights or reading test outcomes.

## Train

```bash
scripts/train.sh "${run[@]}" "${fit[@]}" --use-tuned
```

Omit `--use-tuned` to use the market profile or supply `--lr` and `--weight-decay`. [Training](../srcs/train.py) shuffles timestamps, keeping eligible stocks from the same time together. The hybrid TransAlpha loss combines a tail ranking margin, Huber error, a correlation term, an IC–Rank IC interaction and a penalty on the prediction norm.

Validation runs after every epoch. A Rank IC improvement greater than 0.00001 resets patience. Two consecutive epochs without that improvement stop training, with a five-epoch maximum. Checkpoint selection always retains the highest observed Rank IC, even when a small improvement does not reset patience. IC breaks ties. Inspect `config.json` and `history.jsonl` alongside the metrics.

### Forward pass

The [architecture figure](../README.md#model-and-training) follows [Section 3 and Algorithm 1](https://www.ijcai.org/proceedings/2026/0580.pdf#page=3) and the [current model](../models/transalpha.py). At a decision time, $N$ eligible stocks provide $L=16$ bars of $D=400$ factors. Hidden width $d$ is 64 for CSI 300 and 128 for CSI 500.

1. **Cross-sectional denoising** computes a mean across stocks at each lag and factor. A learned factor scale applies to residuals above the absolute threshold. Smaller residuals pass through unchanged. A second scale acts on the market mean.
2. **Temporal attention gating** projects each factor vector to $d$ channels. Each stock gets a scalar score per bar. A softmax over time gives weights summing to one. The weight multiplies all channels at that bar.
3. **Smart Pooling** concatenates the final gated vector with channel-wise maxima over the history. Peaks can come from different bars. A two-layer head maps the resulting $2d$ features to one score per stock.

The paper fixes the threshold at 0.001 and describes parameter regularization. This implementation starts the threshold at 0.001, trains it using a smooth surrogate gradient and uses its absolute value in the hard forward gate. The final penalty acts on model scores. These details distinguish the revised experiments from the historical calculations.

Regenerate the figure after extracting the CSI 300 checkpoints as in [replay](#checkpoint-replay).

```bash
scripts/architecture.sh --market csi300 --seed 42 --out runs/replay-csi300
```

The [renderer](../srcs/architecture.py) checks its calculations against the model’s forward pass. Panel A shows the first eight stocks and ten factors at bars 1, 8 and 16. Blue and amber encode positive and negative values. Panels B and C use the first eligible stock at the first eligible timestamp. The heatmap shows the first six active hidden channels on one intensity scale. Diamonds mark maxima and the outline marks the last bar.

## Evaluate

```bash
scripts/evaluate.sh "${run[@]}" --device auto
scripts/backtest.sh "${run[@]}" "${fees[@]}"
```

[Evaluation](../srcs/evaluate.py) saves aligned scores in compressed `scores.h5` files. IC and Rank IC average the Pearson and Spearman correlations across timestamps. ICIR and Rank ICIR divide these means by their respective sample standard deviations over valid timestamps. The reporting tables then summarize each metric across seeds.

The [equal-weight backtest](../srcs/backtest.py) allocates +50% equally among scores strictly above the median and −50% equally below. Ties and ineligible names receive zero weight. Both strategies stay in cash if either side is empty. The examples charge 10 basis points on reductions and exits, including final liquidation.

## Ablate

```bash
scripts/ablations.sh --market "$market" --out "runs/ablate-$market" --seed 42 \
  "${fit[@]}" "${fees[@]}"
```

[The single-seed runner](../srcs/ablations.py) compares the full model with denoising removed, temporal gating removed and mean pooling substituted for Smart Pooling. Mean pooling also reduces the output head’s input width from $2d$ to $d$. For five paired forecast comparisons, use the [five-seed study](#five-seed-forecasts). The [full study](#full-study) also computes both portfolios. Each change is the variant’s metric minus the full model’s metric at the same seed.

## Optimize

```bash
scripts/optimize.sh "${run[@]}" "${fees[@]}" --lookback 64 \
  --risk-aversion 250 --turnover-penalty 100 --max-weight 0.01
```

[The optimizer](../srcs/optimize.py) reuses the same scores, strict median split, exit fees and 50/50 exposures. It solves a [quadratic program](https://www.cvxpy.org/examples/basic/quadratic_program.html) via [CVXPY](https://www.cvxpy.org/) and [Clarabel](https://clarabel.org/) every eligible bar. It also computes the equal-weight strategy if missing.

$$
\max_w\quad z_t^\top w - \frac{\lambda}{2}\sum_i d_{i,t}w_i^2
- \frac{\eta}{2}\lVert w-w_{t-1}\rVert_2^2
$$

The signal is the current forecast’s cross-sectional z-score. Each weight is capped at 1% in absolute value. The diagonal risk term uses each stock’s sample variance over up to 64 prior slots, divided by the median positive variance. Missing estimates use median risk and relative variance has a floor of 0.05. The risk coefficient is 250 and the weight-change penalty is 100. Realized fees are deducted separately. See [return timing](data.md#return-timing) before interpreting performance.

Inspect the first allocation from the single-seed example, or change the path to a downloaded weights archive.

```python
import h5py
import pandas as pd

path = "runs/tuned-csi500/weights/csi500/transalpha/seed-42/weights.h5"
with h5py.File(path) as h:
    print(h["time"].asstr()[0])
    print(pd.DataFrame({k: h[k][0] for k in ("equal", "optimized")},
                       index=h["ticker"].asstr()[:]))
```

## Visualize

The five-seed study generates forecast tables and similarity plots. The full study also generates portfolio charts. For a subset in a completed full study, compare the two portfolio rules separately.

```bash
out="runs/study-$market"
compare=(--market "$market" --seed 42 --out "$out" --models gru tcn transalpha)
scripts/report.sh "${compare[@]}" --strategy equal
scripts/report.sh "${compare[@]}" --strategy optimized
scripts/plot.sh "${compare[@]}"
```

For independently completed runs, use `scripts/summary.sh --market "$market" --out "$out" --seeds 42 43 44` once after all models have scores and both ledgers. Pass the same `--models` list if using a subset. The [summary](../srcs/summary.py) checks aligned stocks, timestamps, settings and seed coverage. It protects existing reports from overwrites.

| Under the output root | Contents |
| --- | --- |
| `checkpoints/<market>/<model>/seed-<n>/` | Selected `best.pt` |
| `predictions/…`, `weights/…` | Compressed scores and one weight matrix per rule |
| `metrics/…` | Configuration, history, interval metrics and the two fee-adjusted ledgers |
| `metrics/<market>/seeds-42-43-44-45-46-forecasts/` | Per-seed forecasts, main and ablation tables, correlations and settings |
| `plots/<market>/seeds-42-43-44-45-46-forecasts/` | Ranked tables with per-seed Rank IC, heatmap and dendrogram |
| `metrics/<market>/seeds-42-43-44/` | Individual seeds, daily P&L, means and sample SDs. The `_optimized` suffix identifies CVXPY tables |
| `plots/<market>/seeds-42-43-44/` | [Ranked tables](../srcs/tables.py), [P&L](../srcs/pnl.py), [heatmap and tree](../srcs/plot.py) in light and dark PNG plus print PDF |

## Development

```bash
python -m pip install -e ".[test,plots,portfolio]"
python -m pytest -q
```

Integration tests use unchanged observations from two CSI 300 days per split. They skip when those files are absent. See [legacy replay](../legacy/README.md) for the historical pipeline. The [MIT license](../LICENSE) covers the code.
