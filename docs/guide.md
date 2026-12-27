[TransAlpha](../README.md) / Experiments · [Data](data.md) · [Main results](results.md) · [Ablations](ablations.md) · [Portfolios](portfolios.md)

# Experiment guide

After [installation](../README.md#step-1--quick-start), choose [five-seed forecasts](#five-seed-forecasts) and [median spreads](#median-spread-replay), [checkpoint replay](#checkpoint-replay), the [portfolio supplement](#full-study) or the [individual stages](#tune). Run Bash commands from the repository root. Each example uses its own output directory so completed runs stay intact.

## Project layout

| Directory | Contents |
| --- | --- |
| [models/](../models/) | Model definitions and registry |
| [srcs/](../srcs/) | [Defaults](../srcs/defaults.json), [CLI](../srcs/cli.py), data loaders, training, allocation, evaluation and figures |
| [scripts/](../scripts/) | Bash entry points for the installed package |
| [legacy/](../legacy/README.md) | Historical replay and median spreads |
| [tests/](../tests/) | Unit and integration checks |
| `data/processed/<market>/` | HDF5 splits and optional execution grid |

Use a fresh `--out` root per experiment. Related stages share one root. See [output files](#visualize) for the directory layout.

## Five-seed forecasts

The study defaults to seeds 42, 43, 44, 45 and 46. Each fit starts independently and uses the same validation rule. Train and evaluate all 14 models and three ablations without portfolio simulation.

```bash
market=csi500  # or csi300
for split in train val test; do transalpha download --market "$market" --split "$split"; done
scripts/study.sh --market "$market" --out "runs/forecast-$market" \
  --forecast-only --seeds 42 43 44 45 46 --epochs 5 --patience 2
```

**Extend an existing study.** If seeds 42–44 already have predictions and metrics in `runs/study-$market`, run the following command instead. It reuses those runs and trains only seeds 45 and 46. Use the same data, settings and model list. A checkpoints ZIP alone requires [replay](#checkpoint-replay) first.

```bash
market=csi500
scripts/study.sh --market "$market" --out "runs/study-$market" \
  --forecast-only --seeds 42 43 44 45 46 --reuse-seeds 42 43 44
```

For five completed seeds, use `scripts/summary.sh --market "$market" --out "runs/study-$market" --forecast-only` to create the report once. Both commands write to `<market>/seeds-42-43-44-45-46-forecasts/` under `metrics/` and `plots/`. The existing three-seed and portfolio reports stay intact.

- `per_seed.csv` has one row per model and seed. The tables give the mean and sample SD across independent fits, plus Rank IC for each seed. These runs share the same test period, so the dispersion describes initialization and training variability.
- `ablations.csv` pairs the full model and each ablation by seed before summarizing differences. The heatmap and dendrogram use mean prediction correlations across the same seeds.
- `--forecast-only` needs the plots extra. It skips both portfolio rules, requires no return horizon and works with `--from-checkpoints`.

## Median-spread replay

After the forecast study, run the original calculation from the repository root. It uses the saved predictions and the test split. No price grid or private archive is required.

```bash
market=csi500  # match the preceding forecast study
scripts/replay_spreads.sh --market "$market" --study "runs/forecast-$market" \
  --out "runs/spreads-$market"
```

The [implementation](../legacy/spreads.py) drops the initial isolated signal to keep 241 full days. At each time, split stocks strictly above and below the median prediction. Take the median supplied return in the higher group minus the median in the lower group, then deduct 0.001. Averaging 16 such observations gives the daily spread. For each seed, compute the following statistics.

| Release heading | Paper | Spread formula | Released CSV field |
| --- | --- | --- | --- |
| AR | AR | Mean daily spread × 242 | `annual_return` |
| AR/Vol | IR | AR divided by annualized spread volatility | `return_to_volatility` |
| Sharpe | SR | (AR − 0.02) divided by annualized spread volatility | `sharpe` |
| MDD | MDD | Largest decline in the compounded spread series from its running peak, starting at the first day’s value | `max_drawdown` |
| Turnover | TR | Total group membership changes divided by twice the total current stock count across transitions | `turnover` |

Annualized volatility is the sample SD of daily spreads × √242. The original script calls AR/Vol “IR”. It uses the spread’s own volatility without a benchmark or tracking error. Each seed’s ratios are computed before averaging.

Read `main.csv` and `ablations.csv` for means and sample SDs across seeds. `per_seed.csv` and `daily_spreads.csv.gz` preserve the inputs to these summaries. The original [overlapping labels](data.md#return-timing) describe group separation and carry no portfolio weights. The [trading supplement](portfolios.md) simulates both allocations using actual prices.

## Evaluate one checkpoint

Run the example from the repository root after activating the environment. It downloads the test split and the market checkpoint archive, then evaluates TransAlpha with seed 42. For CSI 500, set `market=csi500`. Choose a fresh output directory on each run.

```bash
(
  set -euo pipefail
  market=csi300
  out="runs/quick-$market"
  mkdir -p runs
  mkdir "$out"
  transalpha download --market "$market" --split test
  base=https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0
  file="$market-checkpoints.zip"
  curl -fsSL "$base/$file" -o "$out/$file"
  (cd "$out" && curl -fsSL "$base/SHA256SUMS" | awk -v f="$file" '$2 == f' | sha256sum -c -)
  python -m zipfile -e "$out/$file" "$out"
  scripts/evaluate.sh --market "$market" --model transalpha --seed 42 --device auto --out "$out"
  cat "$out/metrics/$market/transalpha/seed-42/evaluation.json"
)
```

The archive contains 85 checkpoints for the selected market. The example loads one `best.pt` and writes `scores.h5` under `predictions/<market>/transalpha/seed-42/` in the output directory. The matching metrics folder contains `evaluation.json` and `intervals.csv.gz`. [Replay the full set of checkpoints](#checkpoint-replay).

## Checkpoint replay

Use the 85 checkpoints for your market and download only the test split. For a smaller comparison, append `--models gru transalpha` to **both** commands that take a model list.

```bash
(
  set -euo pipefail
  market=csi500  # or csi300
  out="runs/replay-$market"
  mkdir -p runs
  mkdir "$out"
  transalpha download --market "$market" --split test
  base=https://github.com/xybarnett/TransAlpha/releases/download/v0.6.0
  file="$market-checkpoints.zip"
  curl -fsSL "$base/$file" -o "$out/$file"
  (cd "$out" && curl -fsSL "$base/SHA256SUMS" | awk -v f="$file" '$2 == f' | sha256sum -c -)
  python -m zipfile -e "$out/$file" "$out"
  scripts/study.sh --market "$market" --out "$out" --from-checkpoints \
    --forecast-only --seeds 42 43 44 45 46
  scripts/replay_spreads.sh --market "$market" --study "$out" --out "runs/replay-spreads-$market"
)
```

Keep the results archive separate from this output directory. The script reads `checkpoints/<market>/<model>/seed-<seed>/best.pt`, then creates fresh predictions, forecast metrics and figures. Small numerical differences can occur across devices.

**To reproduce Steps 6 and 7**, add `transalpha download --market "$market" --split execution` immediately after the test download and replace `--forecast-only` with `--l1-penalty 1 --cost-bps 10`. Run once per market. This computes both allocations for all 85 fits per market. The [summary](#check-the-results) retains every model. The [README selection](portfolios.md#selection) applies only to the displayed tables and curves. For a single checkpoint, see [Evaluate one checkpoint](#evaluate-one-checkpoint).

## Full study

This includes the [portfolio supplement](portfolios.md). The default downloader provides the required execution prices. Version 0.5.0 treated overlapping labels as one-bar returns. The observed-price accounts supersede those simulations.

```bash
market=csi500
transalpha download --market "$market"
transalpha check --market "$market"
scripts/study.sh --market "$market" --out "runs/study-$market" --device auto \
  --seeds 42 43 44 45 46 --epochs 5 --patience 2 --min-delta 0.00001 \
  --cost-mode closed --cost-bps 10
scripts/replay_spreads.sh --market "$market" --study "runs/study-$market" \
  --out "runs/study-spreads-$market"
```

The [study](../srcs/study.py) fits 14 models and three ablations per seed using the [published repository settings](../srcs/defaults.json). It restores each validation winner, scores the test panel, applies both portfolios, then aggregates the metrics. The released runs use fixed optimizer settings. The tuning tutorial below is optional.

- Choose three to five distinct seeds with `--seeds`. Select a subset with `--models gru transalpha`. ModernTCN and iTransformer are optional because they expand the feature dimension and require more compute. Use `--chunk-size` to bound memory for them.
- The released studies use CPU for GRU and TimesNet and CUDA for the rest. `--device auto` falls back to CPU. Override with `--device cpu`, `cuda:0` or another visible GPU. Set `--threads` to control CPU parallelism.
- Inspect defaults with `transalpha config`. Pass a partial JSON override with `--config`. `TRANSALPHA_DATA` overrides the configured data directory and explicit command-line options take precedence. Each stage supports `--help`.

## Fit one model

The following commands train and score a single model. Change the market, model and device in the first lines. The [released profiles](#released-settings) use five epochs at most and stop after two epochs without sufficient validation improvement.

Leave `tune=no` to use the released settings. Set `tune=yes` to run the six-point example grid and read the selected pair from `tuning.json`.

```bash
(
  set -euo pipefail
  market=csi300
  model=transalpha
  seed=42
  device=auto
  tune=no
  out="runs/fit-$market-$model-$seed-$tune"
  for split in train val test; do
    transalpha download --market "$market" --split "$split"
  done
  transalpha check --market "$market"
  run=(--market "$market" --model "$model" --seed "$seed" --device "$device" --out "$out")
  fit=(--epochs 5 --patience 2)
  selected=()
  if [[ "$tune" == yes ]]; then
    scripts/tune.sh "${run[@]}" "${fit[@]}" --rates 0.00003 0.0001 0.001 --weight-decays 0 0.000001
    selected=(--use-tuned)
  fi
  scripts/train.sh "${run[@]}" "${fit[@]}" "${selected[@]}"
  scripts/evaluate.sh "${run[@]}"
)
```

## Released settings

The v0.7.0 results preserve `config.json` and `history.jsonl` under `metrics/<market>/<model>/seed-<n>/`. For each of 170 runs the recorded optimizer and architecture agree with [the profiles](../srcs/defaults.json) and the selected epoch matches its v0.6.0 checkpoint. All fits used Adam, at most five epochs, patience two and a 32-bar exclusion at the end of training and validation. Completed fits lasted three to five epochs.

| Profile | Width | Dropout | Initial LR | Weight decay | LR multiplier per epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| TransAlpha and variants, CSI 300 | 64 | 0.5 | 0.001 | 0 | 0.95 |
| TransAlpha and variants, CSI 500 | 128 | 0.5 | 0.00003 | 0.000001 | 0.96 |
| 13 baselines, both markets | Model-specific | Model-specific | 0.001 | 0 | 0.95 |

[Parameter resolution](../srcs/train.py) uses the `baselines` section for each baseline architecture and `baseline_optimizer` for their common optimizer. The public [study runner](../srcs/study.py) passes the fixed profiles directly to training. No per-model search histories are distributed. The optional grid below illustrates a new experiment.

## Tune

Choose a model with `transalpha models`. Run the Tune, Train, Evaluate, Ablate and Optimize blocks in the same Bash session. They share the variables defined here. They demonstrate a separate experiment on all three [splits](data.md).

```bash
market=csi500
transalpha download --market "$market"
run=(--market "$market" --model transalpha --seed 42 --out "runs/tuned-$market")
fit=(--device auto --epochs 5 --patience 2 --min-delta 0.00001)
fees=(--cost-bps 10 --cost-mode closed)
scripts/tune.sh "${run[@]}" "${fit[@]}" \
  --rates 0.00003 0.0001 0.001 --weight-decays 0 0.000001
```

[Search](../srcs/tune.py) resets the seed for every trial. It ranks candidates by peak mean validation Rank IC, breaking ties with IC. It writes `tuning.json` without saving trial weights or reading test outcomes.

## Train

```bash
scripts/train.sh "${run[@]}" "${fit[@]}" --use-tuned
```

Omit `--use-tuned` to use the fixed profile or supply `--lr` and `--weight-decay`. [Training](../srcs/train.py) shuffles timestamps, keeping eligible stocks from the same time together. The hybrid TransAlpha loss combines a tail ranking margin, Huber error, a correlation term, an IC–Rank IC interaction and a penalty on the prediction norm.

Validation runs after every epoch. A Rank IC improvement greater than 0.00001 resets patience. Two consecutive epochs without that improvement stop training, with a five-epoch maximum. Checkpoint selection always retains the highest observed Rank IC, even when a small improvement does not reset patience. IC breaks ties. Inspect `config.json` and `history.jsonl` alongside the metrics.

### Forward pass

<a href="../plots/readme/architecture.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/architecture-dark.png">
  <img src="../plots/readme/architecture.png" width="860" alt="TransAlpha forward pass with cross-sectional denoising, temporal gating and Smart Pooling.">
</picture></a>

The diagram follows [Section 3 and Algorithm 1](https://www.ijcai.org/proceedings/2026/0580.pdf#page=3) and the [current model](../models/transalpha.py). At a decision time, $N$ eligible stocks provide $L=16$ bars of $D=400$ factors. Hidden width $d$ is 64 for CSI 300 and 128 for CSI 500.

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
# Requires execution.h5
scripts/backtest.sh "${run[@]}" "${fees[@]}"
```

[Evaluation](../srcs/evaluate.py) saves aligned scores in compressed `scores.h5` files. IC and Rank IC average the Pearson and Spearman correlations across timestamps. ICIR and Rank ICIR divide these means by their respective sample standard deviations over valid timestamps. The reporting tables then summarize each metric across seeds.

The [equal-weight backtest](../srcs/backtest.py) allocates +50% equally among scores strictly above the median and −50% equally below. Ties and ineligible names receive zero weight. Both strategies stay in cash if either side is empty. The examples charge 10 basis points on reductions and exits, including final liquidation.

## Ablate

```bash
scripts/ablations.sh --market "$market" --out "runs/ablate-$market" --seed 42 \
  "${fit[@]}" --portfolio "${fees[@]}"
```

[The single-seed runner](../srcs/ablations.py) compares TransAlpha with **w/o TAG** (remove temporal gating), **w/o CSD** (remove denoising) and **w/o SP** (substitute mean pooling). The optional `--portfolio` adds the equal-weight simulation. Mean pooling also reduces the output head’s input width from $2d$ to $d$. For five paired forecast comparisons, use the [five-seed study](#five-seed-forecasts). The [full study](#full-study) also computes both portfolios. Each change is the variant’s metric minus the full model’s metric at the same seed.

## Optimize

After [evaluation](#evaluate), use the same run directory with observed execution prices. The [CVXPY](https://www.cvxpy.org/) and [Clarabel](https://clarabel.org/) implementation also computes the equal-weight reference when absent.

```bash
scripts/optimize.sh "${run[@]}" "${fees[@]}" --lookback 64 \
  --risk-aversion 250 --turnover-penalty 100 --l1-penalty 1 --max-weight 0.01
```

At each signal close, [solve](../srcs/optimize.py) for the new signed target weights $w$.

$$
\max_w\quad z_t^\top w
- \frac{\lambda}{2}\sum_i d_{i,t}w_i^2
- \frac{\eta}{2}\lVert w-w_{t-1}\rVert_2^2
- \frac{\kappa}{2}\lVert w-h_t\rVert_1
$$

- **Scores and constraints.** $z_t$ is the cross-sectional z-score of the current forecasts. Stocks strictly above the median can go long and those below it can go short. Ties and unavailable forecasts have zero targets. Each side gets 50% of equity with a 1% cap per stock.
- **Risk.** $d_{i,t}$ is the stock’s sample variance of observed close-to-close returns over up to 64 bars through the signal close, divided by the median positive variance. Missing estimates use 1. The relative variance floor is 0.05 and $\lambda=250$.
- **Target smoothing.** The squared penalty ($\eta=100$) discourages large moves from the previous target $w_{t-1}$. It has little effect on many small trades.
- **Trading costs.** The L1 penalty ($\kappa=1$) measures changes from $h_t$, the actual signed holdings marked at the signal close divided by net equity. Price drift, rejected orders and previous fees can separate these holdings from the last target. Both vectors start at zero.

At signal prices, the fraction of exposure closed to reach a unit-gross target is $(\lVert w-h_t\rVert_1+\lVert h_t\rVert_1-1)/2$. Only the first term varies with $w$. This explains the L1 penalty. Its coefficient uses score units. The [ledger](../srcs/backtest.py) charges 10 bp once on actual reductions at execution, including any final liquidation. The next open and its volume enter the simulation only after the target is fixed.

### Release and replay precision

The L1 rule uses the [same forecasts and observed prices](results.md#files) as the archival study. Use `--l1-penalty 0` to disable the new term. The current implementation excludes constant windows from the median of positive variances. The [regression test](../tests/test_study.py) covers the affected CSI 300 observations on 24 July 2024. For an exact historical implementation, use the [v0.7.0 code and assets](https://github.com/xybarnett/TransAlpha/releases/tag/v0.7.0).

[Independent checks](../srcs/verify.py) reconstruct shares, cash and close-time holdings. For each side, the verifier solves the capped allocation independently by bisection with a piecewise solution for the absolute-value penalty. It also checks the full sequence of trades, fees and net equity. [All run results](portfolios.md)

### Inspect targets

Inspect the first allocation from the single-seed example, or use a downloaded archive to inspect the historical targets.

```python
import h5py
import pandas as pd

path = "runs/tuned-csi500/weights/csi500/transalpha/seed-42/weights.h5"
with h5py.File(path) as h:
    print(h["time"].asstr()[0], h["execution_time"].asstr()[0])
    print(pd.DataFrame({k: h[k][0] for k in ("equal", "optimized")},
                       index=h["ticker"].asstr()[:]))
```

## Portfolio metrics

At each signal close, [set targets](../srcs/backtest.py) using that signal’s eligible stocks. At the next bar’s open, mark previous positions through the gap and size orders using pre-fee wealth. Trade only the difference from the current position. The recorded execution time identifies the bar by its end. A missing price or zero volume rejects the order without redistributing its weight. At the final close, liquidate tradable positions and mark outstanding positions at their last price.

The default [paper fee](https://www.ijcai.org/proceedings/2026/0580.pdf#page=5) is **0.1% of the amount closed**. A reversal closes the original position once. Opening the new side is free under this rule.

We calculate metrics for each seed separately over 241 trading days, then report their mean and sample standard deviation. Let $r_d$ be the percentage change in net wealth since the previous close, starting from 1. The annualization factor is 242. Ratios with zero or undefined dispersion are left blank.

| Metric | Calculation |
| --- | --- |
| AR | Average daily net return × 242. The geometric annual return appears separately in `risk.csv`. |
| AR/Vol | Divide AR by the sample SD of daily returns × √242. |
| Sharpe | Subtract the original 2% annual hurdle from AR and divide by annual volatility. Cash earns zero. |
| Portfolio IR | Unavailable. The supplied files contain no reference return series. JSON stores null and CSV cells are empty. ICIR and Rank ICIR are separate forecast statistics. |
| MDD | Largest percentage decline from a previous high in daily net wealth, including initial capital. |
| Turnover | Average of (purchases + sales) divided by twice the previous account value per 15-minute interval, including entry and final exits. |
| Cumulative return | Final wealth divided by initial wealth, minus one. The plot averages separately compounded seed paths. |

We use each strategy’s own returns to estimate volatility. The [historical audit](../legacy/README.md#reading-the-comparison) records differences from the paper. The historical script averaged 16 median spreads per day and deducted a flat 0.1% from each spread. Its daily average therefore included a flat 0.1% deduction. The revised account measures gains on held shares and charges the paper’s fee on the actual amount closed. Turnover measures traded value, which captures changes in position sizes within each side.

Conventional √242 scaling assumes uncorrelated daily returns. See [Sharpe’s discussion of time aggregation](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm). These are hypothetical portfolios with fractional trades. They omit latency, price-limit queues, slippage, borrowing costs and [restrictions on same-day resale and short selling](https://www.hkex.com.hk/-/media/HKEX-Market/Mutual-Market/Stock-Connect/Getting-Started/Information-Booklet-and-FAQ/StockConnectFeb2024.pdf#page=6). The source panels alone cannot establish when every proprietary factor first became available.

### Check the results

Select the check that matches your run and output directory.

```bash
market=csi500
# After the single-seed optimization above
scripts/verify.sh --market "$market" --model transalpha --seed 42 --out "runs/tuned-$market"
# After the forecast-only study in this guide
scripts/summary.sh --verify-only --market "$market" --out "runs/forecast-$market" --forecast-only
# After the full study above
scripts/summary.sh --verify-only --market "$market" --out "runs/study-$market"
```

The [run verifier](../srcs/verify.py) checks scores and target alignment, compares the quadratic objective with an independent bound and rebuilds both ledgers using shares and cash. The [table checker](../srcs/audit_tables.py) compares every seed, mean, sample SD and paired change with the saved run records and checks main-table ranks. It independently recomputes gross and net daily statistics. Use the original model list and seeds for a subset. `risk_by_seed.csv` and `risk.csv` separate gross and net statistics.

## Visualize

The five-seed study generates forecast tables and similarity plots. The full study adds separate before-fee and after-fee portfolio charts. Each line averages the five seed wealth paths after compounding. For a subset in a completed full study, compare the two portfolio rules separately.

```bash
market=csi500
out="runs/study-$market"
compare=(--market "$market" --seed 42 --out "$out" --models gru tcn transalpha)
scripts/report.sh "${compare[@]}" --strategy equal
scripts/report.sh "${compare[@]}" --strategy optimized
scripts/plot.sh "${compare[@]}"
```

For independently completed runs, use `scripts/summary.sh --market "$market" --out "$out" --seeds 42 43 44 45 46` once after all models have scores and both ledgers. Pass the same `--models` list if using a subset. The [summary](../srcs/summary.py) checks aligned stocks, timestamps, settings and seed coverage. It protects existing reports from overwrites.

| Under the output root | Contents |
| --- | --- |
| `checkpoints/<market>/<model>/seed-<n>/` | Selected `best.pt` |
| `predictions/…`, `weights/…` | Compressed scores and one weight matrix per rule |
| `metrics/…` | Configuration, history, interval metrics and the two fee-adjusted ledgers |
| `metrics/<market>/seeds-42-43-44-45-46-forecasts/` | Per-seed forecasts, main and ablation tables, correlations and settings |
| `plots/<market>/seeds-42-43-44-45-46-forecasts/` | Ranked main table, unranked ablations, per-seed Rank IC, heatmap and dendrogram |
| `metrics/<market>/seeds-42-43-44-45-46/` | `forecasts.csv` and `forecast_ablations.csv`, net `results.csv` and `ablations.csv` with their `_optimized` versions, `risk.csv` for both cost bases and `daily_pnl.csv.gz` |
| `plots/<market>/seeds-42-43-44-45-46/` | [Ranked tables](../srcs/tables.py), [P&L](../srcs/pnl.py), [heatmap and tree](../srcs/plot.py) in light and dark PNG plus print PDF |

## Development

```bash
python -m pip install -e ".[test,plots,portfolio]"
python -m pytest -q
```

For the full suite, download all CSI 300 files including execution prices. The private archive test skips without the historical prediction file. Integration tests use unchanged observations from two training days, two validation days and three test days in CSI 300. They skip when those files are absent. See [legacy replay](../legacy/README.md) for the historical pipeline. The [MIT license](../LICENSE) covers the code.
