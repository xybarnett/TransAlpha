[TransAlpha](../README.md) / Experiment guide · [Data](data.md) · [Downloads](results.md#files) · [All portfolios](portfolios.md)

# Reproduce the 2024 experiments

These commands reproduce the [revised CSI 300 and CSI 500 study](results.md#reproduction-scope). Signals arrive every 15 minutes. The [forecast labels](data.md#return-timing) span 17–32 trading bars.

Run the commands in Bash from the repository root after [installation](../README.md#step-1--quick-start). Use a fresh output directory for each experiment. Commands that belong to the same run share that directory.

| Goal | Start here | Required inputs |
| --- | --- | --- |
| Inspect published numbers | [Results and files](results.md#files) | Results ZIP or the [170-row CSV](cvxpy-seeds.csv) |
| Evaluate one trained model | [One checkpoint](#evaluate-one-checkpoint) | Test split and checkpoint |
| Reproduce the tables and curves | [Checkpoint replay](#checkpoint-replay) | Test split, checkpoints and execution prices |
| Tune or train | [One model](#fit-one-model) or [full study](#full-study) | Train, validation and test splits |
| Understand the calculations | [Forecasts](#evaluate) · [Spreads](#median-spread-replay) · [Optimization](#optimize) · [Returns](#portfolio-metrics) | No downloads |

## Project layout

[Models](../models/) define the networks. [Source modules](../srcs/) implement the pipeline. [Bash scripts](../scripts/) wrap the installed `transalpha` commands. [Legacy code](../legacy/README.md) handles historical replay. The public workflow starts with the [preprocessed HDF5 files](data.md#hdf5-layout).

The code and both trained checkpoint archives use the [MIT License](../LICENSE). The CSI panels and execution prices are for noncommercial research only. Redistribution is prohibited. Read the [Data Use Agreement](../DATA_LICENSE.md) before running any download below. Use `--accept-data-license` only if you agree.

### Choose a market

Set these variables **once per shell**. Replace `csi300` with `csi500` for the second market. A custom `TRANSALPHA_DATA` directory must contain `processed/<market>/`. See [configuration](../srcs/defaults.json) for the other supported profiles, which require compatible local panels.

```bash
market=csi300
model=transalpha
seed=42
device=auto
release=https://github.com/xybarnett/TransAlpha/releases/download/v0.8.1
mkdir -p runs
transalpha models
```

Use `cpu`, `cuda:0` or another visible CUDA device to override `auto`. Use `transalpha config --market "$market"` to inspect the settings and `transalpha <command> --help` for stage-specific options. A partial JSON file passed via `--config` overrides defaults. Explicit CLI options take precedence.

## Evaluate one checkpoint

The following helper verifies and extracts the market’s 85 checkpoints. Define it once for either replay example. It creates a new directory so a previous run stays intact.

```bash
prepare_checkpoints() (
  set -euo pipefail
  mkdir "$1" && cd "$1" || exit 1
  file="$market-checkpoints.zip"
  curl -fsSLO "$release/SHA256SUMS" &&
    curl -fsSLO "$release/$file" &&
    awk -v name="$file" '$2 == name' SHA256SUMS | sha256sum -c - &&
    python -m zipfile -e "$file" .
)
```

For a single evaluation, run the block below. The default selection is TransAlpha, seed 42. The model reads the test panel and its saved `best.pt`. It writes predictions, interval correlations and an evaluation summary.

```bash
out="runs/one-$market"
run=(--market "$market" --model "$model" --seed "$seed" --out "$out")
transalpha download --market "$market" --accept-data-license --split test &&
  prepare_checkpoints "$out" &&
  scripts/evaluate.sh "${run[@]}" --device "$device" &&
  cat "$out/metrics/$market/$model/seed-$seed/evaluation.json"
```

Continue to [Optimize](#optimize) in this shell to turn these scores into a portfolio.

## Checkpoint replay

This is the shortest route to the complete study without training. Use the [market variables](#choose-a-market) and [checkpoint helper](#evaluate-one-checkpoint) above. Run once per market. The default study compares 14 models and three TransAlpha ablations at seeds 42–46.

```bash
study="runs/replay-$market"
(
  set -euo pipefail
  transalpha download --market "$market" --accept-data-license --split test
  transalpha download --market "$market" --accept-data-license --split execution
  prepare_checkpoints "$study"
  scripts/study.sh --market "$market" --out "$study" --from-checkpoints \
    --device "$device" --seeds 42 43 44 45 46 --l1-penalty 1 --cost-bps 10
  scripts/summary.sh --market "$market" --out "$study" --verify-only
)
```

The study evaluates the checkpoints, rebalances both portfolios and generates tables, P&L curves and prediction similarity plots. [Median spreads](#median-spread-replay) are a separate calculation. For a smaller run, append `--models gru transalpha` to both `study.sh` and `summary.sh`. Numerical differences can arise across devices and solver versions.

## Fit one model

Use this route for a fresh fit. Download and check the three panels. The [downloader](../srcs/download.py) verifies existing files and resumes partial transfers.

```bash
out="runs/fit-$market-$model-$seed"
run=(--market "$market" --model "$model" --seed "$seed" --out "$out")
fit=(--device "$device" --epochs 5 --patience 2 --min-delta 0.00001)
(
  set -euo pipefail
  for split in train val test; do
    transalpha download --market "$market" --accept-data-license --split "$split"
  done
  transalpha check --market "$market"
)
```

### Tune

The reported fits used fixed profiles. To explore new settings, run this optional six-point grid. Each trial resets the seed. Validation Rank IC determines the winner, with IC breaking ties. The search writes `tuning.json` in the run’s metrics directory.

```bash
scripts/tune.sh "${run[@]}" "${fit[@]}" \
  --rates 0.00003 0.0001 0.001 --weight-decays 0 0.000001
```

### Train

For the released profile, run these commands as written. To use your grid winner, append `--use-tuned` to the **training** command. Training shuffles timestamps while keeping each stock cross section together.

```bash
scripts/train.sh "${run[@]}" "${fit[@]}" &&
  scripts/evaluate.sh "${run[@]}" --device "$device"
```

### Released settings

[Training](../srcs/train.py) uses Adam and excludes the last 32 signal times of training and validation to separate overlapping labels across splits. Validation runs after every epoch. Rank IC must improve by more than 0.00001 to reset patience. Two consecutive epochs without that improvement stop training, with a five-epoch maximum. The checkpoint retains the best validation Rank IC, using IC to break ties.

| Profile | Width | Dropout | Learning rate | Weight decay | Epoch multiplier |
| --- | ---: | ---: | ---: | ---: | ---: |
| TransAlpha and ablations, CSI 300 | 64 | 0.5 | 0.001 | 0 | 0.95 |
| TransAlpha and ablations, CSI 500 | 128 | 0.5 | 0.00003 | 0.000001 | 0.96 |
| Other models | Per model | Per model | 0.001 | 0 | 0.95 |

### Forward pass

<a href="../plots/readme/architecture.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../plots/readme/architecture-dark.png">
  <img src="../plots/readme/architecture.png" width="860" alt="TransAlpha forward pass with cross-sectional denoising, temporal attention gating and Smart Pooling.">
</picture></a>

Each eligible stock has 16 bars of 400 factors. [TransAlpha](../models/transalpha.py) separates each factor’s cross-sectional mean from its residuals, applies a learned threshold and projects the result to the market-specific width. A learned scalar per bar passes through a softmax over time. The resulting weights scale the hidden vectors.

```math
a_t=\frac{\exp(s_t)}{\sum_{j=1}^{16}\exp(s_j)},\qquad g_t=a_t h_t
```

Smart Pooling concatenates the final gated vector with the coordinate-wise maximum over the 16 gated vectors. A two-layer head produces one score per stock. The current implementation learns the threshold from an initial 0.001 and regularizes scores. See [the paper](https://www.ijcai.org/proceedings/2026/0580.pdf#page=3) and [training loss](../srcs/train.py) for the implementation differences.

## Full study

To train all models from scratch and run the trading simulations, use the [market variables](#choose-a-market). This downloads all four files for the market. A complete study trains 85 models per market, counting ablations and seeds.

```bash
study="runs/full-$market"
transalpha download --market "$market" --accept-data-license &&
  scripts/study.sh --market "$market" --out "$study" --device "$device" \
    --seeds 42 43 44 45 46 --epochs 5 --patience 2 --l1-penalty 1 --cost-bps 10
```

### Five-seed forecasts

For forecasts alone, use `--forecast-only` on `study.sh` and `summary.sh`. With saved checkpoints you can skip downloading execution prices. With new fits you need the three panels. To extend a compatible three-seed study, pass `--seeds 42 43 44 45 46 --reuse-seeds 42 43 44` to `study.sh` using the existing output directory and the same model list.

### Ablate

This command trains TransAlpha and its [three ablations](ablations.md) for one seed. Use the full study for five-seed portfolio ablations.

```bash
scripts/ablations.sh --market "$market" --seed "$seed" --device "$device" \
  --out "runs/ablate-$market-$seed" --epochs 5 --patience 2
```

## Evaluate

At each timestamp, [evaluation](../srcs/evaluate.py) pairs forecasts and supplied forward returns by stock. IC is Pearson correlation and Rank IC is Pearson correlation of their average ranks. Each valid timestamp gets equal weight. For either series of correlations, the reported mean and information ratio are

```math
\bar c=\frac{1}{T}\sum_{t=1}^{T}c_t,\qquad
\mathrm{IR}_c=\frac{\bar c}{s(c)}.
```

Here `s(c)` is the sample standard deviation over valid timestamps. The two ratios are ICIR and Rank ICIR. They are unannualized. We compute metrics per seed before reporting the five-seed mean and sample SD.

**Timing matters.** A new forecast arrives every 15 trading minutes, but the supplied [forward return spans 17–32 bars](data.md#return-timing). The 2024 test set has 3,857 signal times. The final signal has no later open in the execution grid, leaving 3,856 portfolio decisions.

### Median-spread replay

After either market study, run the following command with `study` set to its output directory.

```bash
scripts/replay_spreads.sh --market "$market" --study "$study" --out "runs/spreads-$market"
```

The [historical calculation](../legacy/spreads.py) drops the isolated first signal, then averages 16 observations per day over 241 complete days. At each timestamp, the upper and lower sets contain stocks strictly above and below the median score. The spread subtracts the lower group’s median forward return from the upper group’s, then deducts 10 basis points. The forward labels overlap.

```math
S_t=\mathrm{median}_{i\in U_t}\,y_{i,t}
-\mathrm{median}_{i\in L_t}\,y_{i,t}-0.001
```

The [spread tables](results.md#historical-median-spreads) measure separation between forecast groups. They use a fixed deduction and track changes in group membership. Their drawdown starts from the first compounded daily value. The trading simulation below instead tracks share positions, charges for actual reductions and includes starting capital in drawdown.

## Optimize

After [evaluating a checkpoint](#evaluate-one-checkpoint) or [training one model](#fit-one-model), keep the same `run` array. Download observed quotes and solve for the target weights at each signal close.

```bash
transalpha download --market "$market" --accept-data-license --split execution &&
  scripts/optimize.sh "${run[@]}" --lookback 64 --risk-aversion 250 \
    --turnover-penalty 100 --l1-penalty 1 --max-weight 0.01 --cost-bps 10
```

The [optimizer](../srcs/optimize.py) uses [CVXPY](https://www.cvxpy.org/) and [Clarabel](https://clarabel.org/). Signed target weights are denoted by **w**. The forecast z-scores are **z**, the previous target is **p**, and actual holdings marked at the signal close as fractions of net equity are **h**.

```math
\begin{aligned}
\max_{w}\quad
& z^\top w - \frac{\lambda}{2}\sum_i d_i w_i^2 \\
& {}-\frac{\eta}{2}\|w-p\|_2^2
-\frac{\kappa}{2}\|w-h\|_1
\end{aligned}
```

- **Exposure.** Stocks above the median may be long, stocks below it may be short, and ties have zero targets. Each side targets 50% of equity with a 1% absolute cap per stock.
- **Risk.** Each relative variance is the sample variance of up to 64 close-to-close returns through the current close divided by the median positive variance. Missing estimates use 1 and the floor is 0.05. The risk coefficient is 250.
- **Trading.** The squared penalty (η = 100) smooths consecutive targets. The L1 penalty (κ = 1) discourages trading from actual holdings after price moves, fees and rejected orders. Both reference vectors start at zero.

For a unit-gross target, the fraction of existing exposure that would close at signal prices is

```math
C(w,h)=\frac{\|w-h\|_1+\|h\|_1-1}{2}.
```

Only the first term varies with the target. The L1 coefficient is in score units. The [ledger](../srcs/backtest.py) separately charges **10 bp on actual closed exposure**. We selected κ after inspecting the same 2024 period. The [comparison is exploratory](portfolios.md#selection).

### Inspect targets

The optimization command also creates an equal-weight reference. The output contains both matrices and the corresponding signal, execution and ticker keys.

```bash
python - "$out/weights/$market/$model/seed-$seed/weights.h5" <<'PY'
import sys
import h5py

with h5py.File(sys.argv[1]) as weights:
    w = weights["optimized"][0]
    print(weights["time"].asstr()[0], weights["execution_time"].asstr()[0])
    print("long", w[w > 0].sum(), "short", w[w < 0].sum())
PY
```

## Portfolio metrics

Orders use the next open and pre-fee equity. Missing quotes or zero volume prevent fills. Positions carry through gaps. A reversal charges the old side once. The final close liquidates tradable positions and marks the rest at the last available price. The simulation assumes fractional shares, available shorts and intraday resale. It omits borrowing costs, slippage and exchange queues.

Let daily net returns be **r**, starting equity be 1 and the annualization factor be 242. The standard deviation uses the sample denominator.

```math
\begin{aligned}
V_d &= \prod_{j=1}^{d}(1+r_j),\qquad V_0=1 \\
\mathrm{AR} &= 242\,\bar r,\qquad \sigma=\sqrt{242}\,s(r) \\
\mathrm{Sharpe} &= \frac{\mathrm{AR}-0.02}{\sigma} \\
\mathrm{MDD} &= \max_d\left(1-\frac{V_d}{\max_{0\le j\le d}V_j}\right)
\end{aligned}
```

- **Net P&L** is final equity minus 1. The curve averages five separately compounded paths. The gross account trades the same targets with zero fees.
- **AR/Vol** divides annualized mean return by annualized volatility. Portfolio IR is undefined without a supplied benchmark. The JSON field is null.
- **Turnover** averages purchases plus sales divided by twice the previous equity per interval, including entry and final exits.

## Check the results

Use the first command for a single optimized run, or the second for an entire study. For nondefault settings, pass the same portfolio parameters to `verify.sh` and the same model list and seeds to `summary.sh`.

```bash
scripts/verify.sh "${run[@]}" --l1-penalty 1 --cost-bps 10
```

```bash
scripts/summary.sh --market "$market" --out "$study" --verify-only
```

The [run verifier](../srcs/verify.py) independently reconstructs the account from shares and cash, checks the optimization objective and reconciles the daily metrics. The [table verifier](../srcs/audit_tables.py) checks means, sample SDs, paired differences and rankings.

### Visualize

The study writes plots in light and dark PNG formats and a print PDF for each figure. The two heatmaps and trees use the same dimensions. [Prediction similarity](results.md#prediction-similarity) uses correlations of aligned scores averaged across seeds. The trees use average linkage on one minus correlation.

To draw the architecture for the trained TransAlpha model or compare a single seed from the complete study, use the corresponding command below.

```bash
scripts/architecture.sh --market "$market" --seed "$seed" --out "$study"
scripts/plot.sh --market "$market" --seed "$seed" --out "$study" --models gru tcn transalpha
```

### Output files

| Relative to the output directory | Contents |
| --- | --- |
| `checkpoints/<market>/<model>/seed-<n>/` | Selected `best.pt` |
| `predictions/<market>/<model>/seed-<n>/` | Aligned `scores.h5` |
| `weights/<market>/<model>/seed-<n>/` | Target matrices in `weights.h5` |
| `metrics/<market>/<model>/seed-<n>/` | Training history, forecasts, portfolio summaries and interval ledgers |
| `metrics/<market>/seeds-42-43-44-45-46/` | Per-seed results, comparison tables, daily returns and settings |
| `plots/<market>/seeds-42-43-44-45-46/` | Tables, similarity figures and P&L curves |

The default study reports all 14 comparison models and groups the three ablations with TransAlpha separately. For results without a local run, see [download and inspect an archive](results.md#inspect-an-archive).

### Development

```bash
python -m pip install -e ".[plots,portfolio,test]"
python -m pytest -q
```

Integration tests use real CSI 300 observations and skip when their required files are absent. The private historical replay test requires the original archive.
