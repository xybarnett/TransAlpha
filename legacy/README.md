# 🗃️ Historical replay · IJCAI 2026

This directory is separate from the installed package. Use it to investigate the computations behind Tables 2 and 3 of the [paper](https://www.ijcai.org/proceedings/2026/0580.pdf). For training and new evaluations, use the [main instructions](../README.md) and [Linux launchers](../scripts/).

> [!WARNING]
> These scripts reproduce historical behavior that can bias performance. The original 16-row windows mix stocks. Fixed batches can mix timestamps and expose earlier predictions to later inputs. The original DeepAR path passes the test target into its input. The original ablations also change the encoder and pooling. Interpret replay as a numerical audit only.

## Public five-seed reproduction

Use the [median-spread tutorial](../docs/guide.md#median-spread-replay) with the released checkpoints or new fits. It uses the original trading-statistic formulas without name adjustments. The private archive is only needed for the historical prediction and checkpoint paths below.

## Required local artifacts

Install the package from the same checkout. Run these commands from the repository root on Linux. The [CSI 300 release](https://github.com/xybarnett/TransAlpha/releases/tag/v0.2.0) supplies the preprocessed splits. Numerical replay also requires the original private prediction or checkpoint archive. A corrected checkpoint cannot substitute for a historical one.

```text
data/
├── processed/csi300/csi300_20240102_20241231_test.h5
└── legacy/
    ├── model/csi300/transalpha_csi300_best.pt
    ├── model/csi300/dlinear_best.pt
    └── predict/csi300/transalpha_csi300_20240102_20241231_predictions.h5
```

The default root is `./data`. Set `TRANSALPHA_DATA` or pass `--root /path/to/data` to change it. Always use a new output directory. Only load trusted archives.

### A · Recompute metrics from prediction files

```bash
scripts/replay.sh --source predictions --subset csi300 --model transalpha \
  --out runs/historical/metrics
```

Only `legacy/predict/` under the data root is required. Files must contain `dates_15min`, `tickers`, `y_pred_normalized`, `y_true_normalized` and `original_returns` in the original order. Use `--subset all --model all` only with a complete prediction archive for all five universes and 18 model variants.

### B · Run inference from a historical checkpoint

```bash
scripts/replay.sh --source checkpoints --subset csi300 --model transalpha \
  --device auto --out runs/historical/checkpoint
```

This mode requires the original test split including `pos_cum` and the matching weights. It writes a fresh prediction file. Use `<model>_<subset>_best.pt` for TransAlpha and its ablations, or `<model>_best.pt` for baselines. The split must preserve original time-major row order. Select one subset at a time if only CSI 300 and CSI 500 test data are available.

## Reading the comparison

Both commands write `unscaled.csv`. To audit the exact published scaling, explicitly add `--archived-name-adjustments`. This writes `historical.csv` and is never used in the five-seed tables. The position filter removes the first 16 intervals, leaving 3,856 over 241 observed days. The original annualization uses 242. Small numerical differences across devices can change ranks and median portfolio membership.

The historical ICIR dispersion is the reciprocal of the ratio for positive IC. The archived strategy uses differences of median returns and a fixed interval cost. Historical volatility, IR and Sharpe computations also depend on a hash of the model and subset names. These conventions are confined to [historical_metrics.py](historical_metrics.py).

The archived prediction audit identified three backtest cells that differ at the paper’s displayed precision. They are the CSI 500 Modern TCN Sharpe ratio, CSI 1000 No TAG turnover and full-market TiDE Sharpe dispersion. Replay reports computed values without overriding them.

## Replaying the original formula without name adjustments

Use the first command for the historical predictions and the second for the scores from a completed [five-seed forecast study](../docs/guide.md#five-seed-forecasts). Both use the supplied returns. No reference portfolio is formed.

```bash
market=csi300  # or csi500
scripts/replay.sh --source predictions --subset "$market" --model all \
  --without-name-adjustments --out "runs/replay-$market/archive"
scripts/replay_spreads.sh --market "$market" --study "runs/forecast-$market" \
  --out "runs/replay-$market/five-seed"
```

The archive command uses the default unscaled mode and preserves the historical field names. It sets the name adjustment to zero throughout, including in the rolling dispersion calculations. The second command keeps the study’s four forecast metrics and reports the historical spread statistics per seed, then computes means and sample SDs. The first, isolated 15:00 signal is excluded from the spread calculation to match the original 241 complete signal days.

For each signal, subtract the median return below the median score from the median return above it. Remove 0.001 and average the 16 spreads on that signal date. This produces one daily spread with a flat 0.1% deduction. Annual return is the daily mean × 242. Volatility is the sample SD × √242. The historical `ir` field is AR divided by volatility, labeled **AR/Vol** in the tables. Sharpe subtracts the 2% annual hurdle before division. Historical drawdown starts at the first day’s compounded value. Turnover counts group membership changes.

The [labels overlap](../docs/data.md#return-timing), and the final 17 signal outcomes extend into 2025. These statistics describe the separation of the two groups. They ignore position sizes and cannot distinguish equal-weight and CVXPY allocations. Use [observed execution prices](../docs/guide.md#portfolio-metrics) for trading-account returns and drawdowns.
