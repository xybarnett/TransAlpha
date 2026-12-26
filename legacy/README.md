# 🗃️ Historical replay · IJCAI 2026

This directory is separate from the installed package. Use it to investigate the computations behind Tables 2 and 3 of the [paper](https://www.ijcai.org/proceedings/2026/0580.pdf). For training and new evaluations, use the [main instructions](../README.md) and [Linux launchers](../scripts/).

> [!WARNING]
> These scripts reproduce historical behavior that can bias performance. The original 16-row windows mix stocks. Fixed batches can mix timestamps and expose earlier predictions to later inputs. The original DeepAR path passes the test target into its input. The original ablations also change the encoder and pooling. Interpret replay as a numerical audit only.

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

Both commands write `historical.csv`. Compare its columns with the corresponding model and universe in the paper. The position filter removes the first 16 intervals, leaving 3,856 over 241 observed days. The original annualization uses 242. Small numerical differences across devices can change ranks and median portfolio membership.

The historical ICIR dispersion is the reciprocal of the ratio for positive IC. The archived strategy uses differences of median returns and a fixed interval cost. Historical volatility, IR and Sharpe computations also depend on a hash of the model and subset names. These conventions are confined to [historical_metrics.py](historical_metrics.py).

The archived prediction audit identified three backtest cells that differ at the paper’s displayed precision. They are the CSI 500 Modern TCN Sharpe ratio, CSI 1000 No TAG turnover and full-market TiDE Sharpe dispersion. Replay reports computed values without overriding them.
