"""Check both portfolios and multi-seed reports against real CSI 300 rows."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest
from transalpha.cli import main
from transalpha.config import DEFAULTS, Run
from transalpha.data import Panel, split_file
from transalpha.optimize import relative_variance
from transalpha.study import validate_study
from transalpha.summary import collect


@pytest.mark.parametrize("seeds", [[42], [1, 2, 3, 4, 5, 6], [42, 42, 44], [-1, 2, 3]])
def test_distinct_seeds(seeds):
    with pytest.raises(ValueError, match="seeds"):
        validate_study({"models": ["gru"], "seeds": seeds})


def test_risk_uses_completed_bars_only(market):
    with Panel(split_file(market / "processed" / "csi300", "test")) as panel:
        risk = relative_variance(panel, 8, 0.05)
        for i, end in enumerate(panel.ends):
            slot = end + panel.grid.shape[-1] - 1
            historical = panel.returns[panel.row_index[slot - 8 : slot]]
            var = historical.var(axis=0, ddof=1)
            np.testing.assert_allclose(risk[i], np.maximum(var / np.median(var), 0.05))


def test_portfolios(market, tmp_path):
    pytest.importorskip("cvxpy")
    root = ["--data", str(market), "--out", str(tmp_path)]
    main(["run", *root, "--epochs", "1", "--purge-bars", "2", "--device", "cpu"])
    run = Run(tmp_path, "csi300", "transalpha", 42)
    with pytest.raises(SystemExit):
        main(["optimize", *root, "--horizon-bars", "2"])
    opts = ["--horizon-bars", "1", "--cost-mode", "closed", "--cost-bps", "10"]
    main(["backtest", *root, *opts])
    with pytest.raises(SystemExit):
        main(["optimize", *root, *opts])
    assert not run.weights.exists()
    with pytest.raises(SystemExit):
        main(["optimize", *root, "--horizon-bars", "1", "--max-weight", ".25"])
    main(["optimize", *root, *opts, "--max-weight", ".25"])
    with (
        Panel(split_file(run.inputs(market), "test")) as panel,
        h5py.File(run.predictions) as scores,
        h5py.File(run.weights) as weights,
    ):
        np.testing.assert_array_equal(weights["time"].asstr()[:], panel.labels)
        np.testing.assert_array_equal(weights["ticker"].asstr()[:], panel.symbols)
        assert not np.allclose(weights["equal"][:], weights["optimized"][:])
        options = DEFAULTS["optimization"]
        risk = relative_variance(panel, options["lookback"], options["variance_floor"])
        for name, filename in (("equal", "portfolio"), ("optimized", "optimized")):
            matrix = weights[name][:].astype(float)
            np.testing.assert_allclose(matrix.clip(min=0).sum(axis=1), 0.5, atol=1e-6)
            np.testing.assert_allclose(matrix.clip(max=0).sum(axis=1), -0.5, atol=1e-6)
            assert np.max(np.abs(matrix)) <= 0.25
            ledger = pd.read_csv(run.metrics / f"{filename}.csv.gz")
            for i, row in enumerate(matrix):
                start, stop = scores["offset"][i : i + 2]
                pred = scores["prediction"][start:stop].astype(float)
                assert (row[pred <= np.median(pred)] <= 0).all()
                assert (row[pred >= np.median(pred)] >= 0).all()
                if name == "optimized":
                    z = (pred - pred.mean()) / pred.std()
                    previous = matrix[i - 1] if i else 0

                    def objective(w):
                        return (
                            z @ w
                            - 0.5 * options["risk_aversion"] * (risk[i] @ (w * w))
                            - 0.5 * options["turnover_penalty"] * np.square(w - previous).sum()
                        )

                    assert objective(row) >= objective(weights["equal"][i].astype(float)) - 1e-6
                gross = row @ panel.returns[panel.rows(i)[:, -1]]
                assert ledger.gross.iloc[i] == pytest.approx(gross, abs=1e-8)
            trades = np.abs(np.diff(matrix, axis=0, prepend=0)).sum(axis=1)
            trades[-1] += np.abs(matrix[-1]).sum()
            np.testing.assert_allclose(ledger.turnover, trades / 2, atol=1e-7)
            assert ledger.closed.sum() == pytest.approx(trades.sum() / 2)
            np.testing.assert_allclose(ledger.gross - ledger.net, 0.001 * ledger.closed, atol=1e-12)


def test_multi_seed_study(market, tmp_path):
    pytest.importorskip("cvxpy")
    pytest.importorskip("matplotlib")
    models = ["transalpha", "transalpha_no_csd", "dlinear"]
    seeds = [42, 43, 44]
    opts = [
        "--seeds",
        *map(str, seeds),
        "--data",
        str(market),
        "--device",
        "cpu",
        "--models",
        *models,
        "--purge-bars",
        "2",
        "--epochs",
        "1",
        "--max-weight",
        ".25",
        "--horizon-bars",
        "1",
    ]
    main(["study", "--out", str(tmp_path), *opts])
    run = Run(tmp_path, "csi300", models[0], seeds[0])
    tag = "csi300/seeds-42-43-44"
    tables = tmp_path / "metrics" / tag
    plots = tmp_path / "plots" / tag
    rows = pd.read_csv(tables / "per_seed.csv")
    assert len(rows) == len(models) * len(seeds) * 2
    baseline = rows[rows.strategy == "equal"].pivot(index="seed", columns="model", values="rank_ic")
    table = pd.read_csv(tables / "results.csv", index_col="model")
    assert list(table.index) == ["transalpha", "dlinear"]
    assert table.loc["transalpha", "rank_ic"] == pytest.approx(baseline.transalpha.mean())
    assert table.loc["transalpha", "rank_ic_std"] == pytest.approx(baseline.transalpha.std())
    delta = baseline.transalpha_no_csd - baseline.transalpha
    ablation = pd.read_csv(tables / "ablations.csv", index_col="model")
    assert ablation.loc["transalpha_no_csd", "delta_rank_ic_std"] == pytest.approx(delta.std())
    daily = pd.read_csv(tables / "daily_pnl.csv.gz")
    ledger = pd.read_csv(run.metrics / "optimized.csv.gz")
    curve = daily[
        (daily.model == run.model) & (daily.seed == run.seed) & (daily.strategy == "optimized")
    ]
    assert curve.cumulative_pnl.iloc[-1] == pytest.approx((1 + ledger.net).prod() - 1)
    assert (plots / "pnl/transalpha.pdf").is_file()
    for name in (
        "results",
        "results_optimized",
        "ablations",
        "ablations_optimized",
        "pnl_equal",
        "pnl_optimized",
        "heatmap",
        "dendrogram",
    ):
        for suffix in (".png", "-dark.png", ".pdf"):
            assert (plots / (name + suffix)).stat().st_size > 0
    optimized = pd.read_csv(tables / "results_optimized.csv", index_col="model")
    np.testing.assert_allclose(optimized.rank_ic, table.rank_ic)
    subset = rows[(rows.model == "transalpha") & (rows.strategy == "optimized")]
    assert optimized.loc["transalpha", "turnover"] == pytest.approx(subset.turnover.mean())
    from transalpha.pnl import mean_paths
    from transalpha.tables import ranks

    standings = ranks(table)
    assert standings.rank_ic.idxmin() == table.rank_ic.idxmax()
    assert standings.max_drawdown.idxmin() == table.max_drawdown.idxmin()
    assert standings.turnover.idxmin() == table.turnover.idxmin()
    for strategy in ("equal", "optimized"):
        paths = mean_paths(daily, models, strategy)
        assert paths.shape == (2, 3)
        for model in models:
            final = rows[(rows.model == model) & (rows.strategy == strategy)].cumulative_pnl
            assert paths.iloc[-1][model] == pytest.approx(final.mean())
    main(["report", "--models", *models, "--out", str(tmp_path), "--strategy", "optimized"])
    assert (run.plots / "results_optimized.png").is_file()
    for model in models:
        for seed in seeds:
            source = Run(tmp_path, "csi300", model, seed)
            dest = Run(tmp_path / "replay", "csi300", model, seed)
            dest.checkpoint.parent.mkdir(parents=True)
            dest.checkpoint.hardlink_to(source.checkpoint)
    main(["study", "--out", str(tmp_path / "replay"), *opts, "--from-checkpoints"])
    replay = pd.read_csv(tmp_path / "replay" / "metrics" / tag / "per_seed.csv")
    pd.testing.assert_frame_equal(rows, replay)
    last = run.metrics / "optimized.json"
    record = json.loads(last.read_text())
    record["cost_mode"] = "closed"
    last.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="settings"):
        collect(run, models, seeds)


def test_extend_forecasts_to_five_seeds(market, tmp_path):
    pytest.importorskip("matplotlib")
    models = ["transalpha", "transalpha_no_csd", "dlinear"]
    seeds = [42, 43, 44, 45, 46]
    assert DEFAULTS["study"]["seeds"] == seeds
    opts = [
        "study",
        "--out",
        str(tmp_path),
        "--data",
        str(market),
        "--forecast-only",
        "--device",
        "cpu",
        "--models",
        *models,
        "--purge-bars",
        "2",
        "--epochs",
        "1",
    ]
    old = list(map(str, seeds[:3]))
    with pytest.raises(SystemExit):
        main([*opts, "--reuse-seeds", "47"])
    with pytest.raises(SystemExit):
        main([*opts, "--reuse-seeds", *old])
    main([*opts, "--seeds", *old])
    initial = tmp_path / "metrics/csi300/seeds-42-43-44-forecasts/per_seed.csv"
    before = initial.read_bytes()
    run = Run(tmp_path, "csi300", "transalpha", seeds[0])
    stamp = run.checkpoint.stat().st_mtime_ns
    with pytest.raises(SystemExit):
        main([*opts, "--epochs", "2", "--reuse-seeds", *old])
    assert not Run(tmp_path, "csi300", "transalpha", 45).checkpoint.exists()
    main([*opts, "--reuse-seeds", *old])
    assert run.checkpoint.stat().st_mtime_ns == stamp and initial.read_bytes() == before
    assert not (tmp_path / "weights").exists()
    tag = "csi300/seeds-42-43-44-45-46-forecasts"
    path = tmp_path / "metrics" / tag
    rows = pd.read_csv(path / "per_seed.csv")
    assert len(rows) == len(models) * len(seeds)
    assert not rows.duplicated(["model", "seed"]).any()
    assert "strategy" not in rows and "sharpe" not in rows
    assert not (path / "portfolios.csv").exists()
    scores = rows.pivot(index="seed", columns="model", values="rank_ic")
    assert list(scores.index) == seeds
    full = pd.read_csv(path / "results.csv", index_col="model")
    assert full.loc["transalpha", "rank_ic"] == pytest.approx(scores.transalpha.mean())
    assert full.loc["transalpha", "rank_ic_std"] == pytest.approx(scores.transalpha.std())
    ablated = pd.read_csv(path / "ablations.csv", index_col="model")
    change = scores.transalpha_no_csd - scores.transalpha
    assert ablated.loc["transalpha_no_csd", "delta_rank_ic_std"] == pytest.approx(change.std())
    for fig in ("results", "ablations", "heatmap", "dendrogram"):
        assert (tmp_path / "plots" / tag / (fig + "-dark.png")).is_file()


def test_architecture_trace(market, tmp_path):
    pytest.importorskip("matplotlib")
    from transalpha.architecture import forward_example

    flags = ["--out", str(tmp_path), "--data", str(market)]
    main(["run", *flags, "--device", "cpu", "--epochs", "1", "--purge-bars", "2"])
    run = Run(tmp_path, "csi300", "transalpha", 42)
    sample = forward_example(run, market)
    assert sample["weights"].sum() == pytest.approx(1)
    with h5py.File(run.predictions) as scores:
        assert sample["ticker"] == scores["ticker"].asstr()[scores["symbol"][0]]
        assert sample["time"] == scores["time"].asstr()[0]
        assert sample["score"] == pytest.approx(scores["prediction"][0])
    main(["architecture", *flags])
    for suffix in (".png", "-dark.png", ".pdf"):
        assert (run.plots / ("architecture" + suffix)).stat().st_size > 0
