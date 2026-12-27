"""Check both portfolios and multi-seed reports against real CSI 300 rows."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest
from transalpha.cli import main
from transalpha.config import DEFAULTS, Run, data_root
from transalpha.optimize import relative_variance, validate_optimizer
from transalpha.study import validate_study
from transalpha.summary import collect


@pytest.mark.parametrize("seeds", [[42], [1, 2, 3, 4, 5, 6], [42, 42, 44], [-1, 2, 3]])
def test_distinct_seeds(seeds):
    with pytest.raises(ValueError, match="seeds"):
        validate_study({"models": ["gru"], "seeds": seeds})


def test_risk_uses_completed_bars_only(priced_market):
    with h5py.File(priced_market / "processed/csi300/execution.h5") as h:
        close = h["close"][:]
    risk = relative_variance(close, 8, 0.05)
    for t in (15, 23, 31):
        prefix = close[: t + 1]
        np.testing.assert_allclose(risk[t], relative_variance(prefix, 8, 0.05)[-1])
        moves = prefix[-8:] / prefix[-9:-1] - 1
        var = moves.var(axis=0, ddof=1)
        np.testing.assert_allclose(risk[t], np.maximum(var / np.median(var[var > 0]), 0.05))


def test_constant_moves_do_not_shift_risk_scale():
    """The last nonzero move for 600027.SH left the window on 24 July 2024."""
    path = data_root() / "processed/csi300/execution.h5"
    if not path.exists():
        pytest.skip("Requires the released CSI 300 execution prices")
    with h5py.File(path) as h:
        names = h["ticker"].asstr()[:].tolist()
        times = h["time"].asstr()[:].tolist()
        start = times.index("20240724_141500")
        close = h["close"][: start + 2]
    risk = relative_variance(close, 64, 0.05)
    for t in (start, start + 1):
        moves = close[t - 63 : t + 1] / close[t - 64 : t] - 1
        flat = moves[:, names.index("600027.SH")]
        assert np.isfinite(flat).sum() >= 2 and np.nanmax(abs(flat)) == 0
        valid = np.isfinite(moves).sum(axis=0) >= 2
        var = np.nanvar(moves[:, valid], axis=0, ddof=1)
        expected = np.maximum(var / np.median(var[var > 0]), 0.05)
        np.testing.assert_allclose(risk[t, valid], expected, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(risk[t, ~valid], 1.0)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_l1_penalty(value):
    with pytest.raises(ValueError, match="L1 penalty"):
        validate_optimizer({**DEFAULTS["optimization"], "l1_penalty": value})


@pytest.mark.parametrize("fee_bps,kappa", [(0, 1), (10, 1), (10, 0)])
def test_portfolios(priced_market, tmp_path, fee_bps, kappa):
    pytest.importorskip("cvxpy")
    root = ["--data", str(priced_market), "--out", str(tmp_path)]
    main(["run", *root, "--epochs", "1", "--purge-bars", "2", "--device", "cpu"])
    run = Run(tmp_path, "csi300", "transalpha", 42)
    with pytest.raises(SystemExit):
        main(["optimize", *root, "--horizon-bars", "1"])
    opts = ["--cost-bps", str(fee_bps)]
    main(["backtest", *root, *opts])
    if not kappa:
        opts.extend(["--l1-penalty", "0"])
    with pytest.raises(SystemExit):
        main(["optimize", *root, *opts])
    assert not run.weights.exists()
    opts.extend(["--max-weight", ".25"])
    main(["optimize", *root, *opts])
    main(["verify", *root, *opts])
    with h5py.File(run.weights) as weights, h5py.File(run.predictions) as h:
        np.testing.assert_array_equal(weights["time"][:], h["time"][:-1])
        np.testing.assert_array_equal(weights["execution_time"][:], h["time"][1:])
        assert json.loads(weights.attrs["optimization"])["l1_penalty"] == kappa
        assert not np.allclose(weights["equal"][:], weights["optimized"][:])
    for stem in ("portfolio", "optimized"):
        ledger = pd.read_csv(run.metrics / (stem + ".csv.gz"))
        fee = ledger.closed * fee_bps / 10000
        assert "benchmark" not in ledger
        if fee_bps == 0:
            np.testing.assert_allclose(ledger.gross, ledger.net, atol=1.0e-12)
        assert ledger.closed.iloc[0] == 0 and ledger.closed.iloc[-1] > 0.95
        np.testing.assert_allclose(ledger.cost, fee, atol=1e-12)
        np.testing.assert_allclose(ledger.nav, (1 + ledger.net).cumprod())
        np.testing.assert_allclose(ledger.turnover, (ledger.buy + ledger.sell) / 2)
        report = json.loads(
            (
                run.metrics / ("backtest.json" if stem == "portfolio" else "optimized.json")
            ).read_text()
        )
        nav = np.r_[1.0, ledger.nav.values[15::16]]
        daily = nav[1:] / nav[:-1] - 1
        assert report["ir"] is None and "benchmark_return" not in report
        assert report["days"] == 2 and report["intervals"] == 32
        assert report["annual_return"] == pytest.approx(242 * daily.mean())
        assert report["max_drawdown"] == pytest.approx((1 - nav / np.maximum.accumulate(nav)).max())
        assert report["return_to_volatility"] == pytest.approx(
            np.sqrt(242) * daily.mean() / daily.std(ddof=1)
        )
        assert report["sharpe"] == pytest.approx(
            np.sqrt(242) * (daily.mean() - 0.02 / 242) / daily.std(ddof=1)
        )
    last = run.metrics / "optimized.json"
    record = json.loads(last.read_text())
    assert record["optimization"]["l1_penalty"] == kappa
    # A mismatched penalty must fail even when the fee is unchanged.
    with pytest.raises(SystemExit):
        main(["verify", *root, *opts, "--l1-penalty", str(1 - kappa)])
    record["sharpe"] = None
    last.write_text(json.dumps(record))
    with pytest.raises(SystemExit):
        main(["verify", *root, *opts])


def test_multi_seed_study(priced_market, tmp_path):
    market = priced_market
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
    ]
    main(["study", "--out", str(tmp_path), *opts])
    run = Run(tmp_path, "csi300", models[0], seeds[0])
    tag = "csi300/seeds-42-43-44"
    tables = tmp_path / "metrics" / tag
    plots = tmp_path / "plots" / tag
    rows = pd.read_csv(tables / "per_seed.csv")
    assert rows.ir.isna().all()
    assert len(rows) == len(models) * len(seeds) * 2
    risk = pd.read_csv(tables / "risk_by_seed.csv")
    assert len(risk) == len(rows) * 2
    for basis, col in [("net", "cumulative_pnl"), ("gross", "gross_return")]:
        np.testing.assert_allclose(risk[risk.basis == basis].cumulative_pnl, rows[col])
    np.testing.assert_allclose(risk[risk.basis == "net"].sharpe, rows.sharpe)
    baseline = rows[rows.strategy == "equal"].pivot(index="seed", columns="model", values="rank_ic")
    table = pd.read_csv(tables / "results.csv", index_col="model")
    assert table.ir.isna().all() and table.ir_std.isna().all()
    assert list(table.index) == ["transalpha", "dlinear"]
    scores = pd.read_csv(tables / "forecasts.csv", index_col="model")
    assert "rank_ic" not in table and "sharpe" not in scores
    assert scores.loc["transalpha", "rank_ic"] == pytest.approx(baseline.transalpha.mean())
    assert scores.loc["transalpha", "rank_ic_std"] == pytest.approx(baseline.transalpha.std())
    delta = baseline.transalpha_no_csd - baseline.transalpha
    ablation = pd.read_csv(tables / "forecast_ablations.csv", index_col="model")
    assert ablation.loc["transalpha_no_csd", "delta_rank_ic_std"] == pytest.approx(delta.std())
    daily = pd.read_csv(tables / "daily_pnl.csv.gz")
    ledger = pd.read_csv(run.metrics / "optimized.csv.gz")
    curve = daily[
        (daily.model == run.model) & (daily.seed == run.seed) & (daily.strategy == "optimized")
    ]
    assert curve.cumulative_pnl.iloc[-1] == pytest.approx((1 + ledger.net).prod() - 1)
    assert (plots / "pnl/transalpha.pdf").is_file()
    for name in (
        "forecasts",
        "forecast_ablations",
        "results",
        "results_optimized",
        "ablations",
        "ablations_optimized",
        "gross_equal",
        "gross_optimized",
        "gross_equal_ablations",
        "gross_optimized_ablations",
        "pnl_gross_equal",
        "pnl_gross_optimized",
        "pnl_equal",
        "pnl_optimized",
        "heatmap",
        "dendrogram",
    ):
        for suffix in (".png", "-dark.png", ".pdf"):
            assert (plots / (name + suffix)).stat().st_size > 0
    optimized = pd.read_csv(tables / "results_optimized.csv", index_col="model")
    assert "rank_ic" not in optimized
    subset = rows[(rows.model == "transalpha") & (rows.strategy == "optimized")]
    assert optimized.loc["transalpha", "turnover"] == pytest.approx(subset.turnover.mean())
    from transalpha.pnl import mean_paths
    from transalpha.tables import PORTFOLIO_DISPLAY, ranks

    standings = ranks(table, PORTFOLIO_DISPLAY)
    assert standings.annual_volatility.idxmin() == table.annual_volatility.idxmin()
    assert standings.max_drawdown.idxmin() == table.max_drawdown.idxmin()
    assert standings.turnover.idxmin() == table.turnover.idxmin()
    for strategy in ("equal", "optimized"):
        paths = mean_paths(daily, models, strategy)
        gross_paths = mean_paths(daily, models, strategy, gross=True)
        assert paths.shape == gross_paths.shape == (2, 3)
        for model in models:
            final = rows[(rows.model == model) & (rows.strategy == strategy)].cumulative_pnl
            assert paths.iloc[-1][model] == pytest.approx(final.mean())
            before = rows[(rows.model == model) & (rows.strategy == strategy)].gross_return
            assert gross_paths.iloc[-1][model] == pytest.approx(before.mean())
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
    check_args = [
        "summary",
        "--out",
        str(tmp_path),
        "--models",
        *models,
        "--seeds",
        *map(str, seeds),
        "--verify-only",
    ]
    main(check_args)
    summary = tables / "risk.csv"
    original = summary.read_bytes()
    changed = pd.read_csv(summary)
    changed.loc[changed.basis == "gross", "sharpe"] = changed.loc[
        changed.basis == "net", "sharpe"
    ].values
    changed.to_csv(summary, index=False)
    with pytest.raises(SystemExit):
        main(check_args)
    summary.write_bytes(original)
    observed = pd.read_csv(tables / "ablations_optimized.csv")
    observed.loc[0, "annual_return"] = observed.loc[1, "annual_return"]
    observed.to_csv(tables / "ablations_optimized.csv", index=False)
    with pytest.raises(SystemExit):
        main(check_args)
    last = run.metrics / "optimized.json"
    record = json.loads(last.read_text())
    record["cost_bps"] = 1.0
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


def test_ablations_do_not_rank(monkeypatch, priced_market, tmp_path):
    pytest.importorskip("matplotlib")
    from transalpha import tables
    from transalpha.models import VARIANTS
    from transalpha.style import ABLATION_ORDER, LABELS

    assert [LABELS[n] for n in ABLATION_ORDER] == ["TransAlpha", "w/o TAG", "w/o CSD", "w/o SP"]

    def no_ranking(*args, **kwargs):
        pytest.fail("Ablations must not be ranked")

    monkeypatch.setattr(tables, "ranks", no_ranking)
    args = ["--data", str(priced_market), "--out", str(tmp_path)]
    main(
        ["ablations", *args, "--device", "cpu", "--epochs", "1", "--purge-bars", "2", "--portfolio"]
    )
    main(["report", "--models", *VARIANTS, "--out", str(tmp_path)])


def test_l1_decisions_use_marked_holdings(priced_market, tmp_path, monkeypatch):
    """Compare both rules on identical forecasts and reconstruct the second decision."""
    pytest.importorskip("cvxpy")
    from transalpha import optimize as module

    args = ["--data", str(priced_market), "--out", str(tmp_path)]
    main(["run", *args, "--epochs", "1", "--purge-bars", "2", "--device", "cpu"])
    run = Run(tmp_path, "csi300", "transalpha", 42)
    saved = []
    solver = module.allocate

    def inspect(pred, ids, previous, holdings, high, low, index, **kw):
        params = kw["options"]
        target = solver(pred, ids, previous, holdings, high, low, index, **kw)
        other = solver(
            pred,
            ids,
            previous,
            holdings,
            high,
            low,
            index,
            risk_by_time=kw["risk_by_time"],
            options={**params, "l1_penalty": 0.0},
        )
        saved.append(
            (
                index,
                holdings.copy(),
                np.abs(target - holdings).sum(),
                np.abs(other - holdings).sum(),
            )
        )
        return target

    monkeypatch.setattr(module, "allocate", inspect)
    main(["optimize", *args, "--max-weight", ".25"])
    with (
        h5py.File(run.weights) as weights,
        h5py.File(priced_market / "processed/csi300/execution.h5") as prices,
    ):
        first = weights["optimized"][0].astype(float)
        i = saved[0][0] + 1
        assert saved[1][0] == i
        assert prices["traded"][i].all()
        marked = first * (prices["close"][i] / prices["open"][i])
        expected = marked / (1 + (marked - first).sum())
    np.testing.assert_array_equal(saved[0][1], 0)
    np.testing.assert_allclose(saved[1][1], expected, atol=1e-9)
    assert not np.allclose(expected, first)
    # Conditional on the SAME previous positions and risk, the L1 term cannot
    # increase L1 distance at the optimum. Realized turnover also depends on fills.
    assert all(actual <= control + 1e-6 for _, _, actual, control in saved)
    assert any(actual < control - 1e-4 for _, _, actual, control in saved)
