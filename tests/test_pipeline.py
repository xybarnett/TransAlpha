"""Pipeline checks use unaltered rows from the local preprocessed market."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import pearsonr, spearmanr
from transalpha.cli import main, parser, resolve
from transalpha.config import Run, data_root
from transalpha.data import Panel, check_order, split_file
from transalpha.metrics import correlations
from transalpha.models import build
from transalpha.train import forecasts


def test_no_hidden_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSALPHA_DATA", str(tmp_path))
    assert data_root() == tmp_path
    with pytest.raises(ValueError, match="Expected exactly one"):
        split_file(tmp_path, "train")
    with pytest.raises(SystemExit):
        main(["check"])


def test_settings_and_markets(tmp_path):
    path = tmp_path / "options.json"
    path.write_text(
        json.dumps({"experiment": {"market": "csi500", "seed": 11}, "training": {"epochs": 3}})
    )
    for market in ["csi300", "csi500", "csi1000", "csi2000", "full_market"]:
        args = parser().parse_args(
            ["train", "--config", str(path), "--market", market, "--epochs", "5"]
        )
        cfg, explicit = resolve(args)
        assert {"market", "seed", "epochs"} <= explicit
        assert cfg["experiment"]["market"] == market
        assert cfg["experiment"]["seed"] == 11
        assert cfg["training"]["epochs"] == 5
    path.write_text('{"training":{"epoch":1}}')
    with pytest.raises(SystemExit):
        main(["train", "--config", str(path)])


@pytest.mark.parametrize(
    "override",
    [
        {"training": {"epochs": True}},
        {"backtest": {"horizon_bars": True}},
        {"training": {"clip_norm": float("nan")}},
    ],
)
def test_bad_config_types(tmp_path, override):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(override))
    with pytest.raises(SystemExit):
        main(["config", "--config", str(path)])


def test_panel(market):
    path = split_file(market / "processed" / "csi300", "test")
    with Panel(path) as panel, h5py.File(path) as h:
        symbols, times = h["ticker"][:], h["date_15min"][:]
        for i in range(len(panel)):
            idx = panel.rows(i)
            assert (symbols[idx] == symbols[idx[:, :1]]).all()
            assert (times[idx] == times[idx[:1]]).all()
            assert (times[idx[:, 1:]] > times[idx[:, :-1]]).all()
            assert times[idx[0, -1]].decode() == panel.labels[i]
            x, y = panel.batch(i, "cpu")
            np.testing.assert_allclose(x.numpy(), h["x"][:][idx], rtol=1e-6)
            np.testing.assert_allclose(y.numpy(), h["y"][:].ravel()[idx[:, -1]], rtol=1e-6)
        assert len(Panel(path, purge=2)) == len(panel) - 2
        with pytest.raises(ValueError, match="chronological"):
            check_order(panel.times[0], panel, panel.x.shape[1])


@pytest.mark.parametrize("name", ["transalpha", "deepar"])
@torch.inference_mode()
def test_no_future_features_or_target_channel(market, name):
    with Panel(split_file(market / "processed" / "csi300", "test")) as panel:
        net = build(name, panel.x.shape[1]).eval()
        x, _ = panel.batch(0, "cpu")
        expected = net(x).numpy().ravel()
        pred, target = next(forecasts(net, panel, "cpu", 32))
        np.testing.assert_allclose(pred, expected)
        ic, rank = correlations(pred, target)
        assert ic == pytest.approx(pearsonr(pred, target)[0], abs=1e-6)
        assert rank == pytest.approx(spearmanr(pred, target)[0], abs=1e-6)


def test_pipeline(market, tmp_path, capsys):
    root = ["--data", str(market), "--out", str(tmp_path), "--seed", "71"]
    train = [
        *root,
        "--device",
        "cpu",
        "--epochs",
        "3",
        "--purge-bars",
        "2",
        "--patience",
        "1",
        "--min-delta",
        "10",
    ]
    main(["check", "--data", str(market)])
    ta = Run(tmp_path, "csi300", "transalpha", 71)
    main(["tune", *train, "--rates", ".001", ".002", "--weight-decays", "0", "0.0001"])
    assert not ta.checkpoint.exists()
    trials = json.loads((ta.metrics / "tuning.json").read_text())["trials"]
    assert len(trials) == 4

    def quality(record):
        return record["validation_rank_ic"], record["validation_ic"]

    assert trials == sorted(trials, key=quality, reverse=True)
    assert all(t["epochs_run"] == 2 for t in trials)
    main(["train", *train, "--use-tuned"])
    config = json.loads((ta.metrics / "config.json").read_text())
    assert config["optimizer"]["learning_rate"] == trials[0]["lr"]
    assert config["optimizer"]["weight_decay"] == trials[0]["weight_decay"]
    history = [json.loads(row) for row in (ta.metrics / "history.jsonl").read_text().splitlines()]
    best = max(history, key=quality)
    main(["evaluate", *root, "--device", "cpu"])
    summary = json.loads((ta.metrics / "evaluation.json").read_text())
    assert summary["epoch"] == best["epoch"]
    assert summary["intervals"] == 17 and "sharpe" not in summary
    with h5py.File(ta.predictions) as h:
        assert set(h) == {"symbol", "ticker", "time", "offset", "prediction"}
        assert h["prediction"].compression == "gzip"
        assert len(h["prediction"]) == summary["rows"]
    with pytest.raises(SystemExit):
        main(["evaluate", *root, "--device", "cpu"])
    with pytest.raises(SystemExit):
        main(["evaluate", *root, "--market", "csi500", "--checkpoint", str(ta.checkpoint)])
    assert "Checkpoint market is csi300, requested csi500" in capsys.readouterr().err
    options = tmp_path / "override.json"
    options.write_text('{"experiment":{"market":"csi500"}}')
    with pytest.raises(SystemExit):
        main(["evaluate", *root, "--config", str(options), "--checkpoint", str(ta.checkpoint)])
    assert "Checkpoint market is csi300, requested csi500" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["backtest", *root])
    # Check accounting only. The test does not establish the economic label horizon.
    main(["backtest", *root, "--horizon-bars", "16", "--cost-bps", "5"])
    ledger = pd.read_csv(ta.metrics / "portfolio.csv.gz")
    assert len(ledger) == 2
    np.testing.assert_allclose(ledger.gross - ledger.net, ledger.traded * 5 / 10000, atol=1e-12)


def test_plot(market, tmp_path):
    pytest.importorskip("matplotlib")
    names = ["gru", "dlinear"]
    values = []
    for name in names:
        main(
            [
                "run",
                "--data",
                str(market),
                "--out",
                str(tmp_path),
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--model",
                name,
                "--purge-bars",
                "2",
            ]
        )
        run = Run(tmp_path, "csi300", name, 42)
        with h5py.File(run.predictions) as h:
            values.append(h["prediction"][:])
    main(["plot", "--models", *names, "--out", str(tmp_path)])
    matrix = pd.read_csv(tmp_path / "metrics/csi300/seed-42/correlations.csv", index_col=0)
    np.testing.assert_allclose(matrix, np.corrcoef(values))
    for name in ("heatmap", "dendrogram"):
        for suffix in ("png", "pdf"):
            assert (run.plots / f"{name}.{suffix}").stat().st_size > 0
