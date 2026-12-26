import json

import h5py
import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr

from transalpha.cli import main
from transalpha.data import Panel, data_root, split_file
from transalpha.engine import check_order, predict
from transalpha.metrics import portfolio, summarize
from transalpha.models import build


def test_no_hidden_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSALPHA_DATA", str(tmp_path))
    assert data_root() == tmp_path
    with pytest.raises(ValueError, match="Expected exactly one"):
        split_file(tmp_path, "train")
    with pytest.raises(SystemExit):
        main(["check"])


def test_panel(market):
    path = split_file(market / "processed" / "csi300", "test")
    panel = Panel(path)
    with h5py.File(path) as h:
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
    panel = Panel(split_file(market / "processed" / "csi300", "test"))
    net = build(name, panel.x.shape[1])
    net.eval()
    x, _ = panel.batch(0, "cpu")
    expected = net(x).detach().numpy().ravel()
    frame = predict(net, panel, "cpu")
    first = frame[frame.time == panel.labels[0]]
    np.testing.assert_allclose(first.prediction, expected)
    summary, _ = summarize(frame)
    assert "sharpe" not in summary
    for key, fn in [("ic", pearsonr), ("rank_ic", spearmanr)]:
        actual = np.nanmean([fn(g.prediction, g.target)[0] for _, g in frame.groupby("time")])
        assert summary[key] == pytest.approx(actual, abs=1e-6)
    gross = portfolio(frame)
    charged = portfolio(frame, cost_bps=5)
    np.testing.assert_allclose(gross.net - charged.net, 2 * gross.turnover * 5 / 10000, atol=1e-12)


def test_train_reload_tune(market, tmp_path):
    opts = ["--data", str(market), "--device", "cpu"]
    main(["check", *opts[:2]])
    training = [*opts, "--epochs", "1", "--purge-bars", "2"]
    out = tmp_path / "main"
    main(["run", *training, "--out", str(out)])
    report = json.loads((out / "evaluation" / "metrics.json").read_text())
    assert report["intervals"] == 17
    test = tmp_path / "evaluation"
    cmd = ["evaluate", *opts, "--checkpoint", str(out / "best.pt"), "--out", str(test)]
    main(cmd)
    assert json.loads((test / "metrics.json").read_text()) == report
    with pytest.raises(SystemExit):
        main(cmd)
    main(
        [
            "tune",
            *training,
            "--model",
            "dlinear",
            "--rates",
            ".001",
            ".002",
            "--out",
            str(tmp_path / "search"),
        ]
    )
    trials = json.loads((tmp_path / "search" / "trials.json").read_text())
    assert trials[0]["validation_mse"] <= trials[1]["validation_mse"]
