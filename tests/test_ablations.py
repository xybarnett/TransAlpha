"""All tests use original observations from the released preprocessed CSI 300 files."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from transalpha.cli import main
from transalpha.config import Run
from transalpha.data import Panel, split_file
from transalpha.models import VARIANTS, build
from transalpha.report import results


def test_main_list(capsys):
    main(["models", "--main"])
    names = capsys.readouterr().out.splitlines()
    assert len(names) == len(set(names)) == 16
    assert set(names).intersection(VARIANTS) == {"transalpha"}


def test_pooling_and_shared_initialization(market):
    with Panel(split_file(market / "processed" / "csi300", "train")) as panel:
        x, _ = panel.batch(0, "cpu")
    models = {}
    for name in VARIANTS:
        torch.manual_seed(42)
        models[name] = build(name, x.shape[-1]).eval()

    full, no_csd, no_tag, no_sp = models.values()
    for variant in (no_csd, no_tag, no_sp):
        torch.testing.assert_close(full.input_proj[0].weight, variant.input_proj[0].weight)
    for variant in (no_csd, no_tag):
        torch.testing.assert_close(full.output_head[0].weight, variant.output_head[0].weight)
    with torch.inference_mode():
        gated = full.temporal_gate(full.input_proj(full.csd(x)))
        torch.testing.assert_close(no_sp(x), no_sp.output_head(gated.mean(dim=1)))
        torch.testing.assert_close(
            full(x), full.output_head(torch.cat([gated[:, -1], gated.amax(1)], dim=1))
        )


def test_ablations_and_report(priced_market, tmp_path):
    market = priced_market
    base = ["--market", "csi300", "--out", str(tmp_path), "--seed", "17"]
    main(
        [
            "ablations",
            *base,
            "--data",
            str(market),
            "--epochs",
            "1",
            "--purge-bars",
            "2",
            "--device",
            "cpu",
            "--portfolio",
            "--cost-mode",
            "closed",
            "--cost-bps",
            "10",
        ]
    )
    runs = [Run(tmp_path, "csi300", model, 17) for model in VARIANTS]
    folder = runs[0].tables
    table = pd.read_csv(folder / "ablations.csv", index_col="model")
    assert tuple(table.index) == (
        "transalpha",
        "transalpha_no_temporal",
        "transalpha_no_csd",
        "transalpha_no_pooling",
    )
    np.testing.assert_allclose(
        table.delta_rank_ic, table.rank_ic - table.rank_ic.iloc[0], atol=1e-12
    )
    for run in runs:
        assert run.checkpoint.is_file() and run.predictions.is_file()
        history = json.loads((run.metrics / "config.json").read_text())
        assert history["training"]["epochs"] == 1 and history["seed"] == 17
        ledger = pd.read_csv(run.metrics / "portfolio.csv.gz")
        assert ledger.closed.iloc[0] == 0
        assert ledger.closed.iloc[-1] > 0.95
        np.testing.assert_allclose(ledger.cost, ledger.closed * 0.001, atol=1e-12)
    with pytest.raises(ValueError, match="Duplicate"):
        results([runs[0], runs[0]])
    pytest.importorskip("matplotlib")
    main(["report", *base, "--models", *VARIANTS])
    summary = pd.read_csv(folder / "results.csv", index_col="model")
    pd.testing.assert_frame_equal(table.loc[summary.index, summary.columns], summary)
    assert (runs[0].plots / "results.png").read_bytes().startswith(b"\x89PNG")
    # Protect comparisons if the fee setting differs across runs.
    last = runs[-1].metrics / "backtest.json"
    report = json.loads(last.read_text())
    report["cost_bps"] = 0.0
    last.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Inconsistent"):
        results(runs)
