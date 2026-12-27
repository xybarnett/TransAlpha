"""Evaluate a saved checkpoint and stream compact scores to disk."""

import json

import h5py
import numpy as np
import pandas as pd
import torch

from .config import DEFAULTS, Run, configure, reserve, write_json
from .data import BLOCK_ROWS, Panel, check_order, split_file
from .metrics import correlations, summarize
from .models import MODELS, build
from .train import forecasts


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved.get("config", {})
    if saved.get("format") == "transalpha-v1":
        # Support the first corrected release. Original paper weights belong to legacy/.
        config["market"] = config["profile"]
        config["architecture"] = {
            k: v for k, v in config["params"].items() if k in ("width", "dropout")
        }
        config["dataset"] = {**DEFAULTS["dataset"], "history": config["history"]}
    elif saved.get("format") != "transalpha-v2":
        raise ValueError(
            "Expected a corrected checkpoint. Use scripts/replay.sh for historical weights."
        )
    if config["model"] not in MODELS or config["market"] not in DEFAULTS["markets"]:
        raise ValueError("Unknown model or market in checkpoint")
    return saved


def write_scores(path, run, panel, stream, epoch, dataset):
    """Store encoded keys and scores. Targets and returns stay in the input split."""
    counts = panel.valid[panel.ends].sum(axis=1)
    offsets = np.r_[0, counts.cumsum()]
    rows = int(offsets[-1])
    metrics = []
    with h5py.File(path, "x") as dest:
        dest.attrs.update(**run.identity, epoch=epoch, dataset=json.dumps(dataset))
        dest["time"] = np.asarray(panel.labels, dtype="S15")
        dest.create_dataset("ticker", data=panel.symbols.astype(object), dtype=h5py.string_dtype())
        dest["offset"] = offsets
        options = dict(
            shape=(rows,),
            chunks=(min(rows, BLOCK_ROWS),),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        ids = dest.create_dataset("symbol", dtype=np.min_scalar_type(len(panel.symbols)), **options)
        scores = dest.create_dataset("prediction", dtype="f4", **options)
        for i, (prediction, _) in enumerate(stream):
            selection = slice(offsets[i], offsets[i + 1])
            ids[selection] = np.flatnonzero(panel.valid[panel.ends[i]])
            scores[selection] = prediction
            # Preserve exact ties in the supplied float64 return. Never pass it to the model.
            realized = panel.returns[panel.grid[panel.ends[i], panel.valid[panel.ends[i]], -1]]
            metrics.append(correlations(prediction.astype(float), realized))
    intervals = pd.DataFrame(metrics, index=panel.labels, columns=["ic", "rank_ic"])
    intervals.index.name = "time"
    intervals["stocks"] = counts
    return intervals


def evaluate(run, cfg, data, checkpoint=None, explicit=()):
    saved = load_checkpoint(checkpoint or run.checkpoint)
    conf = saved["config"]
    for key in run.identity:
        if (not checkpoint or key in explicit) and run.identity[key] != conf[key]:
            raise ValueError(f"Checkpoint {key} is {conf[key]}, requested {run.identity[key]}")
    run = Run(run.root, conf["market"], conf["model"], conf["seed"])
    device = configure(run.seed, cfg["experiment"]["device"])
    net = build(run.model, conf["features"], **conf["architecture"])
    net.load_state_dict(saved.pop("weights"))
    net.to(device)
    summary = run.metrics / "evaluation.json"
    times = run.metrics / "intervals.csv.gz"
    test = split_file(run.inputs(data), "test")
    config = run.metrics / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != conf:
        raise ValueError("Checkpoint settings differ from the existing run configuration")
    with Panel(test, dataset=conf["dataset"]) as panel:
        check_order(conf["validation_end"], panel, conf["features"])
        reserve(summary, times, run.predictions)
        stream = forecasts(net, panel, device, cfg["training"]["chunk_size"])
        temp = run.predictions.with_suffix(".tmp")
        try:
            intervals = write_scores(temp, run, panel, stream, saved["epoch"], conf["dataset"])
            temp.replace(run.predictions)
        finally:
            temp.unlink(missing_ok=True)
    if not config.exists():
        write_json(config, conf)
    report = {**run.identity, "epoch": saved["epoch"], **summarize(intervals)}
    intervals.to_csv(times)
    write_json(summary, report)
    print(json.dumps(report, indent=2))
    print(f"Scores → {run.predictions}")
