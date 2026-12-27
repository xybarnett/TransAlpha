"""Run a market study from scratch or from released best checkpoints."""

from dataclasses import replace
from importlib.util import find_spec

import h5py
import torch

from .backtest import Execution, validate_options
from .config import reserve
from .evaluate import evaluate
from .models import MODELS, VARIANTS
from .optimize import optimize, relative_variance, validate_optimizer
from .report import read_record
from .summary import summary, summary_paths
from .train import parameters, train


def validate_study(options):
    seeds, models = options["seeds"], options["models"]
    if not (
        3 <= len(seeds) <= 5
        and all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds)
        and len(set(seeds)) == len(seeds)
    ):
        raise ValueError("Select three to five distinct unsigned 32-bit seeds")
    if not models or not all(m in MODELS for m in models) or len(set(models)) != len(models):
        raise ValueError("Select distinct supported models")
    if not all(m in MODELS for m in options["cpu_models"]) or options["cpu_threads"] < 1:
        raise ValueError("Check the CPU model list and number of threads")


def _check_existing(item, cfg, forecast_only, from_checkpoints):
    """Reject incompatible completed seeds before fitting any new models."""
    saved = read_record(item, "config.json")
    if not from_checkpoints:
        optimizer, architecture = parameters(item, cfg, None, None)
        expected = dict(
            optimizer=optimizer,
            architecture=architecture,
            training=cfg["training"],
            dataset=cfg["dataset"],
        )
        if item.model in VARIANTS:
            expected["loss"] = cfg["loss"]
        if any(saved[k] != value for k, value in expected.items()):
            raise ValueError(f"Training settings differ for reused run {item.key}")
    epoch = read_record(item, "evaluation.json")["epoch"]
    with h5py.File(item.predictions) as scores:
        if scores.attrs["epoch"] != epoch or any(
            scores.attrs[k] != v for k, v in item.identity.items()
        ):
            raise ValueError(f"Prediction identity or epoch differs for {item.key}")
    ledgers = ["intervals"]
    if not forecast_only:
        ledgers.extend(["portfolio", "optimized"])
        for name in ("backtest", "optimized"):
            record = read_record(item, name + ".json")
            expected = dict(cfg["backtest"], epoch=epoch)
            if name == "optimized":
                expected["optimization"] = cfg["optimization"]
            if any(record[k] != value for k, value in expected.items()):
                raise ValueError(f"Portfolio settings differ for reused run {item.key}")
    for name in ledgers:
        path = item.metrics / (name + ".csv.gz")
        if not path.is_file():
            raise FileNotFoundError(path)


def study(run, cfg, data, *, from_checkpoints=False, forecast_only=False, reuse_seeds=()):
    opts = cfg["study"]
    if not set(reuse_seeds) <= set(opts["seeds"]) or len(reuse_seeds) != len(set(reuse_seeds)):
        raise ValueError("--reuse-seeds must be a distinct subset of --seeds")
    if find_spec("matplotlib") is None:
        raise ValueError("Install the plots extra with pip install '.[plots]'")
    if not forecast_only:
        if any(find_spec(name) is None for name in ("cvxpy", "clarabel")):
            raise ValueError("Install the portfolio extra with pip install '.[portfolio]'")
        validate_options(cfg["backtest"])
        params = cfg["optimization"]
        validate_optimizer(params)
        execution = Execution.load(run.inputs(data), cfg["dataset"])
        risk = relative_variance(
            execution.prices.close, params["lookback"], params["variance_floor"]
        )
    reserve(*summary_paths(run, opts["seeds"], forecast_only))
    items = [
        replace(run, model=model, seed=seed) for seed in opts["seeds"] for model in opts["models"]
    ]
    # Detect missing checkpoints or occupied destinations before starting a long study.
    pending = []
    for item in items:
        if item.seed in reuse_seeds:
            _check_existing(item, cfg, forecast_only, from_checkpoints)
            continue
        pending.append(item)
        if from_checkpoints and not item.checkpoint.is_file():
            raise FileNotFoundError(item.checkpoint)
        if not from_checkpoints:
            reserve(item.checkpoint, item.metrics / "history.jsonl", item.metrics / "config.json")
        reserve(
            item.predictions, item.metrics / "evaluation.json", item.metrics / "intervals.csv.gz"
        )
        if not forecast_only:
            reserve(item.weights, item.metrics / "optimized.json")
    for item in pending:
        exp = cfg["experiment"].copy()
        if exp["device"] == "auto" and item.model in opts["cpu_models"]:
            exp.update(device="cpu", threads=opts["cpu_threads"])
        torch.set_num_threads(exp["threads"])
        local = {**cfg, "experiment": exp}
        if not from_checkpoints:
            train(item, local, item.inputs(data))
        evaluate(item, local, data)
        if not forecast_only:
            optimize(item, local, data, execution=execution, risk=risk)
    summary(run, opts["models"], opts["seeds"], forecast_only=forecast_only)
