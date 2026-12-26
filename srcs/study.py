"""Run a market study from scratch or from released best checkpoints."""

from dataclasses import replace
from importlib.util import find_spec

import torch

from .backtest import validate_options
from .config import reserve
from .evaluate import evaluate
from .models import MODELS
from .optimize import optimize, validate_optimizer
from .summary import summary
from .train import train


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


def study(run, cfg, data, *, from_checkpoints=False):
    opts = cfg["study"]
    if any(find_spec(name) is None for name in ("matplotlib", "cvxpy", "clarabel")):
        raise ValueError("Install the study dependencies with pip install '.[plots,portfolio]'")
    validate_options(cfg["backtest"], cfg["dataset"])
    if cfg["backtest"]["horizon_bars"] != 1:
        raise ValueError("Optimization requires --horizon-bars 1")
    validate_optimizer(cfg["optimization"])
    items = [
        replace(run, model=model, seed=seed) for seed in opts["seeds"] for model in opts["models"]
    ]
    # Detect missing checkpoints or occupied destinations before starting a long study.
    for item in items:
        if from_checkpoints and not item.checkpoint.is_file():
            raise FileNotFoundError(item.checkpoint)
        if not from_checkpoints:
            reserve(item.checkpoint, item.metrics / "history.jsonl", item.metrics / "config.json")
        reserve(
            item.predictions,
            item.weights,
            item.metrics / "evaluation.json",
            item.metrics / "optimized.json",
        )
    for item in items:
        exp = cfg["experiment"].copy()
        if exp["device"] == "auto" and item.model in opts["cpu_models"]:
            exp.update(device="cpu", threads=opts["cpu_threads"])
        torch.set_num_threads(exp["threads"])
        local = {**cfg, "experiment": exp}
        if not from_checkpoints:
            train(item, local, item.inputs(data))
        evaluate(item, local, data)
        optimize(item, local, data)
    summary(run, opts["models"], opts["seeds"])
