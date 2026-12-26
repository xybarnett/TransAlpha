"""Shared configuration, run identity and output layout."""

import copy
import json
import math
import os
import random
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

DEFAULTS = json.loads(files("transalpha").joinpath("defaults.json").read_text(encoding="utf8"))


def data_root():
    return Path(os.environ.get("TRANSALPHA_DATA", DEFAULTS["experiment"]["data"])).expanduser()


def settings(overrides):
    """Merge a partial JSON override without silently accepting misspelled options."""

    def merge(target, updates, prefix=""):
        if not isinstance(updates, dict):
            raise ValueError(f"Expected an object at {prefix or 'root'}")
        for key, value in updates.items():
            if key not in target:
                raise ValueError(f"Unknown setting {prefix}{key}")
            current = target[key]
            if isinstance(current, dict):
                merge(current, value, prefix + key + ".")
            else:
                expected = (int, float) if isinstance(current, float) else type(current)
                if current is None:
                    if value is not None and type(value) is not int:
                        raise ValueError(f"Expected an integer or null at {prefix}{key}")
                elif not isinstance(value, expected) or isinstance(value, bool) != isinstance(
                    current, bool
                ):
                    raise ValueError(f"Wrong type for {prefix}{key}")
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"Nonfinite setting {prefix}{key}")
                target[key] = value

    config = copy.deepcopy(DEFAULTS)
    merge(config, overrides)
    if "TRANSALPHA_DATA" in os.environ:
        config["experiment"]["data"] = str(data_root())
    return config


def configure(seed, device):
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must fit in an unsigned 32-bit integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        selected = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("Select auto, cpu, cuda or cuda:N") from exc
    if selected.type == "cuda":
        if (selected.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"{device} is unavailable. Check visible CUDA devices.")
    elif selected.type != "cpu":
        raise ValueError("Select auto, cpu, cuda or cuda:N")
    return selected


@dataclass(frozen=True)
class Run:
    root: Path
    market: str
    model: str
    seed: int

    def inputs(self, data_root):
        return data_root / "processed" / self.market

    @property
    def tuning(self):
        return self.metrics / "tuning.json"

    @property
    def key(self):
        return Path(self.market) / self.model / f"seed-{self.seed}"

    @property
    def metrics(self):
        return self.root / "metrics" / self.key

    @property
    def checkpoint(self):
        return self.root / "checkpoints" / self.key / "best.pt"

    @property
    def predictions(self):
        return self.root / "predictions" / self.key / "scores.h5"

    @property
    def weights(self):
        return self.root / "weights" / self.key / "weights.h5"

    @property
    def tables(self):
        return self.root / "metrics" / self.market / f"seed-{self.seed}"

    @property
    def comparison(self):
        return self.tables / "correlations.csv"

    @property
    def plots(self):
        return self.root / "plots" / self.market / f"seed-{self.seed}"

    @property
    def identity(self):
        return {"market": self.market, "model": self.model, "seed": self.seed}


def reserve(*paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Select another --out root.")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf8")
