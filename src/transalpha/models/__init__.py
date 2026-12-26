"""Model registry for Tables 2 and 3."""

import json
from importlib import import_module
from importlib.resources import files

from .core import TransAlpha

BASELINES = json.loads(files(__package__).joinpath("baselines.json").read_text())
VARIANTS = ("transalpha", "transalpha_no_csd", "transalpha_no_temporal")
MODELS = (*VARIANTS, *BASELINES)


def build(name, features, *, width=64, dropout=0.5):
    if name in VARIANTS:
        return TransAlpha(
            features,
            width,
            dropout,
            csd=name != "transalpha_no_csd",
            tag=name != "transalpha_no_temporal",
        )
    if name not in BASELINES:
        raise ValueError(f"Unknown model {name!r}")
    module = import_module(f".{name}", __package__)
    return getattr(module, f"get_{name}_model")(input_size=features, **BASELINES[name])
