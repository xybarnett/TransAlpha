"""Paper models plus a controlled Smart Pooling ablation."""

from importlib import import_module

from ..config import DEFAULTS
from .transalpha import TransAlpha

BASELINES = DEFAULTS["baselines"]
PAPER_VARIANTS = ("transalpha", "transalpha_no_csd", "transalpha_no_temporal")
VARIANTS = (*PAPER_VARIANTS, "transalpha_no_pooling")
MODELS = (*VARIANTS, *BASELINES)


def build(name, features, *, width=None, dropout=None, parameters=None, denoising=None):
    if name in VARIANTS:
        defaults = DEFAULTS["markets"][DEFAULTS["experiment"]["market"]]
        width = defaults["width"] if width is None else width
        dropout = defaults["dropout"] if dropout is None else dropout
        return TransAlpha(
            features,
            width,
            dropout,
            csd=name != "transalpha_no_csd",
            denoising=denoising,
            tag=name != "transalpha_no_temporal",
            smart_pooling=name != "transalpha_no_pooling",
        )
    if name not in BASELINES:
        raise ValueError(f"Unknown model {name!r}")
    module = import_module(f".{name}", __package__)
    return getattr(module, f"get_{name}_model")(
        input_size=features, **(parameters or BASELINES[name])
    )
