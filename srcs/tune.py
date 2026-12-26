"""Validation-only optimizer search. Reuse both panels across all trials."""

import math
from itertools import product

from .config import reserve, write_json
from .train import fit, training_data


def tune(run, cfg, directory):
    destination = run.tuning
    grid = cfg["tuning"]
    rates = grid["rates"]
    decays = grid["weight_decays"]
    if not rates or not all(isinstance(v, (float, int)) and 0 < v < 1 for v in rates):
        raise ValueError("Supply learning rates in (0, 1)")
    if not all(isinstance(v, (float, int)) and math.isfinite(v) and v >= 0 for v in decays):
        raise ValueError("Weight decays must be finite and nonnegative")
    if len(set(rates)) != len(rates) or len(set(decays)) != len(decays):
        raise ValueError("Remove repeated search values")
    reserve(destination)
    trials = []
    with training_data(directory, cfg) as panels:
        for rate, decay in product(rates, decays or [None]):
            print(
                f"Trial {len(trials) + 1} | lr={rate}, weight decay={decay if decay is not None else 'profile'}"
            )
            trials.append(fit(run, cfg, panels, rate, decay, save=False))
    trials.sort(
        key=lambda trial: (trial["validation_rank_ic"], trial["validation_ic"]), reverse=True
    )
    write_json(destination, {**run.identity, "trials": trials, "training": cfg["training"]})
    best = trials[0]
    print(f"Best lr={best['lr']}, weight decay={best['weight_decay']} → {destination}")
