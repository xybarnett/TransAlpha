"""Fit one configuration and select by mean validation Rank IC, then IC."""

import json
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from .config import configure, reserve, write_json
from .data import Panel, check_order, split_file
from .metrics import correlations
from .models import VARIANTS, build


def loss(prediction, target, weights):
    """Hybrid TransAlpha objective computed within one timestamp."""
    k = max(1, int(len(target) * weights["tail_fraction"]))
    top = target.topk(k).indices
    bottom = target.topk(k, largest=False).indices
    delta = prediction[top, None] - prediction[bottom]
    rank_loss = (F.relu(weights["margin"] - delta) * (target[top, None] > target[bottom])).mean()

    def correlation(a, b):
        return F.cosine_similarity(a - a.mean(), b - b.mean(), dim=0)

    def ranks(a):
        return a.argsort().argsort().float()

    ic = correlation(prediction, target)
    rank_ic = correlation(ranks(prediction), ranks(target))
    return (
        weights["ranking"] * rank_loss
        + weights["huber"] * F.huber_loss(prediction, target)
        + weights["correlation"] * (1 - ic)
        + weights["interaction"] * (1 - ic * rank_ic)
        + weights["regularization"] * prediction.norm()
    )


def chunks(net, x, size):
    # Never split the cross section used by TransAlpha's denoising block.
    return x.split(size) if getattr(net, "feature_expansion", False) else (x,)


@torch.inference_mode()
def forecasts(net, panel, device, chunk_size):
    """Release each timestamp's device tensors before advancing to the next."""
    net.eval()
    for index in range(len(panel)):
        x, target = panel.batch(index, device)
        scores = torch.cat([net(part).flatten() for part in chunks(net, x, chunk_size)])
        values = scores.cpu().numpy()
        if len(values) != len(target) or not np.isfinite(values).all():
            raise ValueError(f"Invalid predictions at {panel.labels[index]}")
        yield values, target.cpu().numpy()


def validate(net, panel, device, chunk_size):
    """Use the same per-timestamp correlations and valid-bar convention as evaluation."""
    values = [
        correlations(pred, target) for pred, target in forecasts(net, panel, device, chunk_size)
    ]
    if not np.isfinite(values).any(axis=0).all():
        raise ValueError(
            "No valid validation correlations. Inspect predictions and target variation."
        )
    ic, rank_ic = np.nanmean(values, axis=0)
    return float(rank_ic), float(ic)


def train_epoch(net, panel, optimizer, device, model, options, weights):
    net.train()
    total = torch.zeros((), device=device)
    for index in np.random.permutation(len(panel)):
        x, y = panel.batch(index, device)
        optimizer.zero_grad(set_to_none=True)
        offset = 0
        for part in chunks(net, x, options["chunk_size"]):
            pred = net(part).flatten()
            target = y[offset : offset + len(part)]
            offset += len(part)
            if model in VARIANTS:
                objective = loss(pred, target, weights)
            else:
                objective = F.mse_loss(pred, target, reduction="sum") / len(y)
            objective.backward()
            total += objective.detach()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), options["clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
    return total.item() / len(panel)


@contextmanager
def training_data(directory, cfg):
    args = dict(purge=cfg["training"]["purge_bars"], dataset=cfg["dataset"], include_returns=False)
    with (
        Panel(split_file(directory, "train"), **args) as train,
        Panel(split_file(directory, "val"), **args) as val,
    ):
        check_order(train.times[-1], val, train.x.shape[1])
        yield train, val


def parameters(run, cfg, lr, decay):
    """Resolve only the settings used by the selected model."""
    if run.model in VARIANTS:
        params = cfg["markets"][run.market].copy()
        architecture = {k: params.pop(k) for k in ("width", "dropout")}
        if run.model != "transalpha_no_csd":
            architecture["denoising"] = cfg["denoising"]
    else:
        params = cfg["baseline_optimizer"].copy()
        architecture = {"parameters": cfg["baselines"][run.model]}
    if lr is not None:
        params["learning_rate"] = lr
    if decay is not None:
        params["weight_decay"] = decay
    if not np.isfinite(params["weight_decay"]) or params["weight_decay"] < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    if not 0 < params["learning_rate"] < 1:
        raise ValueError("Expected a learning rate in (0, 1)")
    return params, architecture


def fit(run, cfg, panels, lr=None, decay=None, *, save=True):
    """Tuning calls this with save=False. Only the final training run saves weights."""
    train, val = panels
    options = cfg["training"]
    device = configure(run.seed, cfg["experiment"]["device"])
    params, architecture = parameters(run, cfg, lr, decay)
    features = train.x.shape[1]
    net = build(run.model, features, **architecture).to(device)
    opt = torch.optim.Adam(
        net.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, params["scheduler_gamma"])
    config = {
        **run.identity,
        "features": features,
        "architecture": architecture,
        "optimizer": params,
        "dataset": cfg["dataset"],
        "training": options,
        "selection": ["validation_rank_ic", "validation_ic"],
        "validation_end": str(val.times[-1]),
        "device": str(device),
        "threads": torch.get_num_threads(),
    }
    if run.model in VARIANTS:
        config["loss"] = cfg["loss"]
    history = run.metrics / "history.jsonl"
    if save:
        reserve(run.checkpoint, history, run.metrics / "config.json")
        write_json(run.metrics / "config.json", config)
    print(
        f"{run.model} / {run.market} on {device} | {len(train)} train, {len(val)} validation timestamps",
        flush=True,
    )
    reference = float("-inf")
    best = (reference, reference)
    stale = 0
    for epoch in range(1, options["epochs"] + 1):
        value = train_epoch(net, train, opt, device, run.model, options, cfg["loss"])
        rank, ic = validate(net, val, device, options["chunk_size"])
        record = dict(
            epoch=epoch,
            train_loss=value,
            validation_ic=ic,
            validation_rank_ic=rank,
            lr=opt.param_groups[0]["lr"],
        )
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        if save:
            with history.open("a", encoding="utf8") as log:
                print(line, file=log)
        if (rank, ic) > best:
            best = (rank, ic)
            best_epoch = epoch
            if save:
                temp = run.checkpoint.with_suffix(".tmp")
                torch.save(
                    dict(
                        format="transalpha-v2", config=config, epoch=epoch, weights=net.state_dict()
                    ),
                    temp,
                )
                temp.replace(run.checkpoint)
        if rank > reference + options["min_delta"]:
            stale = 0
            reference = rank
        else:
            stale += 1
            if stale >= options["patience"]:
                print(f"Early stopping at epoch {epoch}, best epoch {best_epoch}")
                break
        scheduler.step()
    return dict(
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
        validation_rank_ic=best[0],
        validation_ic=best[1],
        best_epoch=best_epoch,
        epochs_run=epoch,
    )


def train(run, cfg, directory, *, lr=None, decay=None, use_tuned=False):
    if use_tuned:
        if decay is not None or lr is not None:
            raise ValueError("--use-tuned conflicts with explicit optimizer settings")
        search = json.loads(run.tuning.read_text())
        if any(search[k] != v for k, v in run.identity.items()):
            raise ValueError("Tuning record does not match the requested experiment")
        if "validation_rank_ic" not in search["trials"][0]:
            raise ValueError("Repeat tuning with validation Rank IC before using --use-tuned")
        lr = search["trials"][0]["lr"]
        decay = search["trials"][0]["weight_decay"]
    with training_data(directory, cfg) as panels:
        result = fit(run, cfg, panels, lr, decay)
    print(f"Selected epoch {result['best_epoch']} → {run.checkpoint}")
