"""Training and evaluation. One optimizer step uses one decision time."""

import json
import random
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from .data import HISTORY, Panel, split_file
from .models import VARIANTS, build

PROFILES = json.loads(files(__package__).joinpath("profiles.json").read_text())


def configure(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def loss(prediction, target):
    """Cross-sectional ranking, robust regression and correlation terms."""
    k = max(1, len(target) // 5)
    top = target.topk(k).indices
    bottom = target.topk(k, largest=False).indices
    delta = prediction[top, None] - prediction[bottom]
    rank_loss = (F.relu(0.1 - delta) * (target[top, None] > target[bottom])).mean()

    def correlation(a, b):
        return F.cosine_similarity(a - a.mean(), b - b.mean(), dim=0)

    ic = correlation(prediction, target)

    # Hard ranks weight the IC gradient. The pairwise loss supplies the ranking gradient.
    def ranks(a):
        return a.argsort().argsort().float()

    rank_ic = correlation(ranks(prediction), ranks(target))
    return (
        0.4 * rank_loss
        + 0.05 * F.huber_loss(prediction, target)
        + 0.4 * (1 - ic)
        + 0.1 * (1 - ic * rank_ic)
        + 0.05 * 1e-5 * prediction.norm()
    )


def correlations(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else np.nan


def chunks(net, x):
    # Some baselines expand every individual feature into a hidden vector.
    # TransAlpha always sees the entire cross section for denoising.
    if getattr(net, "feature_expansion", False):
        return x.split(32)
    return (x,)


@torch.inference_mode()
def predict(model, panel, device):
    model.eval()
    values = []
    for index in range(len(panel)):
        x, _ = panel.batch(index, device)
        values.extend(model(part).flatten() for part in chunks(model, x))
    result = torch.cat(values).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Model produced nonfinite predictions")
    return panel.frame(result)


def check_order(first, second, features):
    if second.times[0] <= first or second.x.shape[1] != features:
        raise ValueError("Expected chronological, disjoint splits with the same feature count")


def fit(
    data,
    out,
    model="transalpha",
    profile="csi300",
    epochs=10,
    seed=42,
    device="auto",
    learning_rate=None,
    patience=3,
    purge_bars=32,
):
    if epochs < 1 or patience < 1 or (learning_rate is not None and not 0 < learning_rate < 1):
        raise ValueError("Use positive epochs, patience and a learning rate between 0 and 1")
    device = configure(seed, device)
    data, out = Path(data), Path(out)
    train = Panel(split_file(data, "train"), purge_bars)
    val = Panel(split_file(data, "val"), purge_bars)
    features = train.x.shape[1]
    check_order(train.times[-1], val, features)
    params = (
        PROFILES[profile].copy()
        if model in VARIANTS
        else dict(learning_rate=0.001, weight_decay=0.0, scheduler_gamma=0.95)
    )
    if learning_rate is not None:
        params["learning_rate"] = learning_rate
    arch = {k: params[k] for k in ("width", "dropout") if k in params}
    net = build(model, features, **arch).to(device)
    opt = torch.optim.Adam(
        net.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.ExponentialLR(opt, params["scheduler_gamma"])
    config = dict(
        model=model,
        features=features,
        profile=profile,
        seed=seed,
        history=HISTORY,
        purge_bars=purge_bars,
        epochs=epochs,
        patience=patience,
        params=params,
        validation_end=str(val.times[-1]),
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"{model} on {device} | {len(train)} training and {len(val)} validation timestamps",
        flush=True,
    )
    best = float("inf")
    for epoch in range(1, epochs + 1):
        net.train()
        total = torch.zeros((), device=device)
        for i in np.random.permutation(len(train)):
            x, y = train.batch(i, device)
            opt.zero_grad(set_to_none=True)
            offset = 0
            for part in chunks(net, x):
                pred = net(part).flatten()
                target = y[offset : offset + len(part)]
                offset += len(part)
                value = (
                    loss(pred, target)
                    if model in VARIANTS
                    else F.mse_loss(pred, target, reduction="sum") / len(y)
                )
                value.backward()
                total += value.detach()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        frame = predict(net, val, device)
        mse = float(np.mean((frame.target - frame.prediction) ** 2))
        score = (
            frame.groupby("time")[["target", "prediction"]]
            .apply(lambda g: correlations(rankdata(g.target), rankdata(g.prediction)))
            .mean()
        )
        record = dict(
            epoch=epoch,
            train_loss=total.item() / len(train),
            validation_mse=mse,
            validation_rank_ic=float(score) if np.isfinite(score) else None,
            lr=opt.param_groups[0]["lr"],
        )
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(line, file=f)
        if mse < best:
            best = mse
            best_epoch = epoch
            torch.save(
                dict(format="transalpha-v1", config=config, epoch=epoch, weights=net.state_dict()),
                out / "best.tmp",
            )
            (out / "best.tmp").replace(out / "best.pt")
        elif epoch - best_epoch >= patience:
            break
        schedule.step()
    return best


def evaluate(root, checkpoint, device="auto"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") != "transalpha-v1":
        raise ValueError(
            "Expected a corrected checkpoint. Use legacy/replay.sh for archived weights."
        )
    cfg = saved["config"]
    device = configure(cfg["seed"], device)
    if cfg["profile"] not in PROFILES:
        raise ValueError("Unknown checkpoint profile")
    test = Panel(split_file(Path(root) / "processed" / cfg["profile"], "test"))
    check_order(cfg["validation_end"], test, cfg["features"])
    net = build(
        cfg["model"],
        cfg["features"],
        **{k: v for k, v in cfg["params"].items() if k in ("width", "dropout")},
    )
    net.load_state_dict(saved["weights"])
    return predict(net.to(device), test, device)
