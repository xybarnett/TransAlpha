"""Isolated 2024 replay from archived HDF5 predictions or original checkpoints."""

import argparse
import sys
from importlib import import_module
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from historical_metrics import measure
from transalpha.config import DEFAULTS, configure, data_root
from transalpha.data import features, split_file
from transalpha.models import BASELINES, PAPER_VARIANTS, build
from transalpha.models.itransformer import FeatureMixing
from transalpha_no_csd import TransAlpha_No_CSD
from transalpha_no_temporal import AdaptiveCSD, TransAlpha_No_TAG

PROFILES = DEFAULTS["markets"]
VARIANTS = PAPER_VARIANTS
MODELS = (*VARIANTS, *BASELINES)
scalar = import_module(
    "numpy._core.multiarray" if hasattr(np, "_core") else "numpy.core.multiarray"
).scalar


def historical_model(name, subset, size, path):
    # Older checkpoints include scalar validation metadata, never arbitrary Python objects.
    with torch.serialization.safe_globals(
        [scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
    ):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("subset", subset) != subset or state.get("model_name", name) != name:
        raise ValueError(f"Wrong model or subset in {path}")
    if name in VARIANTS:
        config = state["model_config"]
        if name == "transalpha":
            net = build(name, size, width=config["d_model"], dropout=config["dropout"])
            net.csd = AdaptiveCSD(size)
        else:
            cls = TransAlpha_No_CSD if name == "transalpha_no_csd" else TransAlpha_No_TAG
            net = cls(input_size=size, **config)
        state = {k: state[k] for k in net.state_dict()}
    else:
        net = build(name, size)
        if name == "itransformer":
            for layer in net.modules():
                if isinstance(layer, FeatureMixing):
                    layer.split_heads = lambda qkv: qkv.unbind(2)
        if name == "modern_tcn":
            net.project = lambda x: net.input_proj(x.reshape(-1, 1)).reshape(
                x.size(0), net.hidden_size, x.size(2), x.size(1)
            )
    net.load_state_dict(state)
    return net.eval()


@torch.inference_mode()
def infer(test, weights, dest, name, subset, device):
    with h5py.File(test) as h:
        x = features(test, h["x"])
        y = h["y"][:].reshape(-1).astype(np.float32)
        raw = h["original_returns"][:].reshape(-1)
        dates = h["date_15min"][:]
        tickers = h["ticker"][:]
        idx = np.flatnonzero((h["pos_cum"][:] > 16) & np.isfinite(y) & np.isfinite(raw))
    if not len(idx) or idx.min() < 15:
        raise ValueError("Expected original position counters and row ordering")
    net = historical_model(name, subset, x.shape[1], weights).to(device)
    pred = []
    # Historical windows cross tickers and the fixed batch can include later timestamps.
    for start in range(0, len(idx), 512):
        rows = idx[start : start + 512]
        batch = torch.as_tensor(
            x[rows[:, None] - np.arange(15, -1, -1)], device=device, dtype=torch.float32
        )
        if name == "deepar":
            # Replicate the original label leakage exclusively in this diagnostic.
            prev = batch.new_zeros((len(rows), 16, 1))
            prev[:, 1, 0] = torch.as_tensor(y[rows], device=device)
            values = net(batch, prev)
        else:
            values = net(batch)
        pred.append(values.flatten().cpu().numpy())
    with h5py.File(dest, "x") as h:
        h["y_pred_normalized"] = np.concatenate(pred)
        h["y_true_normalized"] = y[idx]
        h["original_returns"] = raw[idx]
        h["dates_15min"] = dates[idx]
        h["tickers"] = tickers[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=data_root(),
        help="data root containing legacy/ and processed/",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subset", choices=[*PROFILES, "all"], default="csi300")
    p.add_argument("--model", choices=[*MODELS, "all"], default="transalpha")
    p.add_argument("--device", default="auto")
    p.add_argument("--source", choices=["predictions", "checkpoints"], required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--archived-name-adjustments",
        action="store_true",
        help="audit only: restore the name-based multipliers in the original paper scripts",
    )
    modes.add_argument(
        "--without-name-adjustments",
        dest="archived_name_adjustments",
        action="store_false",
        help="use the original statistics with all name scaling disabled (default)",
    )
    p.set_defaults(archived_name_adjustments=False)
    args = p.parse_args()
    print(
        "Historical replay only. Mixed timestamps and DeepAR target leakage remain. "
        + (
            "Name adjustments disabled."
            if not args.archived_name_adjustments
            else "Name adjustments enabled."
        ),
        file=sys.stderr,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    device = configure(42, args.device)
    records = []
    for s in PROFILES if args.subset == "all" else [args.subset]:
        for m in MODELS if args.model == "all" else [args.model]:
            print(s, m, flush=True)
            fname = f"{m}_{s}_20240102_20241231_predictions.h5"
            path = args.root / "legacy" / "predict" / s / fname
            if args.source == "checkpoints":
                path = args.out / fname
                key = f"{m}_{s}" if m in VARIANTS else m
                infer(
                    split_file(args.root / "processed" / s, "test"),
                    args.root / "legacy" / "model" / s / f"{key}_best.pt",
                    path,
                    m,
                    s,
                    device,
                )
            metrics = measure(path, s, m, name_adjustments=args.archived_name_adjustments)
            records.append(dict(subset=s, model=m, source=args.source, **metrics))
            filename = "unscaled.csv" if not args.archived_name_adjustments else "historical.csv"
            pd.DataFrame(records).to_csv(args.out / filename, index=False)


if __name__ == "__main__":
    main()
