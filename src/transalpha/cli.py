"""Command line for corrected experiments."""

import argparse
import json
from pathlib import Path

import torch

from .data import Panel, data_root, split_file
from .engine import PROFILES, check_order, evaluate, fit
from .metrics import compare, save
from .models import MODELS


def parser():
    root = argparse.ArgumentParser(prog="transalpha", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list supported model names")
    check = commands.add_parser("check", help="check real HDF5 inputs and count eligible histories")
    check.add_argument("--data", type=Path, default=data_root(), help="data root")
    check.add_argument("--profile", choices=PROFILES, default="csi300")
    plot = commands.add_parser("compare", help="plot aligned predictions from two or more runs")
    plot.add_argument("paths", type=Path, nargs="+")
    plot.add_argument("--out", type=Path, required=True)
    for name, description in [
        ("train", "fit from train and validation splits"),
        ("tune", "compare learning rates on validation only"),
        ("evaluate", "evaluate a corrected checkpoint on the test split"),
        ("run", "train then evaluate the best validation checkpoint"),
    ]:
        p = commands.add_parser(name, help=description)
        p.add_argument("--out", type=Path, required=True, help="new output directory")
        p.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
        p.add_argument("--threads", type=int, default=2)
        p.add_argument(
            "--data",
            type=Path,
            default=data_root(),
            help="data root containing processed/ (default TRANSALPHA_DATA or ./data)",
        )
        if name == "evaluate":
            p.add_argument("--checkpoint", type=Path, required=True)
        else:
            p.add_argument("--model", choices=MODELS, default="transalpha")
            p.add_argument("--profile", choices=PROFILES, default="csi300")
            p.add_argument("--epochs", type=int, default=10)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument(
                "--purge-bars",
                type=int,
                default=32,
                help="drop final training and validation timestamps to separate forward labels",
            )
            p.add_argument("--patience", type=int, default=3)
            if name == "tune":
                p.add_argument("--rates", type=float, nargs="+", required=True)
            else:
                p.add_argument("--lr", type=float)
        if name in ("run", "evaluate"):
            p.add_argument(
                "--one-bar-returns",
                action="store_true",
                help="backtest only if raw returns are non-overlapping single-bar fractions",
            )
            p.add_argument("--cost-bps", type=float, default=0.0)
            p.add_argument("--risk-free", type=float, default=0.02)
            p.add_argument("--annual-days", type=int, default=242)
    return root


def run(args):
    command = args.command
    if command == "models":
        print("\n".join(MODELS))
        return
    if hasattr(args, "profile"):
        split_dir = args.data / "processed" / args.profile
    if command == "check":
        previous = None
        for split in ("train", "val", "test"):
            panel = Panel(split_file(split_dir, split))
            if previous is not None:
                check_order(previous[0], panel, previous[1])
            previous = (panel.times[-1], panel.x.shape[1])
            print(
                f"{split}: {panel.times[0]} to {panel.times[-1]}, {len(panel.x)} rows, {panel.x.shape[1]} factors, {len(panel)} eligible timestamps before purging"
            )
            del panel
        return
    if args.out.exists():
        raise ValueError(f"Output path already exists: {args.out}. Choose a new directory.")
    if command == "compare":
        return compare(args.paths, args.out)
    if args.threads < 1:
        raise ValueError("Use a positive thread count")
    if (
        command in ("run", "evaluate")
        and not args.one_bar_returns
        and (args.cost_bps or args.annual_days != 242 or args.risk_free != 0.02)
    ):
        raise ValueError("Portfolio options require --one-bar-returns")
    torch.set_num_threads(args.threads)
    if command == "evaluate":
        checkpoint = args.checkpoint
        destination = args.out
    else:
        settings = dict(
            data=split_dir,
            model=args.model,
            profile=args.profile,
            epochs=args.epochs,
            patience=args.patience,
            purge_bars=args.purge_bars,
            seed=args.seed,
            device=args.device,
        )
        if command == "tune":
            trials = []
            for i, rate in enumerate(args.rates, 1):
                trial = args.out / f"trial-{i}"
                mse = fit(**settings, out=trial, learning_rate=rate)
                trials.append(dict(lr=rate, validation_mse=mse, checkpoint=str(trial / "best.pt")))
            trials.sort(key=lambda trial: trial["validation_mse"])
            (args.out / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
            print("Best validation run", trials[0])
            return
        train_dir = args.out
        fit(**settings, out=train_dir, learning_rate=args.lr)
        if command == "train":
            return
        checkpoint = train_dir / "best.pt"
        destination = args.out / "evaluation"
    save(
        evaluate(args.data, checkpoint, args.device),
        destination,
        backtest=args.one_bar_returns,
        cost_bps=args.cost_bps,
        annual_days=args.annual_days,
        risk_free=args.risk_free,
    )


def main(argv=None):
    root = parser()
    try:
        run(root.parse_args(argv))
    except (FileExistsError, FileNotFoundError, ValueError, KeyError) as e:
        root.error(str(e))
