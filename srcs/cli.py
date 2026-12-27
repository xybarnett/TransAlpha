"""Stage-oriented entry point for real, preprocessed market panels."""

import argparse
import json
from pathlib import Path

import torch

from .config import Run, settings
from .data import Panel, check_order, split_file
from .models import BASELINES, MODELS

TRAINING = ("train", "tune", "run", "ablations", "study")


def parser():
    root = argparse.ArgumentParser(prog="transalpha", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("models", help="list supported models")
    listing.add_argument("--main", action="store_true", help="only the 16 models in Table 3")
    for name, help_text in {
        "config": "print effective JSON settings",
        "download": "fetch or verify the released CSI 300 or CSI 500 files",
        "prices": "build execution.h5 from the provider label CSV",
        "verify": "audit scores, weights, trades and portfolio statistics",
        "check": "validate the three market splits",
        "tune": "compare optimizer settings on validation data only",
        "train": "fit and save the best checkpoint",
        "evaluate": "score the held-out split",
        "backtest": "simulate trades from saved scores",
        "optimize": "compare CVXPY and equal-weight 50/50 portfolios",
        "architecture": "illustrate one real TransAlpha forward pass",
        "plot": "compare saved predictions across models",
        "report": "combine evaluation and backtest metrics into a table",
        "ablations": "fit TransAlpha and remove CSD, TAG and Smart Pooling in turn",
        "run": "train and evaluate in sequence",
        "study": "fit, evaluate, optimize and summarize three to five independent seeds",
        "summary": "combine forecast and portfolio metrics from completed seeds",
    }.items():
        p = commands.add_parser(name, help=help_text, argument_default=argparse.SUPPRESS)
        p.add_argument("--config", type=Path, help="partial JSON override")
        p.add_argument("--market", "--profile", help="market segment, e.g. csi300")
        if name not in ("plot", "report", "summary"):
            p.add_argument("--data", help="root containing processed/")
        if name == "download":
            from .download import DATA_LICENSE_URL

            p.allow_abbrev = False
            p.epilog = f"Data Use Agreement v1.0 · {DATA_LICENSE_URL}"
            p.add_argument(
                "--accept-data-license",
                action="store_true",
                help="accept the research-only, no-redistribution terms for this download",
            )
            p.add_argument(
                "--split",
                choices=["train", "val", "test", "execution"],
                help="default: three splits and execution prices",
            )
            p.add_argument("--verify-only", action="store_true", help="check local hashes offline")
        if name == "summary":
            p.add_argument(
                "--verify-only",
                action="store_true",
                help="check existing main and ablation tables against per-seed records",
            )
        if name == "prices":
            p.add_argument("--source", type=Path, required=True)
        if name == "ablations":
            p.add_argument(
                "--portfolio", action="store_true", help="include equal-weight portfolios"
            )
        if name not in ("config", "download", "check", "prices"):
            p.add_argument("--out", help="root for all stage outputs")
            if name in ("study", "summary"):
                p.add_argument("--models", choices=MODELS, nargs="+")
                p.add_argument("--seeds", type=int, nargs="+")
                p.add_argument(
                    "--forecast-only",
                    action="store_true",
                    help="report forecast quality and prediction correlations without backtesting",
                )
            else:
                p.add_argument("--seed", type=int, help="experiment seed and output selector")
            if name not in ("plot", "report", "ablations", "study", "summary", "architecture"):
                p.add_argument("--model", choices=MODELS)
        if name in (*TRAINING, "evaluate"):
            p.add_argument("--device", help="auto, cpu, cuda or cuda:N")
            p.add_argument("--threads", type=int)
            p.add_argument(
                "--chunk-size", type=int, help="stock group size for feature-expanding baselines"
            )
        if name in TRAINING:
            p.add_argument("--epochs", type=int)
            p.add_argument("--patience", type=int, help="stop after this many non-improving epochs")
            p.add_argument(
                "--min-delta", type=float, help="validation Rank IC improvement to reset patience"
            )
            p.add_argument(
                "--purge-bars", type=int, help="remove trailing training and validation timestamps"
            )
            p.add_argument("--clip-norm", type=float)
            if name == "study":
                p.add_argument(
                    "--reuse-seeds",
                    type=int,
                    nargs="+",
                    metavar="N",
                    help="include these completed seeds from --out and run only the others",
                )
                p.add_argument(
                    "--from-checkpoints",
                    action="store_true",
                    help="use best.pt from --out and skip training",
                )
            elif name == "tune":
                p.add_argument("--rates", type=float, nargs="+")
                p.add_argument("--weight-decays", type=float, nargs="+")
            else:
                p.add_argument("--weight-decay", type=float)
                group = p.add_mutually_exclusive_group()
                group.add_argument("--lr", type=float)
                if name != "ablations":
                    group.add_argument("--use-tuned", action="store_true")
        if name == "evaluate":
            p.add_argument("--checkpoint", type=Path, help="override automatic best.pt lookup")
        if name in ("optimize", "study", "verify"):
            p.add_argument("--lookback", type=int, help="past bars for estimating risk")
            p.add_argument("--risk-aversion", type=float)
            p.add_argument(
                "--turnover-penalty", type=float, help="squared change from the previous target"
            )
            p.add_argument(
                "--l1-penalty",
                type=float,
                help="coefficient on half the L1 distance from marked holdings (0 disables)",
            )
            p.add_argument("--max-weight", type=float, help="absolute weight cap per stock")
            p.add_argument("--variance-floor", type=float)
        if name in ("backtest", "ablations", "optimize", "study", "verify"):
            p.add_argument(
                "--cost-mode",
                choices=("closed",),
                help="charge reductions and exits only",
            )
            p.add_argument("--cost-bps", type=float, help="fee in basis points per unit closed")
            p.add_argument("--risk-free", type=float)
            p.add_argument("--annual-days", type=int)
        if name == "report":
            p.add_argument("--strategy", choices=("equal", "optimized"), default="equal")
        if name in ("plot", "report"):
            p.add_argument("--models", choices=MODELS, nargs="+", required=True)
    return root


def resolve(args):
    overrides = (
        json.loads(args.config.read_text(encoding="utf8")) if hasattr(args, "config") else {}
    )
    cfg = settings(overrides)
    explicit = vars(args).keys() | overrides.get("experiment", {}).keys()
    for section in ("experiment", "training", "tuning", "backtest", "optimization", "study"):
        for key in cfg[section]:
            if hasattr(args, key):
                cfg[section][key] = getattr(args, key)
    exp = cfg["experiment"]
    if exp["model"] not in MODELS or exp["market"] not in cfg["markets"]:
        raise ValueError("Unknown model or market. Inspect transalpha config.")
    if exp["threads"] < 1 or not 0 <= exp["seed"] < 2**32:
        raise ValueError("Use positive threads and an unsigned 32-bit seed")
    opts = cfg["training"]
    if (
        min(opts["epochs"], opts["patience"], opts["chunk_size"]) < 1
        or opts["min_delta"] < 0
        or opts["clip_norm"] <= 0
    ):
        raise ValueError("Invalid epochs, patience, chunk size, minimum delta or gradient limit")
    if not 0 < cfg["loss"]["tail_fraction"] <= 0.5:
        raise ValueError("tail_fraction must be in (0, 0.5]")
    return cfg, explicit


def check(directory, dataset):
    previous = None
    for split in ("train", "val", "test"):
        with Panel(split_file(directory, split), dataset=dataset) as panel:
            if previous is not None:
                check_order(previous[0], panel, previous[1])
            previous = panel.times[-1], panel.x.shape[1]
            print(
                f"{split}: {panel.times[0]} to {panel.times[-1]}, {len(panel.x)} rows, "
                f"{panel.x.shape[1]} factors, {len(panel)} eligible timestamps before purging"
            )


def dispatch(args):
    command = args.command
    if command == "models":
        names = (*BASELINES, "transalpha") if args.main else MODELS
        print("\n".join(names))
        return
    cfg, explicit = resolve(args)
    exp = cfg["experiment"]
    torch.set_num_threads(exp["threads"])
    data = Path(exp["data"]).expanduser()
    run = Run(Path(exp["out"]).expanduser(), exp["market"], exp["model"], exp["seed"])
    directory = run.inputs(data)
    if command == "config":
        print(json.dumps(cfg, indent=2))
    elif command == "download":
        from .download import download

        download(
            directory,
            run.market,
            getattr(args, "split", None),
            verify_only=getattr(args, "verify_only", False),
            accept_data_license=getattr(args, "accept_data_license", False),
        )
    elif command == "prices":
        from .prices import prepare_prices

        prepare_prices(directory, args.source.expanduser(), cfg["dataset"])
    elif command == "verify":
        from .verify import verify

        print(json.dumps(verify(run, cfg, data), indent=2))
    elif command == "check":
        check(directory, cfg["dataset"])
    elif command == "tune":
        from .tune import tune

        tune(run, cfg, directory)
    elif command in ("train", "run"):
        from .train import train

        train(
            run,
            cfg,
            directory,
            lr=getattr(args, "lr", None),
            decay=getattr(args, "weight_decay", None),
            use_tuned=getattr(args, "use_tuned", False),
        )
        if command == "run":
            from .evaluate import evaluate

            evaluate(run, cfg, data)
    elif command == "evaluate":
        from .evaluate import evaluate

        evaluate(run, cfg, data, getattr(args, "checkpoint", None), explicit)
    elif command == "backtest":
        from .backtest import backtest

        backtest(run, cfg, data)
    elif command in ("study", "summary"):
        from .study import study, validate_study
        from .summary import summary

        if "threads" in explicit:
            cfg["study"]["cpu_threads"] = exp["threads"]
        validate_study(cfg["study"])
        forecast_only = getattr(args, "forecast_only", False)
        if command == "study":
            study(
                run,
                cfg,
                data,
                from_checkpoints=getattr(args, "from_checkpoints", False),
                forecast_only=forecast_only,
                reuse_seeds=getattr(args, "reuse_seeds", ()),
            )
        elif getattr(args, "verify_only", False):
            from .audit_tables import verify_tables
            from .summary import summary_paths

            opts = cfg["study"]
            tables, _ = summary_paths(run, opts["seeds"], forecast_only)
            print(
                verify_tables(run, opts["models"], opts["seeds"], tables, forecast_only).to_string(
                    index=False
                )
            )
        else:
            summary(run, cfg["study"]["models"], cfg["study"]["seeds"], forecast_only=forecast_only)
    elif command == "optimize":
        from .optimize import optimize

        optimize(run, cfg, data)
    elif command == "ablations":
        from .ablations import ablations

        ablations(
            run,
            cfg,
            data,
            portfolio=getattr(args, "portfolio", False),
            lr=getattr(args, "lr", None),
            decay=getattr(args, "weight_decay", None),
        )
    elif command == "report":
        from .report import report

        report(run, args.models, args.strategy)
    elif command == "architecture":
        from .architecture import architecture

        architecture(Run(run.root, run.market, "transalpha", run.seed), data)
    elif command == "plot":
        from .plot import plot

        plot(run, args.models)


def main(argv=None):
    root = parser()
    try:
        dispatch(root.parse_args(argv))
    except (FileExistsError, FileNotFoundError, ValueError, KeyError) as exc:
        root.error(str(exc))
