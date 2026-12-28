"""Command line interface with two subcommands: ``generate`` and ``train``.

Examples:
    Create a dataset for any PGLib-OPF case (downloads the case file)::

        pigrid generate --pglib case118_ieee

    Train on the 39-bus case shipped with the repository::

        pigrid train --case 39

    Train on a case you generated::

        pigrid train --case case118_ieee

    A quick smoke run::

        pigrid train --case 14 --epochs 20 --n-data 200 --n-collocation 300 --n-test 100
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from pigrid.config import DataConfig, RunConfig, TrainConfig
from pigrid.system import case_name

DEFAULT_DATA_DIR = Path("data")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser, with defaults taken from the config classes."""
    parser = argparse.ArgumentParser(
        prog="pigrid",
        description="Physics-informed neural networks for AC optimal power flow.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    _add_generate_arguments(
        commands.add_parser(
            "generate",
            help="create a training dataset from a PGLib / MATPOWER case",
            description="Solve the AC-OPF for sampled load scenarios of a MATPOWER "
            "case and write a case directory that `pigrid train` can use.",
        )
    )
    _add_train_arguments(
        commands.add_parser(
            "train",
            help="train a physics-informed network on a case",
            description="Train a physics-informed network and write the artifacts.",
        )
    )
    return parser


def _add_generate_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of ``pigrid generate``."""
    from pigrid.generate import GenerateConfig
    from pigrid.matpower import PGLIB_REF

    defaults = GenerateConfig()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pglib", metavar="NAME", help="PGLib case, e.g. case118_ieee")
    source.add_argument(
        "--matpower", type=Path, metavar="FILE", help="MATPOWER .m file"
    )
    parser.add_argument(
        "--pglib-ref",
        default=PGLIB_REF,
        help="pglib-opf tag or branch (default: %(default)s)",
    )
    parser.add_argument("--name", help="case folder name (default: the case's name)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-samples", type=int, default=defaults.n_samples)
    parser.add_argument(
        "--load-range",
        type=float,
        nargs=2,
        default=(defaults.load_low, defaults.load_high),
        metavar=("LOW", "HIGH"),
        help="load scaling range (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--workers", type=int, help="processes for the OPF solves")
    parser.add_argument(
        "--reference-bus", type=int, help="bus id with fixed angle (default: slack bus)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing case"
    )


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of ``pigrid train``."""
    defaults = RunConfig()
    parser.add_argument(
        "--case", default="39", help="bus count (14, 39) or case folder name"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output-dir", type=Path, help="artifact directory (default: runs/<case>)"
    )
    parser.add_argument("--epochs", type=int, default=defaults.train.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.train.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.train.learning_rate)
    parser.add_argument("--seed", type=int, default=defaults.train.seed)
    parser.add_argument("--n-data", type=int, default=defaults.data.n_data_points)
    parser.add_argument(
        "--n-collocation", type=int, default=defaults.data.n_collocation
    )
    parser.add_argument("--n-test", type=int, default=defaults.data.n_test)
    parser.add_argument(
        "--workers", type=int, help="processes for the KKT solves (default: auto)"
    )
    parser.add_argument("--threads", type=int, default=1, help="torch intra-op threads")
    parser.add_argument(
        "--device",
        default=defaults.train.device,
        help="cpu, cuda, cuda:<i> or auto (default: %(default)s)",
    )
    parser.add_argument("--log-every", type=int, default=defaults.train.log_every)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a subcommand.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (``0`` on success). Missing data, a missing optional
        dependency or an invalid configuration prints a one-line error and exits
        with status 2.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    run = _run_generate if args.command == "generate" else _run_train
    try:
        run(args)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog} {args.command}: error: {error}\n")
    return 0


def _run_train(args: argparse.Namespace) -> None:
    """Execute ``pigrid train``."""
    import torch

    from pigrid.pipeline import train

    torch.set_num_threads(args.threads)
    config = replace(
        RunConfig(),
        data=DataConfig(args.n_data, args.n_collocation, args.n_test),
        train=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            log_every=args.log_every,
            device=args.device,
        ),
        kkt_workers=args.workers,
    )
    output_dir = args.output_dir or Path("runs") / case_name(args.case)
    train(args.case, data_dir=args.data_dir, output_dir=output_dir, config=config)


def _run_generate(args: argparse.Namespace) -> None:
    """Execute ``pigrid generate``."""
    from pigrid.generate import GenerateConfig, generate_case
    from pigrid.matpower import fetch_pglib, load_matpower
    from pigrid.opf import require_casadi

    require_casadi()  # fail before downloading or parsing anything
    path = args.matpower or fetch_pglib(args.pglib, args.pglib_ref)
    case_file = load_matpower(path)
    config = GenerateConfig(
        n_samples=args.n_samples,
        load_low=args.load_range[0],
        load_high=args.load_range[1],
        seed=args.seed,
        workers=args.workers,
    )
    case_dir = generate_case(
        case_file,
        args.data_dir,
        name=args.name,
        config=config,
        reference_bus=args.reference_bus,
        overwrite=args.overwrite,
    )
    logging.getLogger(__name__).info(
        "train with: pigrid train --case %s --data-dir %s", case_dir.name, args.data_dir
    )
