"""Command line entry point for local AnchorFill experiments."""

import argparse
import os
from pathlib import Path

from .benchmark import READER
from .experiments import BUDGETS, SUITES, select
from .variants import VARIANTS


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parser():
    cli = argparse.ArgumentParser(prog="python -m anchorfill", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, desc in [
        ("prepare", "Download or verify pinned data and tokenizer, optionally weights"),
        ("run", "Select, generate locally and score"),
        ("select", "Compute evidence only (CPU)"),
        ("infer", "Run the local vLLM reader on saved selections"),
        ("score", "Evaluate saved answers locally"),
    ]:
        sub = commands.add_parser(
            name, help=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        sub.add_argument(
            "--data",
            type=Path,
            default=Path("data"),
            help="Directory with the four Parquet shards and entity2id.json",
        )
        if name != "score":
            sub.add_argument(
                "--model",
                type=Path,
                default=Path("models/Qwen3-4B-Instruct-2507"),
                help="Local model directory",
            )
        if name == "prepare":
            sub.add_argument("--weights", action="store_true", help="Include the reader checkpoint")
            continue
        sub.add_argument("--out", type=Path, required=True, help="Run directory")
        if name in ("run", "select", "score"):
            sub.add_argument(
                "--jobs",
                type=positive,
                default=min(8, os.cpu_count() or 1),
                help="CPU worker processes",
            )
        if name in ("run", "select"):
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--suite", choices=SUITES, default="main", help="Experiment set")
            group.add_argument(
                "--methods",
                nargs="+",
                choices=(*VARIANTS, "bm25"),
                help="Specific methods in one run",
            )
            sub.add_argument(
                "--budget", choices=BUDGETS, help="Default historical. Extended uses fixed rules."
            )
            sub.add_argument(
                "--task",
                action="append",
                help="Task glob, repeatable. Quote wildcards in the shell.",
            )
            sub.add_argument(
                "--limit", type=positive, help="First N matching questions in dataset order"
            )
        if name == "run":
            sub.add_argument("--select-only", action="store_true", help="Stop before GPU inference")
        if name in ("run", "infer"):
            sub.add_argument(
                "--max-seqs",
                type=positive,
                default=READER["engine"]["max_num_seqs"],
                help="Concurrent sequences per GPU",
            )
            sub.add_argument(
                "--gpu-memory",
                type=float,
                default=READER["engine"]["gpu_memory_utilization"],
                help="vLLM GPU memory fraction",
            )
            sub.add_argument(
                "--batch-size", type=positive, default=256, help="Unique prompts per queue refill"
            )
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if args.command == "prepare":
        from .prepare import prepare

        prepare(args.data, args.model, args.weights)
        return
    if hasattr(args, "gpu_memory") and not 0 < args.gpu_memory <= 1:
        cli.error("--gpu-memory must be in (0, 1]")
    if args.command == "infer" or (args.command == "run" and not args.select_only):
        from .reader import check_reader

        check_reader(args.model)
    if args.command in ("run", "select"):
        if args.suite == "extended" and args.budget is not None:
            cli.error("The extended suite has fixed budget rules")
        if args.methods and len(set(args.methods)) != len(args.methods):
            cli.error("Specify each method once")
        args.budget = args.budget or "historical"
        select(args)
        if args.command == "select" or args.select_only:
            return
    if args.command in ("run", "infer"):
        from .reader import infer

        infer(args)
    if args.command in ("run", "score"):
        from .evaluate import evaluate

        evaluate(args)


if __name__ == "__main__":
    main()
