"""Run offline preparation or score previously authorized reader outputs."""

import argparse
import json
import sys
from pathlib import Path

from ..core import PRESETS
from .adapter import MODELS, PROTOCOLS, Adapter, verify_upstream


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m anchorfill.mab")
    commands = parser.add_subparsers(required=True, dest="action")
    for action in ("verify", "prepare", "score"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--upstream", required=True, type=Path)
        if action != "verify":
            cmd.add_argument("--data", required=True, type=Path)
            cmd.add_argument("--output", required=True, type=Path)
        if action == "prepare":
            cmd.add_argument("--reader", choices=MODELS, default="qwen35")
            cmd.add_argument("--protocol", choices=PROTOCOLS, default="public")
            cmd.add_argument("--preset", choices=PRESETS, default="full")
            cmd.add_argument("--qwen3", type=Path)
            cmd.add_argument("--qwen35", type=Path)
            cmd.add_argument("--configuration")
            cmd.add_argument("--limit", type=int)
            cmd.add_argument("--include-inputs", action="store_true")
        if action == "score":
            cmd.add_argument("--responses", type=Path, required=True)
            cmd.add_argument("--decisions", type=Path)
            cmd.add_argument("--entities", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            print("Verified MemoryAgentBench", verify_upstream(args.upstream))
            return 0
        if args.action == "prepare":
            adapter = Adapter(
                args.upstream,
                reader=args.reader,
                protocol=args.protocol,
                preset=args.preset,
                qwen3=args.qwen3,
                qwen35=args.qwen35,
            )
            records = adapter.prepare(
                args.data,
                configuration=args.configuration,
                limit=args.limit,
                include_inputs=args.include_inputs,
            )
            with args.output.open("x", encoding="utf-8") as stream:
                for item in records:
                    print(json.dumps(item, separators=(",", ":")), file=stream)
        else:
            from .scoring import evaluate

            report = evaluate(
                args.upstream, args.data, args.responses, args.decisions, args.entities
            )
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
        return 0
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("Check the local input paths and choose a new output file.")


if __name__ == "__main__":
    sys.exit(main())
