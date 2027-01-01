"""Local evidence retrieval from a JSON object or standard input."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .core import PRESETS, retrieve
from .demo import demo


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="anchorfill",
        description="Select evidence from an already visible history.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("demo", help="Run two synthetic examples with a whitespace meter.")
    get = sub.add_parser(
        "retrieve", help="Read UTF-8 JSON with history, query and an optional budget."
    )
    get.add_argument("input", help="Local JSON file, or - for standard input.")
    get.add_argument("--preset", choices=PRESETS, default="full")
    get.add_argument("--meter", choices=("words", "qwen3", "qwen35"), default="words")
    get.add_argument(
        "--tokenizer", type=Path, help="Directory of pinned local tokenizer files."
    )
    get.add_argument("--trace", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "demo":
        demo()
        return 0
    try:
        raw = (
            sys.stdin.read()
            if args.input == "-"
            else Path(args.input).read_text(encoding="utf-8")
        )
        obj = json.loads(raw)
        if (
            not isinstance(obj, dict)
            or not {"history", "query"} <= obj.keys()
            or obj.keys() - {"history", "query", "budget"}
        ):
            parser.error(
                "Expected a JSON object with history, query and optionally budget."
            )
        tok = None
        if args.meter != "words":
            if not args.tokenizer:
                parser.error("Supply --tokenizer for the requested meter.")
            from .tokenizers import load_tokenizer

            tok = load_tokenizer(args.tokenizer, args.meter)
        elif args.tokenizer:
            parser.error("Select a Qwen meter when supplying tokenizer files.")
        result = retrieve(**obj, preset=args.preset, tokenizer=tok, trace=args.trace)
        print(json.dumps(dict(meter=args.meter, **asdict(result)), ensure_ascii=False))
        return 0
    except OSError:
        parser.error("Cannot read the local input or tokenizer files.")
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
