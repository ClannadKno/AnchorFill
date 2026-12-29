"""Compare complete historical-budget selections with the reference reader inputs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

# One digest per condition over all question IDs, caps, costs, spans and reader inputs.
EXPECTED = {
    "full": "367bd55146dc527ab245003a1cb3b05025c8625f96f3b580ac6917854497ce71",
    "no_multi_groups": "54177fe6d591147d8375df2dcfd533a2efccbec96136acf01cbe6456a27ebe6d",
    "no_order_groups": "77e55f71a1a97c96f5dc7b7e8e39b7fae38ac10dbea4dc759b262ba93069ee8c",
    "no_group_comparisons": "e5ed07d1fc946573d54e59d5fd245c190eb9f42b11d31f5106d817a18564faf8",
    "no_marginal_coverage": "8dbe3e08eed08ef3a24ceca455662b5f414000fcd0c5fe71d6091536789ab848",
    "no_relation_completion": "734c2381aeb1ae383741ea2801c8cb0917594159235ddf9b1a2f095cdc59999d",
    "no_event_continuation": "1425d9876033c2f095e8f32b4a626dd75c90a820994425e4a37a522234f923db",
}


def span_hash(spans):
    return hashlib.sha256(json.dumps(spans, separators=(",", ":")).encode()).hexdigest()


def check(path):
    groups = defaultdict(list)
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["budget_rule"] == "historical" and row["method"] in EXPECTED:
                groups[row["method"]].append(
                    (
                        row["key"],
                        row["budget"],
                        row["paid"],
                        span_hash(row["spans"]),
                        span_hash(row["delivered"]),
                        row["prompt_sha"],
                        row["ids_sha"],
                    )
                )
    if not groups:
        raise SystemExit("Expected full, unfiltered historical-budget results.")
    for name, rows in groups.items():
        packed = json.dumps(sorted(rows), separators=(",", ":")).encode()
        if hashlib.sha256(packed).hexdigest() != EXPECTED[name]:
            raise SystemExit(
                f"{name} differs from the 3,671-question reference. Found {len(rows)} rows."
            )
        print(f"{name} matches all {len(rows)} reference selections, inputs and costs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="Run directory containing selection.jsonl")
    check(cli.parse_args().run / "selection.jsonl")
