"""Exercise pinned upstream templates and scalar metrics on synthetic text only."""

import argparse
from pathlib import Path

from anchorfill.mab import verify_upstream
from anchorfill.mab.adapter import render, templates
from anchorfill.mab.scoring import local_score, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    root = parser.parse_args().upstream
    print("Verified revision", verify_upstream(root))
    specs = templates(root)
    for model in ("qwen3", "qwen35"):
        for spec in specs.values():
            _, prompt = render(spec, "Which parcel?", "The blue parcel.", model)
            if "blue parcel" not in prompt:
                raise ValueError("Evidence was lost.")
    fn = metrics(root)
    for task, text, refs, expected in [
        ("icl_nlu_8296shot_balance", "label: 9", ["9"], 1),
        ("icl_nlu_8296shot_balance", "label: 9. More", ["9"], 0),
        ("detective_qa", "Answer: North Pier", ["North Pier"], 1),
        ("eventqa_full", "The boat sailed.", ["boat"], 1),
        ("factconsolidation_mh_6k", "Lumen", ["Sable"], 0),
    ]:
        if local_score(fn, task, text, refs) != expected:
            raise ValueError(f"Metric mismatch for {task}.")
    print(
        "Checked both reader formats, 22 configurations and five local scoring cases."
    )


if __name__ == "__main__":
    main()
