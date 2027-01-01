"""Only this offline scoring stage opens references. No judge is contacted."""

import ast
import io
import json
import math
import os
import re
import string
from collections import defaultdict
from pathlib import Path

from ..core import PRESETS
from ..tokenizers import checked
from .adapter import METRICS, MODELS, PROTOCOLS, resource, tasks
from .projection import BOOK, LONG, SPLITS, _check, _js, _sha

ENTITY = "63353aca481bc9558b502f91cb98f6fa26438796fdd7e0bc06b5a1532126e8b5"
REC = "recsys_redial_full"
ICL = frozenset(k for k in tasks() if k.startswith("icl_"))
FUNCTIONS = {
    "normalize_answer",
    "drqa_exact_match_score",
    "substring_exact_match_score",
    "drqa_metric_max_over_ground_truths",
    "parse_output",
    "_process_recsys_dataset",
    "clean_text_elements",
    "normalize_whitespace",
    "clean_parentheses",
    "extract_movie_name",
    "extract_recommendation_list",
    "find_nearest_movie",
}


def scoring_text(task, raw):
    """Accept a standalone label field only in the five classification configurations."""
    m = (
        re.fullmatch(r"label\s*:\s*(\d+)", raw.strip(), flags=re.I)
        if task in ICL
        else None
    )
    return m[1] if m else raw


def metrics(root, entities=None):
    """Load only the hash-checked upstream scalar functions, skipping its startup code."""
    source = resource(root, "eval_other_utils.py", METRICS)
    body = [
        f
        for f in ast.parse(source).body
        if isinstance(f, ast.FunctionDef) and f.name in FUNCTIONS
    ]
    if {f.name for f in body} != FUNCTIONS:
        raise ValueError("Incomplete metric definitions.")
    mapping = checked(entities, ENTITY) if entities else None

    def open_map(path):
        if mapping is None:
            raise ValueError("ReDial requires the verified entity map.")
        if Path(path).as_posix() != "processed_data/Recsys_Redial/entity2id.json":
            raise ValueError("Unexpected evaluator access.")
        return io.BytesIO(mapping)

    env = dict(
        re=re,
        string=string,
        json=json,
        os=os,
        open=open_map,
        print=lambda *a, **kw: None,
    )
    if mapping is not None:
        import numpy
        from editdistance import eval as distance

        env.update(np=numpy, edit_distance=distance)
    exec(
        compile(ast.Module(body=body, type_ignores=[]), "eval_other_utils.py", "exec"),
        env,
    )
    return env


def local_score(fn, task, text, answers):
    if text is None:
        return None
    if task in (LONG, BOOK):
        raise ValueError("This configuration needs external decisions.")
    if task == REC:
        if os.environ.get("PYTHONHASHSEED") != "42":
            raise ValueError("Start Python with PYTHONHASHSEED=42 for ReDial ties.")
        return float(
            fn["_process_recsys_dataset"]({"output": text}, answers)[0][
                "recsys_recall@5"
            ]
        )
    raw = scoring_text(task, text)
    parsed = fn["parse_output"](raw)
    predictions = (
        [parsed] if task in ICL or task.startswith("eventqa_") else [raw, parsed]
    )
    compare = fn[
        "drqa_exact_match_score"
        if task in ICL or task == "detective_qa"
        else "substring_exact_match_score"
    ]
    return float(
        max(
            fn["drqa_metric_max_over_ground_truths"](compare, p, answers)
            for p in predictions
            if p is not None
        )
    )


def valid(x):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1


def external_score(task, roles):
    expected = {"answer"} if task == LONG else {"precision", "recall", "fluency"}
    if task not in (LONG, BOOK) or roles.keys() - expected:
        raise ValueError("Invalid decision roles.")
    roles = dict(roles)
    for role in ("precision", "recall"):
        if role not in roles or roles[role] is None:
            continue
        counts = roles[role]
        if not isinstance(counts, dict) or set(counts) != {"value", "denominator"}:
            raise ValueError(
                "Expected a numerator and denominator for each summary rate."
            )
        n, d = counts["value"], counts["denominator"]
        if (
            type(n) not in (float, int)
            or type(d) not in (float, int)
            or not math.isfinite(n)
            or not math.isfinite(d)
            or not 0 <= n <= d
            or (role == "recall" and type(d) is not int)
        ):
            raise ValueError("Invalid summary count.")
        roles[role] = n / d if d > 0 else 0.0
    if any(v is not None and not valid(v) for v in roles.values()):
        raise ValueError("Invalid role score.")
    for name in ("answer", "fluency"):
        if roles.get(name) not in (None, 0, 1):
            raise ValueError("Expected a binary decision.")
    if any(roles.get(k) is None for k in expected):
        return None
    if task == LONG:
        return roles["answer"]
    f, p, r = roles["fluency"], roles["precision"], roles["recall"]
    return f * 2 * (r * p) / (r + p) if p + r > 0 else 0.0


def _mean(values):
    seq = list(values)
    return math.fsum(seq) / len(seq) if seq and None not in seq else None


def summarize(scores, specs=None):
    """Aggregate within configuration, then task, then ability, without rounding."""
    specs = tasks() if specs is None else specs
    if scores.keys() - specs.keys():
        raise ValueError("Unregistered configuration.")

    def cell(keys):
        design = sum(specs[k]["count"] for k in keys)
        if any(len(scores.get(k, ())) > specs[k]["count"] for k in keys):
            raise ValueError("Too many items.")
        data = [x for k in keys for x in scores.get(k, ()) if x is not None]
        if not all(map(valid, data)):
            raise ValueError("Scores must be finite and in [0, 1].")
        n = len(data)
        return dict(
            expected=design,
            valid=n,
            zeros=data.count(0),
            missing=design - n,
            complete=n == design,
            mean=_mean(data) if n == design else None,
            observed_mean=_mean(data),
        )

    configs = {k: cell([k]) for k in specs}
    by_task = defaultdict(list)
    by_ability = defaultdict(list)
    for k, info in specs.items():
        by_task[info["task"]].append(k)
        by_ability[info["ability"]].append(k)
    task = {
        t: dict(cell(keys), macro=_mean(configs[k]["mean"] for k in keys))
        for t, keys in by_task.items()
    }
    ability = {}
    for a, keys in by_ability.items():
        children = sorted({specs[k]["task"] for k in keys})
        ability[a] = dict(cell(keys), macro=_mean(task[t]["macro"] for t in children))
    all_rows = dict(cell(specs), macro=_mean(x["macro"] for x in ability.values()))
    return dict(overall=all_rows, ability=ability, task=task, configuration=configs)


def _records(path):
    rows = {}
    if path:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("key"), str)
                    or item["key"] in rows
                ):
                    raise ValueError("Invalid or duplicate item key.")
                rows[item["key"]] = item
    return rows


def evaluate(upstream, directory, responses, decisions=None, entities=None):
    import pyarrow.parquet as pq

    outputs = _records(responses)
    grades = _records(decisions)
    fn = metrics(upstream, entities)
    group = None
    data = defaultdict(list)
    for split, digest in SPLITS.items():
        path = _check(Path(directory) / (split + "-00000-of-00001.parquet"), digest)
        parts = pq.ParquetFile(path).iter_batches(
            batch_size=1,
            use_threads=False,
            columns=["questions", "answers", "metadata.source", "metadata.qa_pair_ids"],
        )
        for batch in parts:
            row = batch.to_pylist()[0]
            task = row["metadata"]["source"]
            for question, qid, ref in zip(
                row["questions"],
                row["metadata"]["qa_pair_ids"],
                row["answers"],
                strict=True,
            ):
                key = _sha(_js([task, qid, _sha(question)]))
                response = outputs.pop(key, None)
                value = None
                if response is not None:
                    tag = tuple(
                        response.get(k) for k in ("reader", "protocol", "preset")
                    )
                    if (
                        response.get("configuration") != task
                        or tag[0] not in MODELS
                        or tag[1] not in PROTOCOLS
                        or tag[2] not in PRESETS
                        or (tag[1] == "public-clipped" and tag[0] != "qwen3")
                        or group is not None
                        and tag != group
                    ):
                        raise ValueError("Mismatched configuration or mixed protocols.")
                    group = tag
                    text = response.get("text")
                    if text is not None:
                        if not isinstance(text, str):
                            raise ValueError("Expected text or null.")
                        if task in (BOOK, LONG):
                            item = grades.pop(key, None)
                            if item is not None:
                                if item.get("response_sha256") != _sha(
                                    text
                                ) or not isinstance(item.get("roles"), dict):
                                    raise ValueError(
                                        "Decision does not match the reader response."
                                    )
                                value = external_score(task, item["roles"])
                        else:
                            value = local_score(fn, task, text, ref)
                data[task].append(value)
    if outputs or grades:
        raise ValueError("Unmatched responses or decisions.")
    if {k: len(v) for k, v in data.items()} != {
        k: v["count"] for k, v in tasks().items()
    }:
        raise ValueError("Dataset coverage mismatch.")
    specs = tasks()
    scopes = {}
    for name, subset in {
        "local": {k: v for k, v in specs.items() if k not in (LONG, BOOK)},
        "paper": {k: v for k, v in specs.items() if v["paper"]},
    }.items():
        summary = summarize({k: data[k] for k in subset}, subset)["overall"]
        if name == "local":
            summary.pop("macro")
        scopes[name] = summary
    return dict(
        condition=group,
        score_version="mab-icl-label-v1",
        subsets=scopes,
        **summarize(data),
    )
