"""Paired selection runs. Each process owns one tokenizer and one cached history."""

import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatchcase
from functools import lru_cache
from itertools import islice

from . import projection as p
from .benchmark import budget, histories, render, templates, tokenizer
from .selector import Selector
from .variants import MAIN

BUDGETS = ("historical", "public", "clipped", "half", "double")
SUITES = ("main", "ablation", "extended", "factorial", "controls", "bm25")


def plan(task, suite, kind, methods):
    """Yield (budget rule, variants, include triggered controls) for one task."""
    mh = task.startswith("factconsolidation_mh_")
    fc = task.startswith("factconsolidation_")
    event = task.startswith("eventqa_")
    if methods:
        yield kind, methods, False
    elif suite == "main":
        yield kind, ["full"], False
    elif suite == "ablation":
        yield kind, list(MAIN), False
    elif suite == "controls":
        yield kind, ["full"], True
    elif suite == "bm25":
        yield kind, ["full", "initial", "bm25"], False
    elif suite == "extended":
        extra = ["no_normalization", "no_learning", "no_learning_locked", "unpruned"]
        if mh:
            extra.append("early_inclusion")
        if fc:
            extra.append("no_version_filter")
        yield "historical", [*MAIN, *extra], True
        yield "clipped", ["full"], False
        yield "public", ["full", "no_relation_completion", "no_event_continuation"], False
    elif suite == "factorial":
        if mh:
            yield (
                kind,
                [
                    "full",
                    "no_multi_groups",
                    "no_relation_completion",
                    "no_multi_no_relation",
                    "no_version_filter",
                    "no_version_no_multi",
                ],
                False,
            )
        elif event:
            yield (
                kind,
                ["full", "no_order_groups", "no_event_continuation", "no_order_no_event"],
                False,
            )
    else:
        raise ValueError(suite)


@lru_cache(1)
def indexed(history):
    return Selector(history)


def select_group(args):
    history, items, model, conditions = args
    tok = tokenizer(model)
    spec = templates()[items[0].task]
    selector = (
        indexed(history)
        if any(name != "bm25" for _, methods, _ in conditions for name in methods)
        else None
    )
    hist_n = None
    if any(k != "historical" for k, _, _ in conditions):
        limit = p.PUBLIC_LIMIT * (2 if any(k == "double" for k, _, _ in conditions) else 1)
        hist_n = p._history_tokens_capped(history, tok, limit)
    records = []
    for item in items:
        rendered = {}
        for kind, methods, controls in conditions:
            price = p.Price(history, spec["memorize"], tok)
            cap = budget(kind, item, price, hist_n)
            variants = [name for name in methods if name != "bm25"]
            outputs = (
                selector.choose_many(item.request, cap, price, variants, controls=controls)
                if variants
                else []
            )
            if "bm25" in methods:
                from .bm25 import retrieve

                outputs.append(retrieve(item.request, price, cap))
            for row in outputs:
                digest = row["evidence_sha"]
                if digest not in rendered:
                    _, rendered[digest] = render(tok, spec, item.question, price, row["spans"])
                info = rendered[digest]
                if info["paid"] != row["paid"] or info["evidence_sha"] != digest:
                    raise ValueError("Inconsistent evidence serialization")
                row.update(info)
                row.update(
                    key=item.key,
                    task=item.task,
                    split=item.split,
                    row=item.row,
                    pos=item.pos,
                    budget_rule=kind,
                    visible_end=len(history),
                )
                records.append(row)
    return records


def jobs(args):
    tasks = {t for t in templates() if not args.task or any(fnmatchcase(t, w) for w in args.task)}
    if not tasks:
        raise ValueError(f"Unknown task. Choose from {sorted(templates())}")
    remaining = args.limit
    for history, items in histories(args.data, tasks):
        conditions = list(plan(items[0].task, args.suite, args.budget, args.methods))
        if not conditions:
            continue
        if remaining is not None:
            items = items[:remaining]
        for start in range(0, len(items), 16):
            yield history, items[start : start + 16], args.model, conditions
        if remaining is not None:
            remaining -= len(items)
            if remaining == 0:
                return


def parallel(jobs, workers):
    if workers == 1:
        yield from map(select_group, jobs)
        return
    # Keep at most two chunks per worker in flight even for multi-megabyte books.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(select_group, j) for j in islice(jobs, 2 * workers))
        while pending:
            yield pending.popleft().result()
            job = next(jobs, None)
            if job is not None:
                pending.append(pool.submit(select_group, job))


def select(args):
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / "selection.jsonl"
    if any(
        (args.out / name).exists()
        for name in ("selection.jsonl", "predictions.jsonl", "scores.csv", "summary.csv")
    ):
        raise FileExistsError(f"Use a fresh output directory. Found previous results in {args.out}")
    temp = dest.with_suffix(".partial")
    seen = set()
    with temp.open("x", encoding="utf8", newline="\n") as file:
        for records in parallel(jobs(args), args.jobs):
            for row in records:
                key = row["key"], row["budget_rule"], row["method"]
                if key in seen:
                    raise ValueError(f"Duplicate selection {key}")
                seen.add(key)
                print(json.dumps(row, separators=(",", ":")), file=file)
            file.flush()
            print(f"{len(seen)} selections", flush=True)
        if not seen:
            raise ValueError("No questions matched this suite and task filter")
    temp.rename(dest)
    print(f"Saved {dest}")
