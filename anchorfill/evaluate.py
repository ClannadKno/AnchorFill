"""Local scoring only. Missing judgments never contribute zeros."""

import csv
import json
import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import fmean

from . import native
from . import projection as p
from .benchmark import ENTITY_SHA, item_key


def answers(data):
    import pyarrow.parquet as pq

    result = {}
    cols = ["questions", "answers", "metadata.source", "metadata.qa_pair_ids"]
    for split, digest in p.SPLITS.items():
        path = p._check(data / (split + "-00000-of-00001.parquet"), digest)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=cols):
            row = batch.to_pylist()[0]
            task = row["metadata"]["source"]
            for question, qid, answer in zip(
                row["questions"], row["metadata"]["qa_pair_ids"], row["answers"], strict=True
            ):
                key = item_key(task, qid, question)
                if key in result:
                    raise ValueError("Duplicate benchmark key")
                result[key] = (task, answer)
    return result


@lru_cache(1)
def entities(path):
    return json.loads(p._check(path, ENTITY_SHA).read_bytes())


def rec_score(job):
    key, text, reference, path = job
    return (key, text), native.score_pair(native.REC, text, reference, entities(path))


def metrics(data, rows, workers):
    gold = answers(data)
    scores = {}
    rec = {}
    for r in rows:
        key, text = r["key"], r["text"]
        task, answer = gold[key]
        if r["task"] != task:
            raise ValueError("Incorrect task for key")
        if (key, text) in scores:
            continue
        if task in (native.LONG, native.BOOK):
            scores[key, text] = None, None
        elif task == native.REC:
            rec[key, text] = (key, text, answer, data / "entity2id.json")
        else:
            scores[key, text] = native.score_pair(task, text, answer)
    if rec:
        # Spawn a fresh CPU interpreter for stable tie-breaking, even after GPU inference.
        os.environ["PYTHONHASHSEED"] = "42"
        with ProcessPoolExecutor(
            max_workers=min(len(rec), workers), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            scores.update(pool.map(rec_score, rec.values()))
    for r in rows:
        a, b = scores[r["key"], r["text"]]
        yield {
            "key": r["key"],
            "task": r["task"],
            "budget_rule": r["budget_rule"],
            "method": r["method"],
            "paid": r["paid"],
            "native": a,
            "icl_label_v1": b,
            "status": "external_judge_required" if a is None else "local",
        }


def summarize(rows):
    """Task and question-weighted means, with paired deltas on common local keys."""
    groups = defaultdict(list)
    reference = {}
    for r in rows:
        kind, method = r["budget_rule"], r["method"]
        if method == "full" and r["native"] is not None:
            reference[kind, r["key"]] = r["icl_label_v1"]
        for task in (r["task"], "ALL"):
            groups[kind, method, task].append(r)
    for (kind, method, task), items in sorted(groups.items()):
        valid = [r for r in items if r["native"] is not None]
        deltas = [
            r["icl_label_v1"] - reference[kind, r["key"]]
            for r in valid
            if (kind, r["key"]) in reference
        ]
        yield {
            "budget_rule": kind,
            "method": method,
            "task": task,
            "total": len(items),
            "scored": len(valid),
            "native": fmean(r["native"] for r in valid) if valid else None,
            "icl_label_v1": fmean(r["icl_label_v1"] for r in valid) if valid else None,
            "mean_tokens": fmean(r["paid"] for r in items),
            "paired": len(deltas),
            "delta_vs_full": fmean(deltas) if deltas else None,
        }


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    root = args.out
    for name in ("scores.csv", "summary.csv"):
        if (root / name).exists():
            raise FileExistsError(root / name)

    def identity(r):
        return r["key"], r["budget_rule"], r["method"]

    with (root / "selection.jsonl").open(encoding="utf8") as file:
        expected = {identity(r): (r["ids_sha"], r["paid"]) for r in map(json.loads, file)}
    with (root / "predictions.jsonl").open(encoding="utf8") as file:
        rows = list(map(json.loads, file))
    for row in rows:
        if expected.pop(identity(row), None) != (row["ids_sha"], row["paid"]):
            raise ValueError("Duplicate or mismatched prediction")
    if expected or not rows:
        raise ValueError("Incomplete predictions")
    scored = list(metrics(args.data, rows, args.jobs))
    write_csv(root / "scores.csv", scored)
    write_csv(root / "summary.csv", list(summarize(scored)))
    print(f"Saved {root / 'summary.csv'}")
