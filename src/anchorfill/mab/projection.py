"""Reconstruct public inputs without accessing answers or reference paths."""

import ast
import json
import re
from bisect import bisect_left
from datetime import datetime
from hashlib import sha256

SPLITS = {
    "Accurate_Retrieval": "56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1",
    "Test_Time_Learning": "5338753be48f925d03318eed66117286e3489025fabe050a547bd086cd7d79c0",
    "Long_Range_Understanding": "5ab175461954db67770d4a4cb69e569b513ebb96aceb9ee79b57f67488bcd539",
    "Conflict_Resolution": "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45",
}
STAMP = "2026-12-21 19:23:57"
LONG, BOOK = "longmemeval_s*", "infbench_sum_eng_shots2"


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _js(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def _sha(x):
    return sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def _check(path, digest):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    _require(h.hexdigest() == digest, f"Digest mismatch for {path.name}.")
    return path


def public_question(q, task):
    """Return the public projection. The private question is formatted only by the renderer."""
    if task.startswith("eventqa_"):
        stem, sep, _ = q.partition("Below is a list of possible subsequent events:")
        facts = re.findall(r"(?m)^\d+\.[ \t]*(.+)$", stem)
        _require(
            sep and "Your task" not in stem and 0 < len(facts) <= 5, "event projection"
        )
        return "\n".join(facts)
    if task == "detective_qa":
        stem = q.rsplit("Now Answer the Question:", 1)[-1]
        parts = re.split(r"\n[ \t]*A\.[ \t]*", stem, maxsplit=1)
        _require(len(parts) == 2, "detective projection")
        return parts[0].strip()
    if task == BOOK:
        public = q.partition("For example:")[0].strip() + "\n" + q.rsplit("\n", 1)[-1]
        _require("story text" not in public, "summary projection")
        return public
    if task == LONG:
        return q.rsplit("Now Answer the Question:", 1)[-1].strip()
    return q.strip()


def _stamp(text):
    m = re.search(r"(\d{4})/(\d+)/(\d+)\s*(?:\([^)]+\))?\s*(\d+):(\d{2})", text)
    _require(m is not None, "missing session time")
    return datetime(*map(int, m.groups()))


def visible(data):
    task = data["metadata"]["source"]
    text = data["context"]
    times, ends = [], [0]
    if task == LONG:
        sessions = ast.literal_eval(text)
        _require(sessions and len(sessions) % 2 == 0, "invalid session pairs")
        parts = []
        for date, turns in zip(sessions[::2], sessions[1::2], strict=True):
            now = _stamp(date)
            _require(not times or times[-1] < now, "sessions out of order")
            part = (
                date
                + "\n"
                + "\n".join(t["role"] + ": " + t["content"] for t in turns)
                + "\n\n"
            )
            parts.append(part)
            times.append(now)
            ends.append(ends[-1] + len(part))
        text = "".join(parts)
    cache = {}
    for pos, q in enumerate(data["questions"]):
        end = ends[bisect_left(times, _stamp(q))] if times else len(text)
        query = public_question(q, task)
        _require(end and query.strip(), "empty visible input")
        if end not in cache:
            history = text[:end]
            cache[end] = history, _sha(history)
        yield pos, q, query, *cache[end]


def dataset(directory):
    import pyarrow.parquet as pq

    columns = ["questions", "context", "metadata.source", "metadata.qa_pair_ids"]
    for split, digest in SPLITS.items():
        path = _check(directory / (split + "-00000-of-00001.parquet"), digest)
        batches = pq.ParquetFile(path).iter_batches(
            batch_size=1, columns=columns, use_threads=False
        )
        for row, batch in enumerate(batches):
            data = batch.to_pylist()[0]
            _require(
                set(data) == {"questions", "context", "metadata"}
                and set(data["metadata"]) == {"source", "qa_pair_ids"},
                "unexpected dataset columns",
            )
            yield split, row, data
