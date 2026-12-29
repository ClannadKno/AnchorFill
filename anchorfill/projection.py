"""Visible-history projection, evidence serialization and Qwen prompt accounting."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from datetime import datetime
from functools import lru_cache

SPEC_SHA = "59d019724347dfbda6005f4900dbe234621a9f9334140f3c300cbbf2bcfc45e9"
TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SPLITS = {
    "Accurate_Retrieval": "56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1",
    "Test_Time_Learning": "5338753be48f925d03318eed66117286e3489025fabe050a547bd086cd7d79c0",
    "Long_Range_Understanding": "5ab175461954db67770d4a4cb69e569b513ebb96aceb9ee79b57f67488bcd539",
    "Conflict_Resolution": "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45",
}
LONG, BOOK = "longmemeval_s*", "infbench_sum_eng_shots2"
WINDOW = 32768
PUBLIC_LIMIT = 8192
NUM = re.compile(r"^(?:\[(\d+)\]|(\d+)[.)])\s+")
EXAMPLE = re.compile(r"[^\n]+\nlabel: [0-9]+(?=\n\n|\Z)")
LABEL = re.compile(r"label: [0-9]+\Z")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _js(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def _check(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    _require(h.hexdigest() == digest, f"digest mismatch {path}")
    return path


def _encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def _merge(history, spans):
    items = []
    for a, b in spans:
        _require(type(a) is int and type(b) is int and 0 <= a < b <= len(history), "invalid span")
        items.append((a, b))
    return _union(items)


def _union(items):
    # The reader coalesces overlaps only. Adjacent fragments keep their tags.
    result = []
    for a, b in sorted(items):
        if result and a < result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], b)
        else:
            result.append((a, b))
    return result


@lru_cache(maxsize=5)
def _example_bounds(history):
    starts, ends = [], []
    i = 0
    while i < len(history):
        m = EXAMPLE.match(history, i)
        _require(m is not None, "incomplete demonstration in source")
        starts.append(i)
        ends.append(m.end())
        i = m.end() + 2
    _require(ends and ends[-1] == len(history), "incomplete final demonstration")
    return tuple(starts), tuple(ends)


def _examples(history):
    # This is a property of visible source text only. Never pass a task name
    # or look up a question in the reader index to decide how to bill it.
    if LABEL.match(history, history.rfind("\n") + 1) and EXAMPLE.match(history):
        return _example_bounds(history)
    return None


class Price:
    """One question and condition. The selector owns both mutable caches."""

    def __init__(self, history, wrapper, tok):
        self.s, self.wrap, self.tok = history, wrapper, tok
        self._blocks = _examples(history)
        self.bill, self.part = {}, {}
        self.empty = self.actual(())

    def delivered(self, spans):
        z = _merge(self.s, spans)
        if not self._blocks:
            return z
        starts, ends = self._blocks
        expanded = []
        for a, b in z:
            i, j = bisect_right(ends, a), bisect_left(starts, b) - 1
            _require(i <= j, "span contains only a demonstration separator")
            expanded.append((min(a, starts[i]), max(b, ends[j])))
        return _union(expanded)

    def fragment(self, a, b):
        text = self.s[a:b]
        if (a == 0 or self.s[a - 1] == "\n") and NUM.match(text) and "\n" not in text:
            return text
        return f"[source {a}:{b}]\n" + text

    def _serialize(self, delivered):
        return "\n".join(self.fragment(a, b) for a, b in delivered)

    def serialize(self, spans):
        return self._serialize(self.delivered(spans))

    def length(self, text):
        return len(_encode(self.tok, text))

    def _actual(self, key):
        if key not in self.bill:
            memory = self.wrap.format(context=self._serialize(key)).strip()
            self.bill[key] = self.length(memory)
        return self.bill[key]

    def actual(self, spans):
        return self._actual(tuple(self.delivered(spans)))

    def quote(self, spans):
        key = tuple(self.delivered(spans))
        if len(key) < 3 or key in self.bill:
            return self._actual(key)
        for p in key:
            if p not in self.part:
                self.part[p] = self.length(self.fragment(*p) + "\n")
        return self.empty + sum(self.part[p] for p in key)


def public_question(q, task):
    """Public request. The private question is formatted only by the renderer."""
    if task.startswith("eventqa_"):
        stem, sep, _ = q.partition("Below is a list of possible subsequent events:")
        facts = re.findall(r"(?m)^\d+\.[ \t]*(.+)$", stem)
        _require(sep and "Your task" not in stem and 0 < len(facts) <= 5, "event projection")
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


def _visible(data):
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
            part = date + "\n" + "\n".join(t["role"] + ": " + t["content"] for t in turns) + "\n\n"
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


def _dataset(directory):
    import pyarrow.parquet as pq

    columns = ["questions", "context", "metadata.source", "metadata.qa_pair_ids"]
    for split, digest in SPLITS.items():
        path = _check(directory / (split + "-00000-of-00001.parquet"), digest)
        batches = pq.ParquetFile(path).iter_batches(batch_size=1, columns=columns)
        for row, batch in enumerate(batches):
            data = batch.to_pylist()[0]
            _require(
                set(data) == {"questions", "context", "metadata"}
                and set(data["metadata"]) == {"source", "qa_pair_ids"},
                "unexpected dataset columns",
            )
            yield split, row, data


def _chat(system, memory, query):
    user = (memory + "\n" + query).strip()
    return (
        "<|im_start|>system\n" + system + "<|im_end|>\n"
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    )


def _reader_prompt(spec, question, evidence):
    memory = spec["memorize"].format(context=evidence).strip()
    query = spec["query"].format(question=question)
    return memory, _chat(spec["system"], memory, query)


# Each isolated ASCII word boundary below forces a separate pre-token in
# the pinned Qwen Split + ByteLevel tokenizer. No added token contains a space.
# This lower bound avoids encoding multi-MB histories once the min is settled.
_SPACE = re.compile(r"(?<=[A-Za-z]{2}) (?=[A-Za-z]{2})")


def _history_tokens_capped(history, tok, limit=PUBLIC_LIMIT):
    if len(_SPACE.findall(history, 0, 200000)) >= limit:
        return limit
    return min(limit, len(_encode(tok, history)))
