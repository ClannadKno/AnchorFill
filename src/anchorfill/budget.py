"""Wrapped memory billing, demonstration expansion and public-query capacity."""

import re
from bisect import bisect_left, bisect_right
from functools import lru_cache

PUBLIC_LIMIT = 8192
NUM = re.compile(r"^(?:\[(\d+)\]|(\d+)[.)])\s+")
EXAMPLE = re.compile(r"[^\n]+\nlabel: [0-9]+(?=\n\n|\Z)")
LABEL = re.compile(r"label: [0-9]+\Z")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def _merge(history, spans):
    items = []
    for a, b in spans:
        _require(
            type(a) is int and type(b) is int and 0 <= a < b <= len(history),
            "invalid span",
        )
        items.append((a, b))
    return _union(items)


def _union(items):
    # Delivery coalesces overlaps only. Adjacent fragments keep their tags.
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
    """One question and condition. Both mutable caches are local to this question."""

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

    canonical = delivered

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


class WordTokenizer:
    """Demonstration meter. Each whitespace-delimited word costs one unit."""

    def encode(self, text, *, add_special_tokens=False):
        from types import SimpleNamespace

        return SimpleNamespace(ids=text.split())


def public_budget(price, query):
    """Count the public request and visible text using the billing tokenizer."""
    lines = sum(bool(line.strip()) for line in query.splitlines())
    limit = min(PUBLIC_LIMIT, 8 * price.length(query) * lines**2)
    return price.empty + min(limit, price.length(price.s))
