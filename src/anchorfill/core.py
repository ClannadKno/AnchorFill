"""AnchorFill's single-pass selection and completion boundary."""

import json
from bisect import bisect_left
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from .budget import Price, WordTokenizer, public_budget
from .events import commit
from .index import FEATURES, Index, declarative
from .relations import Registry, close
from .selection import choose

PRESETS = (
    "full",
    "initial",
    "no-events",
    "no-relations",
    "no-event-completion",
    "no-relation-completion",
)
Span = tuple[int, int]


@dataclass(frozen=True)
class Evidence:
    """One delivered passage. Offsets are half-open Unicode character positions."""

    id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Result:
    evidence: tuple[Evidence, ...]
    spans: tuple[Span, ...]
    context: str
    tokens: int
    budget: int
    trace: dict | None


@lru_cache(maxsize=1)
def _parameters():
    config = json.loads(files("anchorfill").joinpath("weights.json").read_bytes())
    if config["features"] != FEATURES or len(config["weights"]) != len(FEATURES):
        raise ValueError("The feature order does not match the scoring weights.")
    return config


class _WindowGuard:
    """In the path ablation, invalidations apply only to the final event window."""

    def __init__(self, index):
        self.index = index
        self.dead = None

    def __len__(self):
        if self.dead is None:
            active = {}
            dead = set()
            for i, (a, b) in enumerate(self.index.z):
                record = declarative(self.index.text[a:b])
                if not record:
                    continue
                key, n = record[2], record[-1]
                if key in active:
                    old, ordinal = active[key]
                    if ordinal < n:
                        dead.add(old)
                    elif ordinal > n:
                        dead.add(i)
                if i not in dead:
                    active[key] = (i, n)
            self.dead = [self.index.starts[i] for i in sorted(dead)]
        return len(self.dead)

    def __getitem__(self, i):
        return self.dead[i]


class Selector:
    """Reuse lexical postings only across queries on the same visible history."""

    def __init__(self, history: str):
        if not isinstance(history, str):
            raise ValueError("History must be text.")
        self.history = history
        self._indexes = {}

    def retrieve(
        self,
        query: str,
        *,
        budget: int | None = None,
        tokenizer=None,
        wrapper="{context}",
        preset="full",
        trace=False,
    ) -> Result:
        """Use a public query, an optional explicit wrapped-memory cap and a local meter."""
        if preset not in PRESETS:
            raise ValueError("Unknown selection preset.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Provide a nonempty public query.")
        meter = Price(
            self.history, wrapper, WordTokenizer() if tokenizer is None else tokenizer
        )
        if budget is None:
            budget = public_budget(meter, query)
        if type(budget) is not int or budget < meter.empty:
            raise ValueError(
                f"The budget must be an integer of at least {meter.empty} tokens."
            )
        relations = preset != "no-relations"
        if relations not in self._indexes:
            index = Index(self.history, relations=relations)
            index.dead_starts = tuple(index.starts[i] for i in index.ndead)
            self._indexes[relations] = index
        g = copy(self._indexes[relations])
        g.reg = Registry(g)
        g.ranks = []
        g.events = preset != "no-events"
        g.relations = relations
        base, plan = choose(g, query, budget, meter, _parameters())
        spans, reason, addition, mode = base, "base", None, ""
        if (
            relations
            and preset not in ("initial", "no-relation-completion")
            and g.reg.deferred
        ):
            spans, reason, addition = close(g, query, spans, plan, meter)
        if (
            g.events
            and preset not in ("initial", "no-event-completion")
            and reason != "complete"
            and len(g.ranks) == sum(bool(line.strip()) for line in query.splitlines())
            and len(g.ranks) >= 3
        ):
            route = next((r[1][:-1] for r in plan["pool"] if r[0] == "order"), ())
            guard = g.dead_starts if relations else _WindowGuard(g)
            spans, _, reason, extra = commit(
                g.z,
                g.starts,
                g.ranks,
                route,
                spans,
                meter.actual(spans),
                budget,
                meter,
                guard,
            )
            if extra:
                addition = extra[:2]
                mode = extra[-1]
        paid = meter.actual(spans)
        if not 0 <= paid <= budget:
            raise RuntimeError("Final memory exceeds the token budget.")
        if any(
            bisect_left(g.dead_starts, a) != bisect_left(g.dead_starts, b)
            for a, b in spans
        ):
            raise RuntimeError("Selected a superseded unit.")
        evidence = tuple(
            Evidence(f"{a}:{b}", a, b, self.history[a:b])
            for a, b in meter.delivered(spans)
        )
        detail = None
        if trace:
            detail = dict(
                initial=tuple(base),
                initial_tokens=plan["paid"],
                soft=plan["soft"],
                selected_groups=[
                    (plan["pool"][j][0], tuple(plan["pool"][j][1]))
                    for j in plan["order"]
                ],
                confidence=plan["confidence"],
                reserved=len(g.reg.deferred),
                rebound=len(g.reg.rebound),
                decision=reason,
                mode=mode,
                addition=addition,
            )
        return Result(
            evidence, tuple(spans), meter.serialize(spans), paid, budget, detail
        )


def retrieve(history: str, query: str, **options) -> Result:
    """Select and serialize evidence in source order from a legal history prefix."""
    return Selector(history).retrieve(query, **options)
