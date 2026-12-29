"""AnchorFill on a single visible history. Reuse the index for serial requests."""

import json
from bisect import bisect_left
from copy import copy
from functools import lru_cache
from pathlib import Path

from .controls import EVENT_CONTROLS, RELATION_CONTROLS, Controls
from .event import commit
from .projection import _check, _sha
from .relation import Registry, close
from .search import FEATURES, Bundle, Index, atom, pack, propose, score
from .variants import VARIANTS


@lru_cache(maxsize=1)
def weights():
    path = Path(__file__).parent / "assets" / "weights.json"
    model = json.loads(
        _check(
            path, "70dd4e43f83f2a898297e340301c01459c7765faf5ceffed150a1c20a4731b9b"
        ).read_bytes()
    )
    if model["features"] != FEATURES or len(model["weights"]) != len(FEATURES):
        raise ValueError("Incompatible group scoring weights")
    return model


def pool(g, raw, v):
    candidates = [
        x
        for x in raw
        if (v.multi or x.kind != "link" or len(x.ids) < 2) and (v.ordered or x.kind != "order")
    ]
    if v.early:
        used = {x.ids for x in candidates if x.kind == "link"}
        for ids, value, seen in g.reg.early:
            if ids in used:
                continue
            used.add(ids)
            candidates.append(
                Bundle(
                    "link",
                    ids,
                    tuple(g.z[i] for i in ids),
                    2.3 + 1.5 * value,
                    ("link", g.edges[ids[0]][0], tuple(sorted(seen))),
                )
            )
    return candidates


def finish(g, query, z, trace, route, price, v):
    reason = "base"
    if v.relation and g.reg.deferred:
        z, reason = close(g, query, z, trace, price)
    if (
        v.event
        and reason != "complete"
        and len(g.ranks) >= 3
        and len(g.ranks) == sum(bool(l.strip()) for l in query.splitlines())
    ):
        z, _, reason, extra = commit(
            g.z, g.starts, g.ranks, route, z, price.actual(z), trace["hard"], price, g.dead_starts
        )
        return z, reason, extra
    return z, reason, None


def record(g, method, cap, price, initial, z, decision, mode, **details):
    paid = price.actual(z)
    if not 0 <= paid <= cap:
        raise ValueError("Budget exceeded")
    for a, b in z:
        if bisect_left(g.dead_starts, a) != bisect_left(g.dead_starts, b):
            raise ValueError("A superseded unit entered the selection")
    return dict(
        method=method,
        budget=cap,
        initial=initial,
        base_paid=price.actual(initial),
        spans=z,
        delivered=price.delivered(z),
        paid=paid,
        decision=decision or "base",
        temporal_mode=mode,
        evidence_sha=_sha(price.serialize(z)),
        **details,
    )


class Selector:
    """Build once per immutable history. The caller supplies only a public request and pricing."""

    def __init__(self, history):
        self.model = weights()
        self._indices = {}
        self.index = self._index(history, True)[0]

    def _index(self, history, versions):
        if versions not in self._indices:
            g = Index(history, filter_versions=versions)
            g.dead_starts = tuple(g.starts[i] for i in g.ndead)
            self._indices[versions] = g, Registry(g)
        return self._indices[versions]

    def choose(self, public_request, cap, price, method="full"):
        return self.choose_many(public_request, cap, price, [method])[0]

    def choose_many(self, public_request, cap, price, methods, *, controls=False):
        """Run paired interventions. Cache proposals within a query, never across queries."""
        methods = tuple(dict.fromkeys(methods))
        if price.s != self.index.text or not public_request.strip():
            raise ValueError("A nonempty request and a price for this same history are required")
        if not methods or any(name not in VARIANTS for name in methods):
            raise ValueError(f"Expected methods from {list(VARIANTS)}")
        if controls and "full" not in methods:
            raise ValueError("Controls require full")
        atom.cache_clear()
        try:
            return self._paired(public_request, cap, price, methods, controls)
        finally:
            atom.cache_clear()

    def _paired(self, q, cap, price, methods, controls):
        proposals = {}

        def candidates(v):
            key = (v.versions, v.normalize)
            if key not in proposals:
                idx, reg = self._index(self.index.text, v.versions)
                g = copy(idx)
                g.reg = copy(reg)
                g.reg.normalize = v.normalize
                g.reg.restart()
                g.ranks = []
                proposals[key] = g, propose(g, atom(q), q)
            return proposals[key]

        # Reuse the *identical* initial selection when only post-packing switches change.
        # A cached exact cost can change a later quote, so isolate the tariff caches by pack.
        @lru_cache(None)
        def initial(name):
            v = VARIANTS[name]
            g, raw = candidates(v)
            bill = copy(price)
            bill.bill = {}
            bill.part = {}
            lock = initial("full")[2]["hard_branch"] if v.lock_branch else None
            offers = score(g, q, pool(g, raw, v), self.model, v)
            z, trace = pack(offers, cap, bill, self.model, v, lock)
            # Removing order bundles must not also disable the event continuation rule.
            if not v.ordered:
                route = initial("full")[3]
            else:
                route = next((r[1][:-1] for r in trace["pool"] if r[0] == "order"), ())
            return g, z, trace, route, bill

        outputs = []
        try:
            for name in methods:
                v = VARIANTS[name]
                source = (
                    "full"
                    if name in ("initial", "no_relation_completion", "no_event_continuation")
                    else name
                )
                g, base, tr, route, bill = initial(source)
                z, reason, extra = finish(g, q, base, tr, route, bill, v)
                row = record(
                    g,
                    name,
                    cap,
                    bill,
                    base,
                    z,
                    reason,
                    extra[-1] if extra else "",
                    hard_branch=tr["hard_branch"],
                    rebound=len(g.reg.rebound),
                    parked=len(g.reg.deferred),
                )
                outputs.append(row)
                if controls and name == "full" and reason in ("complete", "extend"):
                    names = RELATION_CONTROLS if reason == "complete" else EVENT_CONTROLS
                    ids = (
                        {i for x in candidates(v)[1] for i in x.ids}
                        if reason == "complete"
                        else None
                    )
                    for control in names:
                        spans, why, mode, details = Controls(g).apply(
                            control, tuple(base), row, extra, bill, q, ids
                        )
                        outputs.append(
                            record(g, control, cap, bill, base, spans, why, mode, **details)
                        )
            return outputs
        finally:
            initial.cache_clear()
