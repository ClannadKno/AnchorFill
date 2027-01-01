"""Boundary matching and recovery of a unique unselected successor."""

import re

from .index import merge, terms


def reduce_prefix(x):
    # At most one copula and one English determiner at the extraction boundary.
    return re.sub(r"^(?:(?:is|are|was|were) )?(?:(?:a|an|the) )?", "", x)


class Registry:
    def __init__(self, g):
        self.deferred = []
        self.rebound = []
        self.lookup = {}
        for h in g.out:
            key = reduce_prefix(h)
            if key:
                self.lookup[key] = h if key not in self.lookup else None

    def bind(self, g, obj, path, need):
        if not need or obj in g.out:
            return obj
        h = self.lookup.get(reduce_prefix(obj))
        if h and h not in [g.edges[i][0] for i in path]:
            self.rebound.append((obj, h, path))
            return h
        return obj

    def park(self, g, choices, route, pending, seen, common):
        if len(choices) != 1 or len(route) < 2 or not pending - seen:
            return
        if g.edges[route[-1]][1] in [g.edges[i][0] for i in route]:
            return
        self.deferred.append((route, pending - seen, (pending - seen) - common, seen))


def alternatives(g, z, t):
    if not g.reg.deferred:
        return []
    selected = {tuple(t["pool"][j][1]) for j in t["order"] if t["pool"][j][0] == "link"}
    return [
        (ids, r, u, seen)
        for ids, r, u, seen in g.reg.deferred
        if ids[:-1] in selected
        and not any(l <= g.z[ids[-1]][0] and g.z[ids[-1]][1] <= h for l, h in z)
    ]


def close(g, query, spans, selection, price):
    """Complete only an anchored first hop with one agreed, affordable leaf."""
    proposed = alternatives(g, spans, selection)
    if not proposed:
        return spans, "base", None
    pool = selection["pool"]
    continued = {
        pool[j][1][0]
        for j in selection["order"]
        if pool[j][0] == "link" and len(pool[j][1]) > 1
    }
    leaves = set()
    for ids, remaining, uncommon, seen in proposed:
        if len(ids) != 2 or ids[0] in continued:
            continue
        if not uncommon or len(remaining) < 2:
            continue
        outer = next((x for x in terms(query) if x in seen or x in remaining), None)
        if outer in seen:
            continue
        leaves.add(ids[-1])
    if len(leaves) != 1:
        return spans, "blocked", None
    successor = g.z[next(iter(leaves))]
    alt = merge([*spans, successor])
    if price.actual(alt) <= selection["hard"]:
        return alt, "complete", successor
    return spans, "cap", None
