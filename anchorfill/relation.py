"""Normalize unique entity bindings and complete a single unambiguous relation."""

import re

from .search import merge, terms


def reduce_prefix(x):
    # At most one copula and one English determiner at the extraction boundary.
    return re.sub(r"^(?:(?:is|are|was|were) )?(?:(?:a|an|the) )?", "", x)


class Registry:
    def __init__(self, g, normalize=True):
        self.normalize = normalize
        self.lookup = {}
        for h in g.out:
            key = reduce_prefix(h)
            if key:
                self.lookup[key] = h if key not in self.lookup else None

    def restart(self):
        self.deferred = []
        self.rebound = []
        self.early = []

    def bind(self, g, obj, path, need):
        if not need or obj in g.out:
            return obj
        h = self.lookup.get(reduce_prefix(obj))
        if h and h not in [g.edges[i][0] for i in path]:
            self.rebound.append((obj, h, path))
            return h
        return obj

    def park(self, g, choices, route, pending, seen, common, value):
        if len(choices) != 1 or len(route) < 2 or not pending - seen:
            return
        if g.edges[route[-1]][1] in [g.edges[i][0] for i in route]:
            return
        if len(route) == 2:
            self.early.append((route, value, seen))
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


def close(g, q, z, t, bill):
    proposed = alternatives(g, z, t)
    if not proposed:
        return z, ""
    accepted = []
    continued = {
        t["pool"][j][1][0]
        for j in t["order"]
        if t["pool"][j][0] == "link" and len(t["pool"][j][1]) > 1
    }
    for ids, r, u, seen in proposed:
        # A lexical orphan can establish the first cross-record binding only.
        # Existing grounded chains still run to the original depth in paths().
        if len(ids) != 2 or ids[0] in continued:
            continue
        if not u or len(r) < 2:
            continue
        # The first substantive cue of the request is often the head of the requested relation.
        outer = next((x for x in terms(q) if x in seen or x in r), None)
        if outer in seen:
            continue
        accepted.append((ids, r, u, seen))
    leaves = {row[0][-1] for row in accepted}
    if len(leaves) != 1:
        return z, "blocked"
    i = next(iter(leaves))
    alt = merge(list(z) + [g.z[i]])
    if bill.actual(alt) <= t["hard"]:
        return alt, "complete"
    return z, "cap"
