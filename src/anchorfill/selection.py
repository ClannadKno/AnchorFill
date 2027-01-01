"""Bounded search for sets whose source attribution survives compression."""

import heapq
import math
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from typing import NamedTuple

from .index import STOP, atom, dot, features, merge, norm, terms


class Bundle(NamedTuple):
    kind: str
    ids: tuple
    spans: tuple
    prior: float
    claim: tuple


def paths(index, q, raw):
    """Propose directed connections. All edges must be valid at the read boundary."""
    starts = index.anchors(raw)
    pending = set(q.words)
    for s in starts:
        pending.difference_update(terms(s))
    common = set(
        terms("name current city country place head position work language original")
    )
    qt = norm(raw)

    def walk(s, path, seen, mass, unsupported):
        if len(path) >= 5:
            return
        choices = []
        for i in index.out.get(s, ()):
            if i in path:
                continue
            sub, obj, key, rel, n = index.edges[i]
            fresh = (pending - seen) & rel
            match = sum(0.36 if w in common else 1.0 for w in fresh)
            match += 0.62 * len(fresh) / max(1, len(rel))
            # Left-phrase bigrams that occur in the demand can distinguish similar roles.
            w = key.split()
            match += 0.21 * min(
                4,
                sum(
                    a + " " + b in qt
                    and a + " " + b not in sub
                    and (a not in STOP or b not in STOP)
                    for a, b in zip(w, w[1:])
                ),
            )
            choices.append((match, n, i, fresh))
        choices.sort(key=lambda x: (-x[0], -x[1]))
        for match, n, i, fresh in choices[:10]:
            sub, obj, key, rel, _ = index.edges[i]
            route = path + (i,)
            value = (
                mass + match - 0.43 * (bool(path)) - 0.72 * (not fresh and bool(path))
            )
            if not fresh and path:
                index.reg.park(index, choices, route, pending, seen, common)
            if fresh or not path:
                # Alternatives for the very same relation are compared as a whole.
                yield Bundle(
                    "link",
                    route,
                    tuple(index.z[x] for x in route),
                    2.3 + 1.5 * value,
                    ("link", index.edges[route[0]][0], tuple(sorted(seen | fresh))),
                )
            obj = index.reg.bind(index, obj, route, pending - seen - fresh)
            if obj in index.out and (fresh or not unsupported) and len(route) < 5:
                yield from walk(obj, route, seen | fresh, value, not fresh)

    for s in starts[:5]:
        yield from walk(s, (), set(), 0, False)


def runs(index, obs):
    """Monotone assignment with soft slack for missing observations and local changes of pace."""
    if len(obs) < 2:
        return []
    beam = [(0.0, (), 0.0)]
    for j, x in enumerate(obs):
        ranks = index.locate(x, 14)
        index.ranks.append(ranks)
        if not ranks:
            continue
        options = list(beam)
        for u, path, pace in beam:
            for i, v in ranks:
                if v < 0.065:
                    continue
                p = index.starts[i]
                if path and p <= path[-1][1]:
                    continue
                gain = math.sqrt(v) + 0.26 * v
                d = pace
                if path:
                    step = (p - path[-1][1]) / (j - path[-1][0])
                    if pace:
                        gain -= min(
                            0.90, 0.37 * abs(math.log((step + 240) / (pace + 240)))
                        )
                        d = 0.48 * pace + 0.52 * step
                    else:
                        d = step
                options.append((u + gain, path + ((j, p, i),), d))
        beam = []
        seen = set()
        for rec in sorted(options, reverse=True):
            if rec[1]:
                k = rec[1][-1][1] // 400, round(math.log(1 + rec[2]) * 3)
                if k in seen:
                    continue
                seen.add(k)
            beam.append(rec)
            if len(beam) >= 44:
                break
    out = []
    chosen = []
    for u, path, d in beam:
        if len(path) < 2 or d < 200:
            continue
        pos = path[-1][1] + (len(obs) - 1 - path[-1][0]) * d
        if any(abs(pos - old) < max(d * 0.42, 600) for old in chosen):
            continue
        chosen.append(pos)
        trust = min(1, u / len(obs)) * len(path) / len(obs)
        anchors = tuple(a[2] for a in path)
        # One further interval is a hypothesis. No unseen source offsets are usable.
        lo = max(0, int(pos - 0.22 * d) - 240)
        hi = min(len(index.text), int(pos + min(2.6 * d + 1100, 22000)))
        if hi <= lo:
            continue
        zones = index.pieces(*index.bounds(lo, hi))
        premise = tuple(index.z[i] for i in anchors)
        for k, (a, b) in enumerate(zones):
            step = max(1400, min(4400, round(0.65 * d)))
            for start in range(a, b, step):
                end = min(start + step, b)
                if start >= end:
                    continue
                z = index.pieces(*index.bounds(start, end))
                target = bisect_right(index.starts, (start + end) // 2) - 1
                if target < 0 or target in index.dead:
                    continue
                bonus = (
                    3.4 * trust
                    + min(1.6, u * 0.5)
                    - 0.19 * (start - a) / step
                    - 0.58 * (len(chosen) - 1)
                )
                out.append(
                    Bundle(
                        "order",
                        anchors + (target,),
                        tuple(merge([*premise, *z])),
                        bonus,
                        ("neighborhood", target),
                    )
                )
        if len(chosen) >= 4:
            break
    return out


def propose(index, q, query):
    n = len(index.z)
    if not n:
        return []
    candidates = list(paths(index, q, query))[:300] if index.relations else []
    clauses = (
        [atom(x) for x in query.splitlines() if len(terms(x)) >= 3][-10:]
        if index.events
        else []
    )
    if index.events:
        candidates.extend(runs(index, clauses))
    ranked = index.locate(q, 86)
    important = {i: v for i, v in ranked}
    for x in clauses[-3:]:
        for i, v in index.locate(x, 9):
            important[i] = max(important.get(i, 0), 0.94 * v)
    anchors = sorted(important, key=lambda i: (-important[i], i))
    for j, i in enumerate(anchors):
        a, b = index.z[i]
        affinity = 1.38 * important[i] + 0.26 / (1 + j)
        local = ("neighborhood", i)
        candidates.append(Bundle("point", (i,), ((a, b),), affinity, local))
        # Connected assignments can compete with singletons before packing.
        if j < 38:
            left, right = index.bounds(a - 460, b + 700)
            near = [t for t in range(left, right) if t != i and t not in index.dead]

            def affinity_to(t):
                overlap = index.tokens[i] & index.tokens[t]
                return (
                    important.get(t, 0)
                    + 0.035 * min(8, len(overlap))
                    - 0.008 * abs(i - t)
                )

            neighbors = sorted(near, key=lambda t: (-affinity_to(t), t))[:3]
            for t in neighbors:
                candidates.append(
                    Bundle(
                        "pair", (i, t), (index.z[i], index.z[t]), affinity + 0.10, local
                    )
                )
            if len(neighbors) > 1:
                ids = (i, *neighbors[:2])
                candidates.append(
                    Bundle(
                        "triple",
                        ids,
                        tuple(index.z[t] for t in ids),
                        affinity + 0.13,
                        local,
                    )
                )
            # Rare repeated entities can connect distant paragraphs.
            if j < 12:
                bridge = Counter()
                for w in sorted(index.tokens[i] - q.words):
                    hits = index.post[w]
                    if 1 < len(hits) < min(80, max(5, n // 14)):
                        for t in hits:
                            if abs(t - i) > 1:
                                bridge[t] += index.w[w]
                links = heapq.nlargest(
                    2,
                    bridge,
                    key=lambda t: (bridge[t] * (0.2 + important.get(t, 0)), -t),
                )
                for t in links:
                    candidates.append(
                        Bundle(
                            "bridge",
                            (i, t),
                            (index.z[i], index.z[t]),
                            affinity + 0.16 * min(2, bridge[t] / 8),
                            ("join", i, t),
                        )
                    )
        # Context can play an independent role, but a surviving core consumes
        # most of the credit of a wider view of that same core.
        z = index.nearby(i, 700, 1480)
        candidates.append(Bundle("context", (i,), tuple(z), affinity + 0.19, local))
    count = min(54, n)
    for j in range(count):
        i = min(n - 1, int((j + 0.5) * n / count))
        if i in index.dead:
            continue
        candidates.append(
            Bundle(
                "stratum",
                (i,),
                tuple(index.nearby(i, 850, 1100)),
                0.11,
                ("neighborhood", i),
            )
        )
    return candidates


def score(index, request, candidates, model):
    q = atom(request)
    w = model["weights"]
    # Unseen words carry the median prior of one infrequent demand word.
    weights = {x: index.w.get(x, min(5.0, math.log(len(index.z) + 2))) for x in q.words}

    @lru_cache(None)
    def get(i):
        a, b = index.z[i]
        return atom(index.text[a:b])

    @lru_cache(None)
    def energy(ids):
        return dot(w, features(q, [get(i) for i in ids], weights))

    out = []
    # Each source span can be challenged by a different observed owner.
    # Search a bounded set of alternatives matched on query cues; never
    # treat a failed lexical substitution as a semantic equivalence label.
    competitors = list(
        dict.fromkeys(
            c.ids[0] for c in candidates if len(c.ids) == 1 and c.kind == "point"
        )
    )[:16]

    @lru_cache(None)
    def rivals(i):
        a = get(i)
        return sorted(
            (t for t in competitors if t != i and get(t).words != a.words),
            key=lambda t: (
                -len(a.words & get(t).words & q.words),
                -len(a.titles & get(t).titles),
                abs(len(get(t).words) - len(a.words)),
                t,
            ),
        )[:2]

    # The bounded adjustments cannot rescue an offer below this threshold.
    bound = -math.inf
    for x in candidates:
        if x.kind != "link" and bound > 2.7 and x.prior + 2.46000001 < bound - 2.3:
            continue
        ids = tuple(sorted(set(x.ids)))
        e = energy(ids)
        # Loss when the best single member is omitted vs when an entire
        # connected set disappears. Non-additive terms are kept once.
        remove = [energy(ids[:k] + ids[k + 1 :]) for k in range(len(ids))]
        joint = e - max(remove)
        lift = e - max(energy((t,)) for t in ids)
        min_margin = math.inf
        for i in ids:
            for t in rivals(i):
                if t not in ids:
                    alt = tuple(sorted(t if b == i else b for b in ids))
                    min_margin = min(min_margin, e - energy(alt))
        if not math.isfinite(min_margin):
            min_margin = 0.0
        u = x.prior + 0.88 * math.tanh(e / 3) + 0.62 * math.tanh(lift / 1.6)
        u += 0.61 * math.tanh(min_margin / 1.8)
        if len(ids) > 1:
            u += 0.35 * math.tanh(joint / 1.6)
        cov = set().union(*(get(t).words for t in ids)) & q.words
        cues = [("word", a) for a in sorted(cov)]
        if x.kind == "link":
            # A relation implicitly requested by a paraphrase can still be the
            # unique current continuation, even without a lexical match.
            cues += [("edge", i) for i in ids]
        # Exact coordinate obligations are distinct from word coverage.
        if x.kind == "link":
            bound = max(u, bound)
        out.append((x, u, e, joint, lift, cues, min_margin))
    return out


def choose(index, query, budget, price, model):
    q = atom(query)
    proposals = propose(index, q, query)
    offers = score(index, query, proposals, model)
    empty = price.actual([])
    assert empty <= budget
    target = empty + int(model["rate"] * (budget - empty))
    # One posterior over competing source assignments. Compare full routes to
    # prefixes by dominance of their matched conditions. Ties retain both.
    best = max((r[1] for r in offers), default=0.0)
    confidence = max((s for b, s, *_ in offers if b.kind == "link"), default=-100)
    keep = []
    trace = []
    for ix, (x, u, e, joint, lift, cues, min_margin) in enumerate(offers):
        spans = merge(x.spans)
        claim = x.claim
        record = [
            x.kind,
            list(x.ids),
            spans,
            round(u, 5),
            round(e, 5),
            round(joint, 5),
            round(lift, 5),
            "pending",
            round(min_margin, 5),
        ]
        trace.append(record)
        if u < best - 2.3 and confidence > 2.7:
            record[7] = "dominated"
            continue
        value = math.exp(max(-11, min(0, (u - best) / 1.33)))
        # Protected supports, softer source-specific credit, and shared query
        # terms. For any facet the best intact alternative determines its value.
        benefits = {claim: value, ("site", x.ids[-1]): 0.36 * value}
        for c in cues:
            benefits[c] = (0.46 if c[0] == "edge" else 0.35) * value
        if x.kind == "order":
            benefits["succession", x.ids[-1]] = 1.7 * value
        size = sum(b - a for a, b in spans)
        priority = (1 + size / 1400) ** 0.17
        upper = sum(benefits.values()) / priority
        heapq.heappush(keep, (-upper, ix, -1, benefits, priority))
    balance = {}
    taken = []
    z = []
    skips = 0
    while keep:
        neg, i, epoch, offers_i, scale = heapq.heappop(keep)
        gain = sum(max(0.0, v - balance.get(key, 0)) for key, v in offers_i.items())
        if gain < model["floor"]:
            trace[i][7] = "saturated"
            continue
        if epoch != len(taken) and keep and gain / scale < -keep[0][0] - 1e-9:
            heapq.heappush(keep, (-gain / scale, i, len(taken), offers_i, scale))
            continue
        bundle = trace[i][2]
        zz = merge(z + bundle)
        if zz == z:
            trace[i][7] = "already_visible"
        else:
            # Do not stop halfway through a high-confidence explanation. The
            # first full offer can use the hard cap when the soft goal is tight.
            lim = budget if not taken or confidence > 2.7 else target
            bill = price.quote(zz)
            if bill > lim and (
                bill - lim > max(6, len(zz) * 3) or price.actual(zz) > lim
            ):
                trace[i][7] = "capacity"
                skips += 1
                if skips >= 14 and taken:
                    break
                continue
            taken.append(i)
            trace[i][7] = "selected"
            trace[i].extend([round(gain, 6), bill])
            z = zz
        for key, v in offers_i.items():
            balance[key] = max(balance.get(key, 0.0), v)
    while price.actual(z) > budget and taken:
        trace[taken.pop()][7] = "final_price"
        z = merge([s for j in taken for s in trace[j][2]])
    # Reverse check on the union. Remove a whole offer only when the rest
    # already exposes every one of its original coordinates.
    for i in taken[::-1]:
        rest = merge([s for j in taken if j != i for s in trace[j][2]])
        if rest == z:
            taken.remove(i)
            trace[i][7] = "same_source"
    for r in trace:
        if r[7] == "pending":
            r[7] = "capacity_stop"
    return z, dict(
        pool=trace,
        order=taken,
        paid=price.actual(z),
        soft=target,
        hard=budget,
        source=index.footprint,
        confidence=confidence,
        candidates=len(proposals),
    )
