"""Build an index over the visible history and pack evidence under a token budget."""

import heapq
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, pairwise
from typing import NamedTuple

STOP_WORDS = """i we you they it he she me my him his her their your our this that these those the of a an
and as are is were been being be was for at with to from than by then if will do should would could
in on have has had or what when where how who may which whose there while them so does why some
all any just can very would about into after before here based following given during between did was
also its now has but through more use need gets get said up out it's about"""
STOP = set(STOP_WORDS.split())
SYN = {}
for g in (
    "write written wrote writer author authorship",
    "work works job occupation profession career",
    "child son daughter children",
    "marry wife husband spouse married",
    "employ employer employee employment employed",
    "born birth birthplace",
    "die died death",
    "nationality national citizen citizenship",
    "study studied graduate school university educated education",
    "found founder founded establishment",
    "create created creator",
    "direct director directed",
    "produce produced producer manufacturer",
    "develop developed developer",
    "speak spoken speaks",
    "reside live lived resident",
    "original origin originally",
    "perform performed performer",
    "famous known",
    "religion religious faith",
    "make made",
    "take took taken",
    "tell told",
    "give gave given",
    "send sent",
    "bring brought",
    "go went gone",
    "meet met",
    "think thought",
    "find founds",
    "hold held",
    "leave left",
    "say says",
    "position role",
    "start begin began",
    "see saw seen",
    "location located locate",
    "chairman chairperson chair",
    "buy bought purchase",
):
    for w in g.split():
        SYN[w] = g.split()[0]
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@lru_cache(50000)
def stem(w):
    if w in SYN:
        return SYN[w]
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 6:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 5:
        w = w[:-2]
    elif w.endswith("s") and len(w) > 4 and not w.endswith(("us", "is", "ss")):
        w = w[:-1]
    if w.endswith("e") and len(w) > 5:
        w = w[:-1]
    return w


def terms(t):
    return [
        stem(w)
        for w in TOKEN.findall(t.casefold())
        if w not in STOP and (len(w) > 1 or w.isdigit())
    ]


def norm(s):
    return " ".join(TOKEN.findall(re.sub(r"['’]s\b", "", s.casefold())))


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class Atom(NamedTuple):
    words: frozenset
    pairs: frozenset
    titles: frozenset
    nums: frozenset
    neg: bool
    condition: bool
    asks: bool
    roles: frozenset


@lru_cache(2048)
def atom(text):
    words = terms(text)
    caps = {stem(x.casefold()) for x in TOKEN.findall(text) if len(x) > 1 and x[0].isupper()}
    a = frozenset(words)
    return Atom(
        a,
        frozenset(pairwise(words)),
        a & caps,
        frozenset(w for w in words if any(c.isdigit() for c in w)),
        bool(
            re.search(
                r"\b(?:not|cannot|no|never|avoid|except|prohibit\w*|forbid\w*|exclude\w*)\b",
                text,
                re.IGNORECASE,
            )
        ),
        bool(
            re.search(
                r"\b(?:if|only|unless|without|must|required?|because|thus|when|since|until|after|before|limit|due|prevent\w*)\b",
                text,
                re.IGNORECASE,
            )
        ),
        "?" in text,
        frozenset(
            re.findall(
                r"\b(?:user|agent|assistant|model|system|client|manager|owner|seller|buyer)\b",
                text.lower(),
            )
        ),
    )


FEATURES = [
    "union",
    "peak",
    "weak",
    "independent",
    "repeated",
    "phrase",
    "name",
    "numeric",
    "rare_peak",
    "common_outside_query",
    "common_name",
    "shared_role",
    "any_constraint",
    "all_constraint",
    "negated",
    "question_share",
    "matched_pair",
    "binding",
    "weak_name",
    "common_query",
]


def features(q, group, weight):
    """Pooling is invariant to ordering. No position, span count, raw length or labels."""
    if not group:
        return [0.0] * len(FEATURES)
    denom = sum(weight.get(t, 1.0) for t in q.words) or 1.0

    def mass(ws):
        return sum(weight.get(t, 1.0) for t in ws) / denom

    hits = [q.words & x.words for x in group]
    covered = set().union(*hits)
    m = [mass(h) for h in hits]
    peak = max(m)
    pair = set().union(*(x.pairs for x in group))
    name = set().union(*(x.titles for x in group))
    numbers = set().union(*(x.nums for x in group))

    def fraction(a, b):
        return len(a & b) / max(1, len(a))

    repeated = set()
    outside = same_name = role = shared = 0.0
    for i, j in combinations(range(len(group)), 2):
        x, y = group[i], group[j]
        joint = x.words & y.words
        repeated.update(joint & q.words)
        outside = max(outside, min(1, len(joint - q.words) * 0.4))
        same_name = max(same_name, float(bool(x.titles & y.titles)))
        role = max(role, float(bool(x.roles & y.roles)))
        shared = max(shared, float(bool(joint & q.words)))
    value = mass(covered)
    title = fraction(q.titles, name)
    num = fraction(q.nums, numbers)
    return [
        value,
        peak,
        min(m),
        value - peak,
        mass(repeated),
        fraction(q.pairs, pair),
        title,
        num,
        max([weight.get(t, 1.0) for t in covered] + [0.0])
        / max([weight.get(t, 1.0) for t in q.words] + [1.0]),
        outside,
        same_name,
        role,
        float(any(x.condition for x in group)),
        float(all(x.condition for x in group)),
        float(any(x.neg for x in group)),
        sum(x.asks for x in group) / len(group),
        value * min(m),
        value * (title + num) * 0.5,
        min(fraction(q.titles, x.titles) for x in group),
        shared,
    ]


# Open complements of declaratives. Update identity is the normalized left-hand
# phrase, including the role and prepositions. Only explicit ordinals version it.
NUMBER = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[.)])\s+")
VERB = re.compile(
    r"\s+(?:is|was|were|are|has|have|had|lives|works|worked|plays|became|speaks|died|costs|equals|owns|uses|means|wrote|joined|left|contains|bought|met|likes|visited|went|called|represents)\s+",
    re.IGNORECASE,
)
COMP = re.compile(r"^(?:[a-z]+ ){0,8}(?:in|at|to|for|of|from|by|with|as) ")


def declarative(t):
    m = NUMBER.match(t)
    if not m or len(t) > 420 or "?" in t:
        return
    raw = t[m.end() :].strip().rstrip(".")
    bs = list(VERB.finditer(raw))
    if not bs:
        return
    v = bs[0]
    if raw.startswith("The ") and re.search(r"\s(?:was|plays|works)\s", raw) and " is " in raw:
        v = next((x for x in bs if x[0] == " is "), v)
    left = raw[: v.start()]
    obj = raw[v.end() :]
    skip = COMP.match(obj)
    if skip:
        obj = obj[skip.end() :]
    if not obj:
        return
    pref = raw[: -len(obj)]
    who = re.sub(r"['’]s [a-z]+$", "", left)
    if who.startswith("The "):
        # Find the nominal head by peeling nested relative phrases, without a schema.
        body = who[4:]
        head = re.sub(
            r"^(?:[a-z]+ ){1,10}(?:of|in|where|that|for|by) (?:the )?(?:[a-z]+ )?(?=[A-Z0-9])",
            "",
            body,
        )
        if head == body:
            head = re.sub(r"^[a-z]+(?: [a-z]+){0,5} (?:of|in|where|that) (?:the )?", "", body)
        who = re.sub(r" (?:was [a-z]+|plays|government|works|serves|lives)$", "", head)
    sub = norm(who)
    if not sub or not norm(obj) or sub in STOP:
        return
    rela = frozenset(terms(pref)) - frozenset(terms(who))
    return sub, norm(obj), norm(pref), rela, int(m[1] or m[2])


def units(text):
    # Keep dialogue lines and short records intact, bound long paragraphs.
    for m in re.finditer(r"[^\r\n]+", text):
        a, b = m.span()
        if not m[0].strip():
            continue
        while b - a > 525:
            k = max(text.rfind(ch, a + 130, a + 462) for ch in (". ", "? ", "! ", "。"))
            if k < 0:
                k = text.rfind(" ", a + 180, a + 440)
            k = k + 1 if k >= a else a + 400
            yield a, k
            a = k
        if a < b and text[a:b].strip():
            yield a, b


class Index:
    """State is reconstructed from the entire currently visible prefix, never from questions."""

    def __init__(self, text, *, filter_versions=True):
        self.text = text
        self.z = list(units(text))
        self.starts = [a for a, b in self.z]
        self.edges = {}
        self.dead = set()
        active = {}
        self.out = defaultdict(list)
        self.head = defaultdict(list)
        self.post = defaultdict(list)
        self.tokens = []
        for i, (a, b) in enumerate(self.z):
            raw = text[a:b]
            rec = declarative(raw)
            if rec:
                self.edges[i] = rec
                _u, _v, k, _rel, n = rec
                if filter_versions and k in active:
                    old = active[k]
                    if self.edges[old][-1] < n:
                        self.dead.add(old)
                    elif self.edges[old][-1] > n:
                        self.dead.add(i)
                if i not in self.dead:
                    active[k] = i
            self.tokens.append(frozenset(terms(raw)))
        for i, words in enumerate(self.tokens):
            if i in self.dead:
                continue
            for w in words:
                self.post[w].append(i)
            if i in self.edges:
                s = self.edges[i][0]
                if s not in self.out:
                    self.head[s.split()[0]].append(s)
                self.out[s].append(i)
        self.w = {w: math.log(1 + (len(self.z) + 1) / (len(p) + 0.5)) for w, p in self.post.items()}
        self.ndead = sorted(self.dead)
        self.footprint = {
            "chars": len(text),
            "units": len(self.z),
            "keys": len(self.w),
            "postings": sum(map(len, self.post.values())),
            "edges": len(self.edges),
            "superseded": len(self.dead),
        }

    def bounds(self, a, b):
        i = max(0, bisect_right(self.starts, a) - 1)
        j = min(len(self.z), max(i + 1, bisect_left(self.starts, b)))
        return i, j

    def pieces(self, i, j):
        z = []
        for t in range(bisect_left(self.ndead, i), len(self.ndead)):
            k = self.ndead[t]
            if k >= j:
                break
            if i < k:
                z.append((self.starts[i], self.z[k - 1][1]))
            i = k + 1
        if i < j:
            z.append((self.starts[i], self.z[j - 1][1]))
        return z

    def nearby(self, i, pre, post):
        a, b = self.z[i]
        return self.pieces(*self.bounds(a - pre, b + post))

    def anchors(self, q):
        seq = norm(q).split()
        hits = []
        for i, w in enumerate(seq):
            for key in self.head.get(w, ()):
                n = len(key.split())
                if " ".join(seq[i : i + n]) == key:
                    hits.append((i, i + n, key))
        return sorted(
            {
                k
                for i, j, k in hits
                if not any(u <= i and v >= j and v - u > j - i for u, v, _ in hits)
            }
        )

    def locate(self, obs, limit):
        val = defaultdict(float)
        weights = {w: self.w.get(w, 0.0) for w in obs.words}
        denom = sum(weights.values()) or 1.0
        for w, mass in weights.items():
            for i in self.post.get(w, ()):
                val[i] += mass / denom

        def score(i):
            same = self.tokens[i] & obs.words
            return val[i] * (
                0.56 + 0.44 * min(1, len(same) ** 0.5 / (1 + len(self.tokens[i]) / 65))
            )

        top = heapq.nlargest(limit * 3, val, key=lambda i: (score(i), -i))
        ranks = []
        for i in top:
            a, b = self.z[i]
            x = atom(self.text[a:b])
            phrase = len(x.pairs & obs.pairs)
            r = score(i) * (1 + 0.19 * min(3, phrase) + 0.09 * min(3, len(x.titles & obs.titles)))
            ranks.append((i, r))
        return sorted(ranks, key=lambda x: (-x[1], x[0]))[:limit]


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
    common = set(terms("name current city country place head position work language original"))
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
                    for a, b in pairwise(w)
                ),
            )
            choices.append((match, n, i, fresh))
        choices.sort(key=lambda x: (-x[0], -x[1]))
        for match, n, i, fresh in choices[:10]:
            sub, obj, key, rel, _ = index.edges[i]
            route = path + (i,)
            value = mass + match - 0.43 * (bool(path)) - 0.72 * (not fresh and bool(path))
            if not fresh and path:
                index.reg.park(index, choices, route, pending, seen, common, value)
            if fresh or not path:
                # Alternatives for the very same relation are compared as a whole.
                yield Bundle(
                    "link",
                    route,
                    tuple(index.z[x] for x in route),
                    2.3 + 1.5 * value,
                    ("link", index.edges[route[0]][0], tuple(sorted(seen | fresh))),
                )
            if index.reg.normalize:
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
                        gain -= min(0.90, 0.37 * abs(math.log((step + 240) / (pace + 240))))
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
    candidates = list(paths(index, q, query))[:300]
    clauses = [atom(x) for x in query.splitlines() if len(terms(x)) >= 3][-10:]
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

            def affinity_to(t, i=i):
                overlap = index.tokens[i] & index.tokens[t]
                return important.get(t, 0) + 0.035 * min(8, len(overlap)) - 0.008 * abs(i - t)

            neighbors = sorted(near, key=lambda t: (-affinity_to(t), t))[:3]
            for t in neighbors:
                candidates.append(
                    Bundle("pair", (i, t), (index.z[i], index.z[t]), affinity + 0.10, local)
                )
            if len(neighbors) > 1:
                ids = (i, *neighbors[:2])
                candidates.append(
                    Bundle("triple", ids, tuple(index.z[t] for t in ids), affinity + 0.13, local)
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
                    2, bridge, key=lambda t: (bridge[t] * (0.2 + important.get(t, 0)), -t)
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
            Bundle("stratum", (i,), tuple(index.nearby(i, 850, 1100)), 0.11, ("neighborhood", i))
        )
    return candidates


def score(index, request, candidates, model, variant):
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
        dict.fromkeys(c.ids[0] for c in candidates if len(c.ids) == 1 and c.kind == "point")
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

    bound = -math.inf
    for x in candidates:
        # A bounded sum of tanh terms can add at most 2.46 to the prior.
        if (
            variant.prune
            and x.kind != "link"
            and bound > 2.7
            and x.prior + 2.46000001 < bound - 2.3
        ):
            continue
        ids = tuple(sorted(set(x.ids)))
        if not variant.learned:
            u = x.prior
            e = joint = lift = min_margin = 0.0
            cov = set().union(*(index.tokens[i] for i in ids)) & q.words
        else:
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
            u = x.prior + 0.88 * math.tanh(e / 3)
            if variant.comparisons:
                u += 0.62 * math.tanh(lift / 1.6)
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


def pack(offers, budget, price, model, variant, locked=None):
    """Greedy marginal coverage, followed by exact pricing of the merged intervals."""
    empty = price.actual([])
    if empty > budget:
        raise ValueError(f"Budget {budget} is below the fixed wrapper cost {empty}")
    target = empty + int(model["rate"] * (budget - empty))
    # One posterior over competing source assignments. Compare full routes to
    # prefixes by dominance of their matched conditions. Ties retain both.
    best = max((r[1] for r in offers), default=0.0)
    confidence = max((s for b, s, *_ in offers if b.kind == "link"), default=-100)
    hard_branch = confidence > 2.7 if locked is None else locked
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
        _neg, i, epoch, offers_i, scale = heapq.heappop(keep)
        gain = (
            sum(max(0.0, v - balance.get(key, 0)) for key, v in offers_i.items())
            if variant.marginal
            else sum(offers_i.values())
        )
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
            lim = budget if not taken or hard_branch else target
            bill = price.quote(zz)
            if bill > lim and (bill - lim > max(6, len(zz) * 3) or price.actual(zz) > lim):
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
    return z, {
        "pool": trace,
        "order": taken,
        "paid": price.actual(z),
        "soft": target,
        "hard": budget,
        "hard_branch": hard_branch,
    }
