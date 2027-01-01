"""Lexical features and units of the visible history.
All offsets are half-open Python character offsets. No file or model service I/O.
"""

import heapq
import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple

STOP = set(
    """i we you they it he she me my him his her their your our this that these those the of a an
and as are is were been being be was for at with to from than by then if will do should would could
in on have has had or what when where how who may which whose there while them so does why some
all any just can very would about into after before here based following given during between did was
also its now has but through more use need gets get said up out it's about""".split()
)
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


def atom(text):
    words = terms(text)
    caps = {
        stem(x.casefold()) for x in TOKEN.findall(text) if len(x) > 1 and x[0].isupper()
    }
    a = frozenset(words)
    return Atom(
        a,
        frozenset(zip(words, words[1:])),
        a & caps,
        frozenset(w for w in words if any(c.isdigit() for c in w)),
        bool(
            re.search(
                r"\b(?:not|cannot|no|never|avoid|except|prohibit\w*|forbid\w*|exclude\w*)\b",
                text,
                re.I,
            )
        ),
        bool(
            re.search(
                r"\b(?:if|only|unless|without|must|required?|because|thus|when|since|until|after|before|limit|due|prevent\w*)\b",
                text,
                re.I,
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
    re.I,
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
    if (
        raw.startswith("The ")
        and re.search(r"\s(?:was|plays|works)\s", raw)
        and " is " in raw
    ):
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
            head = re.sub(
                r"^[a-z]+(?: [a-z]+){0,5} (?:of|in|where|that) (?:the )?", "", body
            )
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

    def __init__(self, text, *, relations=True):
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
            rec = declarative(raw) if relations else None
            if rec:
                self.edges[i] = rec
                u, v, k, rel, n = rec
                if k in active:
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
        self.w = {
            w: math.log(1 + (len(self.z) + 1) / (len(p) + 0.5))
            for w, p in self.post.items()
        }
        self.ndead = sorted(self.dead)
        self.footprint = dict(
            chars=len(text),
            units=len(self.z),
            keys=len(self.w),
            postings=sum(map(len, self.post.values())),
            edges=len(self.edges),
            superseded=len(self.dead),
        )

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
            r = score(i) * (
                1 + 0.19 * min(3, phrase) + 0.09 * min(3, len(x.titles & obs.titles))
            )
            ranks.append((i, r))
        return sorted(ranks, key=lambda x: (-x[1], x[0]))[:limit]
