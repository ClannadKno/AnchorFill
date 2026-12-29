"""Optional BM25 comparison. Pack source blocks in stable rank order at the same cap."""

import itertools
import re
from functools import lru_cache

from . import projection as p
from .search import merge


def vocab(text):
    return re.findall(r"\w+", text.lower())


def blocks(s, tok, step=1024):
    boundaries = [0]
    while boundaries[-1] < len(s):
        a = boundaries[-1]
        stop = min(len(s), a + 65536)
        offsets = tok.encode(s[a:stop], add_special_tokens=False).offsets
        i = 0
        while i + step < len(offsets):
            last = a + offsets[i + step][0]
            left = max(last - 64, boundaries[-1] + 1)
            sep = max(s.rfind(" ", left, last), s.rfind("\n", left, last))
            cut = sep + 1 if sep >= 0 else last
            if cut <= boundaries[-1]:
                raise ValueError("Invalid tokenizer offsets")
            boundaries.append(cut)
            i += step
        if stop == len(s):
            if boundaries[-1] < len(s):
                boundaries.append(len(s))
            break
        if i == 0:
            boundaries.append(stop)
    return list(itertools.pairwise(boundaries))


@lru_cache(1)
def corpus(history, tok):
    from rank_bm25 import BM25Okapi

    examples = p._examples(history)
    facts = history.startswith("Here is a list of facts:\n")
    if facts:
        units = [m.span() for m in re.finditer(r"(?m)^[^\r\n]+", history) if p.NUM.match(m.group())]
    elif examples:
        units = list(zip(*examples))
    else:
        units = blocks(history, tok)
    ranker = BM25Okapi([vocab(history[a:b]) for a, b in units], k1=1.5, b=0.75, epsilon=0.25)
    return units, ranker, not facts and not examples


def retrieve(request, price, cap):
    import numpy as np

    units, ranker, cut = corpus(price.s, price.tok)
    order = np.argsort(-ranker.get_scores(vocab(request)), kind="stable")
    z = []
    for i in order:
        a, b = units[i]
        trial = merge([*z, (a, b)])
        if price.actual(trial) <= cap:
            z = trial
            if not cut and price.actual(z) == cap:
                break
        elif cut:
            ends = [
                a + y
                for _, y in price.tok.encode(price.s[a:b], add_special_tokens=False).offsets
                if 0 < y < b - a
            ]
            lo, hi = 0, len(ends) + 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if price.actual(merge([*z, (a, ends[mid - 1])])) <= cap:
                    lo = mid
                else:
                    hi = mid
            for n in range(min(lo + 4, len(ends)), 0, -1):
                trial = merge([*z, (a, ends[n - 1])])
                if price.actual(trial) <= cap:
                    z = trial
                    break
            break
    return {
        "method": "bm25",
        "budget": cap,
        "spans": z,
        "delivered": price.delivered(z),
        "paid": price.actual(z),
        "decision": "ranked",
        "evidence_sha": p._sha(price.serialize(z)),
    }
