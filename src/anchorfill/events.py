"""Supplement one visible history. No dataset identifier, options, labels or future queries are accepted."""

from bisect import bisect_left, bisect_right
from statistics import median

from .index import merge


def inside(z, a, b):
    return any(l <= a < b <= h for l, h in z)


def anchor_plan(units, starts, rs, route, z):
    # Initial selection computes up to 14 single-observation matches and the best order proposal.
    if not route or not 3 <= len(rs) <= 10 or not rs[-1]:
        return None, "no_sequence"
    i = rs[-1][0][0]
    x, b = units[i]
    if not inside(z, x, b):
        return None, "anchor_absent"
    # Reuse the maximum single order window and the two-sided reach. No price signal.
    w = 2 * 4400
    scope = 2 * 22000
    if w <= 0 or x == 0:
        return None, "no_space"
    last = x
    d = []
    for j, ranked in enumerate(rs[-2::-1], 1):
        for t, u in ranked:
            p = units[t][0]
            if u >= 0.065 and p < last and x - p <= j * scope:
                d.append((x - p) / j)
                last = p
                break
    if not d:
        return None, "no_prior"
    middle = median(d)
    lead = max(h for l, h in z if l <= x < h) - x
    if sum(abs(v - middle) <= 0.5 * w for v in d) < 2:
        return None, "uncertain_pace"
    if not ((i == route[-1] and len(route) == len(rs)) or lead < 0.5 * w):
        return None, "disagree"
    if any(inside(z, int(x + v), int(x + v) + 1) for v in d):
        return None, "known"
    hop = min(d)
    target = x + hop
    if not (x < target < units[-1][1]) or inside(z, int(target), int(target) + 1):
        return None, "outside_or_known"
    # If a continuous block as long as the proposed block is already present,
    # extend its right edge. Otherwise use the short-step projection.
    follow = lead >= w
    if follow:
        lo = x + lead
        hi = min(units[-1][1], lo + w)
    else:
        lo = max(x, target - 0.5 * w)
        hi = min(units[-1][1], target + 0.5 * w)
    l = bisect_left(starts, lo)
    r = bisect_right(starts, hi) - 1
    if r >= 0 and units[r][1] > hi:
        r -= 1
    if not (0 <= l <= r < len(units)):
        return None, "unit"
    a, b = units[l][0], units[r][1]
    new = b - a - sum(max(0, min(h, b) - max(k, a)) for k, h in z)
    if new < 0.5 * w:
        return None, "largely_visible"
    return (a, b, x, w, d, i, "continue" if follow else "project"), "offered"


def commit(units, starts, ranks, route, z, paid, cap, price, dead_starts=()):
    candidate, why = anchor_plan(units, starts, ranks, route, z)
    if not candidate:
        return z, paid, why, None
    l, h, *rest = candidate
    if bisect_left(dead_starts, l) != bisect_left(dead_starts, h):
        return z, paid, "inactive", None
    extended = merge([*z, (l, h)])
    total = price.actual(extended)
    if total > cap:
        return z, paid, "cap", None
    assert all(inside(extended, a, b) for a, b in z)
    return extended, total, "extend", candidate
