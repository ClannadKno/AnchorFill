"""Controls on the subset where the full method actually extended the evidence."""

from bisect import bisect_left, bisect_right
from random import Random

from .event import inside
from .projection import _sha
from .search import merge

WINDOW = FIXED_STEP = 8800
SEED = 42
RELATION_CONTROLS = ("matched_neighbor",)
EVENT_CONTROLS = (
    "sequential_chars",
    "sequential_units",
    "projection_only",
    "always_continue",
    "fixed_step",
    "shuffle_steps",
    "half_window",
    "double_window",
)


def _observations(g, extra):
    """Retain unnormalised distances and true row gaps, including missed rows."""
    x = extra[2]
    last = x
    distances, steps = [], []
    for j, ranks in enumerate(g.ranks[-2::-1], 1):
        for unit, score in ranks:
            p = g.starts[unit]
            if score >= 0.065 and p < last and x - p <= j * 44000:
                distances.append(x - p)
                steps.append(j)
                last = p
                break
    if [a / b for a, b in zip(distances, steps)] != extra[4]:
        raise ValueError("Temporal step reconstruction differs from frozen plan")
    return {
        "anchor": x,
        "anchor_unit": extra[5],
        "window": extra[3],
        "extension": extra[:2],
        "distances": distances,
        "steps": steps,
        "hop": min(extra[4]),
    }


class Controls:
    def __init__(self, index):
        self.index = index

    def apply(self, method, base, choice, extra, price, query, candidates):
        goal = choice["paid"]
        mode = ""
        if method == "matched_neighbor":
            z, reason, meta = self._neighbor(base, candidates, price, goal)
        else:
            ref = dict(choice, **_observations(self.index, extra))
            if method in ("sequential_chars", "sequential_units"):
                z, reason, meta = self._right(
                    base, ref["anchor"], price, goal, whole=method == "sequential_units"
                )
                mode = "continue"
            else:
                z, reason, meta = self._variant(method, base, ref, query, price, choice["budget"])
                mode = meta.pop("mode")
        if not all(inside(z, a, b) for a, b in base):
            raise ValueError("Control lost initial evidence")
        matched = tuple(z) != base
        return (
            z,
            reason,
            mode,
            dict(
                matched=matched, target_paid=goal, exact=matched and price.actual(z) == goal, **meta
            ),
        )

    def _neighbor(self, base, candidates, bill, goal):
        """Rank by minimum gap to any initially selected span.

        First try IDs from the initial proposals, then the remaining visible units.
        Keep only exact total-cost matches. No successor identity or relation
        annotation is used, so an accidental hit on the same unit is legal.
        """
        g = self.index
        ends = [b for _, b in base]

        def ranked(ids):
            for i in ids:
                if i in g.dead:
                    continue
                a, b = g.z[i]
                j = bisect_right(ends, a)
                if j < len(base) and b > base[j][0]:
                    continue
                left = a - ends[j - 1] if j else float("inf")
                right = base[j][0] - b if j < len(base) else float("inf")
                yield min(left, right), i

        closest = None
        other = (i for i in range(len(g.z)) if i not in candidates)
        for stage, ids in (("candidate", candidates), ("visible", other)):
            for gap, i in sorted(ranked(ids)):
                alt = merge([*base, g.z[i]])
                delta = bill.actual(alt) - goal
                if delta == 0:
                    return (
                        alt,
                        "same_price",
                        {"stage": stage, "gap": gap, "extension": g.z[i], "neighbor_unit": i},
                    )
                if closest is None or abs(delta) < abs(closest):
                    closest = delta
        return base, "unmatched", {"stage": "exhausted", "closest_delta": closest}

    def _right(self, base, x, bill, goal, *, whole):
        """Cost-limited direct continuation anchored at the right read boundary.

        Search in endpoint order, bracket the first crossing, and check nearby
        endpoints with the native tokenizer. Total token cost can dip at a
        token or span merge, so only actual equality is labelled exact.
        """
        g = self.index
        edge = next(b for a, b in base if a <= x < b)
        first = bisect_left(g.starts, edge)
        k = bisect_left(g.ndead, first)
        stop = g.ndead[k] if k < len(g.ndead) else len(g.z)
        info = {"anchor": x, "right_edge": edge}
        if first >= stop:
            return base, "no_active_tail", info
        if whole:
            left = g.starts[first]
            count = stop - first
            guess = bisect_left(g.starts, edge + WINDOW, first, stop) - first

            def end(n):
                return g.z[first + n - 1][1]
        else:
            left = edge
            count = g.z[stop - 1][1] - edge
            guess = WINDOW

            def end(n):
                return left + n

        best = None

        def probe(n):
            nonlocal best
            b = end(n)
            alt = merge([*base, (left, b)])
            cost = bill.actual(alt)
            if cost <= goal and tuple(alt) != base and (best is None or (cost, -b) > best[:2]):
                best = cost, -b, alt
            return cost

        lo, hi = 0, max(1, min(guess, count))
        while probe(hi) < goal and hi < count:
            lo, hi = hi, min(count, 2 * hi)
        while hi - lo > 1 and (best is None or best[0] != goal):
            mid = (lo + hi) // 2
            if probe(mid) > goal:
                hi = mid
            else:
                lo = mid
        # Re-price local endpoints rather than assuming a monotone BPE count.
        radius = 4 if whole else 12
        for n in range(max(1, lo - radius), min(count, hi + radius) + 1):
            if best is not None and best[0] == goal:
                break
            probe(n)
        if best is None:
            return base, "unmatched", info
        paid, neg_end, z = best
        info["extension"] = (left, -neg_end)
        return z, "same_price" if paid == goal else "near_price", info

    def _variant(self, method, base, ref, q, bill, cap):
        """Sensitivity on the *fixed* set of successful event extensions.

        Change one aspect of the committed plan, leaving the frozen trigger
        and its branch alone except for explicit project/continue overrides.
        Retain all post-proposal validity, novelty and full-price checks.
        """
        g = self.index
        x, w, hop = ref["anchor"], ref["window"], ref["hop"]
        mode = ref["temporal_mode"]
        meta = {}
        if method == "projection_only":
            mode = "project"
        elif method == "always_continue":
            mode = "continue"
        elif method == "fixed_step":
            hop = FIXED_STEP
        elif method == "shuffle_steps":
            # Permute the true observation row gaps against the distances.
            # Missing observations need not have consecutive row numbers.
            steps = list(ref["steps"])
            seed = int(_sha(f"{SEED}\0{q}")[:16], 16)
            Random(seed).shuffle(steps)
            if steps == ref["steps"]:
                steps = steps[1:] + steps[:1]
            hop = min(d / j for d, j in zip(ref["distances"], steps))
            meta.update(shuffled_steps=steps, shuffle_seed=seed, hop_changed=hop != ref["hop"])
        elif method == "half_window":
            w //= 2
        elif method == "double_window":
            w *= 2
        else:
            raise ValueError("Unknown temporal sensitivity")
        meta.update(mode=mode, anchor=x, window=w, hop=hop)
        if mode == "continue":
            lo = next(b for a, b in base if a <= x < b)
            hi = min(g.z[-1][1], lo + w)
        else:
            target = x + hop
            if not x < target < g.z[-1][1] or inside(base, int(target), int(target) + 1):
                return base, "outside_or_known", meta
            lo, hi = max(x, target - w / 2), min(g.z[-1][1], target + w / 2)
        l, r = bisect_left(g.starts, lo), bisect_right(g.starts, hi) - 1
        if r >= 0 and g.z[r][1] > hi:
            r -= 1
        if not 0 <= l <= r < len(g.z):
            return base, "unit", meta
        a, b = g.z[l][0], g.z[r][1]
        meta["proposed_span"] = (a, b)
        new = b - a - sum(max(0, min(h, b) - max(k, a)) for k, h in base)
        if new < w / 2:
            return base, "largely_visible", meta
        if bisect_left(g.dead_starts, a) != bisect_left(g.dead_starts, b):
            return base, "inactive", meta
        z = merge([*base, (a, b)])
        if bill.actual(z) > cap:
            return base, "cap", meta
        meta["extension"] = (a, b)
        return z, "extend", meta
